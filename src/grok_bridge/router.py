"""Turn a conversation into a local-or-cloud decision.

Score
-----
Each enabled rule emits a number from 0 to 1.

* token length and conversation depth ramp from 0 at ``soft_limit`` to 1 at
  ``hard_limit``.
* keywords are distinct hits in the latest user message, divided by
  ``saturate``, capped at 1. A single word matches on a boundary. A phrase
  matches as written. Matching is case-insensitive.
* attachments are 1 when any message has a non-text part, otherwise 0.

The score is the sum of ``value * weight``, capped at 1. Weights are not
renormalized: one rule can clear the threshold by itself. A score greater
than or equal to ``cloud_threshold`` selects Grok.

Precedence, highest first
-------------------------
1. A privacy pattern forces local. Nothing in this module sends the prompt
   anywhere; the caller must not fall back to the cloud either.
2. A CLI flag or model hint (``force``).
3. An explicit hint token in the latest user message. If a local hint and a
   cloud hint are both present, local wins.
4. The score.

The optional classifier is applied by the caller before ``decide``. In blend
mode its weighted score is added. In replace mode it becomes the score, and
if it failed the rule score is kept.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from grok_bridge.config import AppConfig
from grok_bridge.messages import has_attachment, latest_user_text
from grok_bridge.privacy import scan_messages
from grok_bridge.tokens import estimate_message_tokens

_AUTO_MODELS = {"", "grok-bridge", "auto", "router"}
_LOCAL_MODELS = {"local", "grok-bridge-local"}
_CLOUD_MODELS = {"cloud", "grok", "grok-bridge-cloud"}


@dataclass(frozen=True)
class RuleHit:
    name: str
    raw: float
    weight: float
    contribution: float
    detail: str
    enabled: bool


@dataclass(frozen=True)
class Decision:
    backend: str
    score: float
    threshold: float
    rules: tuple[RuleHit, ...]
    privacy_forced: bool
    privacy_patterns: tuple[str, ...]
    override: str | None
    classifier_score: float | None
    classifier_note: str
    uncapped_score: float

    def why(self) -> str:
        if self.privacy_forced:
            names = ", ".join(self.privacy_patterns) or "pattern"
            return f"privacy pattern: {names}"
        if self.override == "cli":
            return f"forced {self.backend} by flag"
        if self.override == "hint":
            return f"explicit hint in the latest user message ({self.backend})"
        if (
            self.override is None
            and self.classifier_score is not None
            and self.classifier_note.startswith("replace")
        ):
            relation = ">=" if self.score >= self.threshold else "<"
            return (
                f"score {self.score:.2f} {relation} {self.threshold:.2f} "
                f"(classifier {self.classifier_score:.2f})"
            )
        relation = ">=" if self.score >= self.threshold else "<"
        fired = [rule for rule in self.rules if rule.contribution > 0]
        fired.sort(key=lambda rule: rule.contribution, reverse=True)
        if not fired:
            base = f"score {self.score:.2f} {relation} {self.threshold:.2f} (no rule fired)"
        else:
            bits = ", ".join(f"{rule.name} {rule.contribution:.2f}" for rule in fired[:3])
            base = f"score {self.score:.2f} {relation} {self.threshold:.2f} ({bits})"
        if self.classifier_note and "unavailable" in self.classifier_note:
            return f"{base}; {self.classifier_note}"
        return base

    def route_banner(self, *, used: str | None = None, fallback_reason: str | None = None) -> str:
        backend = used or self.backend
        if fallback_reason:
            return (
                f"route {backend} (fallback from {self.backend}): {fallback_reason}; {self.why()}"
            )
        return f"route {backend}: {self.why()}"

    def explain(self) -> str:
        lines = [
            f"backend: {self.backend}",
            f"score: {self.score:.3f}",
            f"threshold: {self.threshold:.3f}",
            f"override: {self.override or 'none'}",
            f"privacy: {', '.join(self.privacy_patterns) if self.privacy_forced else 'no'}",
            f"classifier: {self.classifier_note}",
            "rules:",
        ]
        for rule in self.rules:
            state = "on" if rule.enabled else "off"
            lines.append(
                f"  - {rule.name}: raw {rule.raw:.2f}, weight {rule.weight:.2f}, "
                f"adds {rule.contribution:.3f} [{state}] ({rule.detail})"
            )
        if self.uncapped_score > 1:
            lines.append(f"capped: {self.uncapped_score:.3f} -> 1.000")
        return "\n".join(lines)


def is_routing_model(model: str) -> bool:
    """True when `model` is one of the ids this proxy advertises."""
    lowered = model.strip().lower()
    if lowered in _AUTO_MODELS | _LOCAL_MODELS | _CLOUD_MODELS:
        return True
    if lowered.startswith(("local:", "cloud:")):
        return bool(model.split(":", 1)[1].strip())
    return False


def parse_model_hint(model: str | None) -> tuple[str | None, str | None]:
    """Return ``(force, model_name)``.

    ``grok-bridge``, ``auto``, and ``router`` leave routing alone.
    ``local``, ``cloud``, and ``grok`` force a backend.
    ``local:<name>`` and ``cloud:<name>`` also pick the upstream model.
    Any other string is ignored so a client default like ``gpt-4`` cannot be
    forwarded to a server that does not have it.
    """
    if model is None:
        return None, None
    text = model.strip()
    lowered = text.lower()
    if lowered in _AUTO_MODELS:
        return None, None
    if lowered in _LOCAL_MODELS:
        return "local", None
    if lowered in _CLOUD_MODELS:
        return "cloud", None
    for prefix, backend in (("local:", "local"), ("cloud:", "cloud")):
        if lowered.startswith(prefix):
            name = text.split(":", 1)[1].strip()
            if not name:
                from grok_bridge.errors import RequestError

                raise RequestError(f"model hint {prefix!r} is missing a model name")
            return backend, name
    return None, None


def _ramp(value: float, soft: float, hard: float) -> float:
    if value <= soft:
        return 0.0
    if value >= hard:
        return 1.0
    return (value - soft) / (hard - soft)


def _keyword_hits(text: str, patterns: tuple[str, ...]) -> tuple[str, ...]:
    folded = text.casefold()
    hits: list[str] = []
    for pattern in patterns:
        needle = pattern.casefold().strip()
        if not needle:
            continue
        if " " in needle:
            matched = needle in folded
        else:
            matched = re.search(rf"\b{re.escape(needle)}\b", folded) is not None
        if matched:
            hits.append(pattern)
    return tuple(hits)


def _hint_hit(text: str, hints: tuple[str, ...]) -> str | None:
    folded = text.casefold()
    for hint in hints:
        if hint.casefold() in folded:
            return hint
    return None


def detect_hint(messages: list[dict], config: AppConfig) -> str | None:
    """``local``, ``cloud``, or None. Local wins when both kinds match."""
    rule = config.routing.explicit_hints
    if not rule.enabled:
        return None
    text = latest_user_text(messages)
    local = _hint_hit(text, rule.local)
    cloud = _hint_hit(text, rule.cloud)
    if local:
        return "local"
    if cloud:
        return "cloud"
    return None


def _hit(
    name: str,
    raw: float,
    weight: float,
    *,
    enabled: bool,
    detail: str,
) -> RuleHit:
    contribution = raw * weight if enabled else 0.0
    return RuleHit(
        name=name,
        raw=raw if enabled else 0.0,
        weight=weight,
        contribution=contribution,
        detail=detail if enabled else f"disabled; {detail}",
        enabled=enabled,
    )


def decide(
    messages: list[dict],
    config: AppConfig,
    *,
    force: str | None = None,
    privacy_hits: tuple[str, ...] | None = None,
    hint: str | None = None,
    classifier_score: float | None = None,
    classifier_error: str | None = None,
) -> Decision:
    if force not in {None, "local", "cloud"}:
        from grok_bridge.errors import RequestError

        raise RequestError("force must be 'local', 'cloud', or omitted")

    routing = config.routing
    if hint is None:
        hint = detect_hint(messages, config)
    if privacy_hits is None:
        privacy_hits = (
            scan_messages(messages, config.privacy.patterns) if config.privacy.enabled else ()
        )
    privacy_forced = bool(privacy_hits)

    tokens = estimate_message_tokens(messages)
    token_rule = routing.token_length
    token_raw = _ramp(tokens, token_rule.soft_limit, token_rule.hard_limit)
    token_hit = _hit(
        "token_length",
        token_raw,
        token_rule.weight,
        enabled=token_rule.enabled,
        detail=(
            f"{tokens} estimated tokens; soft {token_rule.soft_limit:g}, "
            f"hard {token_rule.hard_limit:g}"
        ),
    )

    user_text = latest_user_text(messages)
    keyword_rule = routing.keywords
    hits = _keyword_hits(user_text, keyword_rule.patterns) if keyword_rule.enabled else ()
    if keyword_rule.enabled and hits:
        keyword_raw = min(1.0, len(hits) / keyword_rule.saturate)
        keyword_detail = "matched: " + ", ".join(hits)
    elif keyword_rule.enabled:
        keyword_raw = 0.0
        keyword_detail = "no keyword matched"
    else:
        keyword_raw = 0.0
        keyword_detail = "no keyword matched"
    keyword_hit = _hit(
        "keywords",
        keyword_raw,
        keyword_rule.weight,
        enabled=keyword_rule.enabled,
        detail=keyword_detail,
    )

    attached = has_attachment(messages)
    attachment_rule = routing.attachments
    attachment_hit = _hit(
        "attachments",
        1.0 if attached else 0.0,
        attachment_rule.weight,
        enabled=attachment_rule.enabled,
        detail="attachment present" if attached else "no attachment",
    )

    depth = len(messages)
    depth_rule = routing.conversation_depth
    depth_raw = _ramp(depth, depth_rule.soft_limit, depth_rule.hard_limit)
    depth_hit = _hit(
        "conversation_depth",
        depth_raw,
        depth_rule.weight,
        enabled=depth_rule.enabled,
        detail=(
            f"{depth} message{'s' if depth != 1 else ''}; "
            f"soft {depth_rule.soft_limit:g}, hard {depth_rule.hard_limit:g}"
        ),
    )

    rules = [token_hit, keyword_hit, attachment_hit, depth_hit]
    rule_sum = sum(rule.contribution for rule in rules)

    if not config.classifier.enabled:
        classifier_note = "off"
        classifier_score = None
    elif classifier_error:
        classifier_note = f"unavailable ({classifier_error})"
        classifier_score = None
    elif classifier_score is None:
        classifier_note = "skipped"
    else:
        classifier_score = min(1.0, max(0.0, classifier_score))
        classifier_note = f"{config.classifier.mode} {classifier_score:.2f}"

    if (
        config.classifier.enabled
        and config.classifier.mode == "replace"
        and classifier_score is not None
    ):
        uncapped = classifier_score
        score = classifier_score
    elif (
        config.classifier.enabled
        and config.classifier.mode == "blend"
        and classifier_score is not None
    ):
        added = classifier_score * config.classifier.weight
        rules.append(
            RuleHit(
                name="classifier",
                raw=classifier_score,
                weight=config.classifier.weight,
                contribution=added,
                detail="local model difficulty score",
                enabled=True,
            )
        )
        uncapped = rule_sum + added
        score = min(1.0, uncapped)
    else:
        uncapped = rule_sum
        score = min(1.0, uncapped)

    if privacy_forced:
        backend = "local"
        override = "privacy"
    elif force is not None:
        backend = force
        override = "cli"
    elif hint in {"local", "cloud"}:
        backend = hint
        override = "hint"
    else:
        backend = "cloud" if score >= routing.cloud_threshold else "local"
        override = None

    return Decision(
        backend=backend,
        score=score,
        threshold=routing.cloud_threshold,
        rules=tuple(rules),
        privacy_forced=privacy_forced,
        privacy_patterns=privacy_hits,
        override=override,
        classifier_score=classifier_score,
        classifier_note=classifier_note,
        uncapped_score=uncapped,
    )
