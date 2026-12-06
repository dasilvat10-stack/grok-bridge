"""Choose a backend, call it, fall back once, and write the usage log.

The CLI and the proxy both go through :func:`handle`. Routing itself is pure
and lives in :mod:`grok_bridge.router`; this module is the part that talks
to servers.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass

from grok_bridge import __version__
from grok_bridge.backend import BackendClient, Target, UpstreamStream
from grok_bridge.config import AppConfig
from grok_bridge.errors import BackendError, RequestError
from grok_bridge.logstore import UsageRecord, append
from grok_bridge.messages import latest_user_text
from grok_bridge.privacy import scan_messages
from grok_bridge.router import Decision, decide, detect_hint, parse_model_hint
from grok_bridge.tokens import estimate_message_tokens, estimate_spend, estimate_tokens

CLASSIFIER_SYSTEM = (
    "You are the routing classifier for grok-bridge. "
    "Reply with only a decimal number from 0 to 1. "
    "0 means a small local model can answer well "
    "(chitchat, a short rewrite, a simple fact). "
    "1 means the prompt needs a frontier model "
    "(hard code, multi-step reasoning, long analysis, a proof). "
    "Do not answer the user's request."
)

_CLASSIFIER_INPUT_CHARS = 4000


@dataclass
class HandleResult:
    ok: bool
    status_code: int
    body: dict | None
    stream: UpstreamStream | None
    decision: Decision
    backend_used: str
    fallback: bool
    fallback_reason: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    tokens_source: str
    latency_ms: int
    text: str
    error_message: str | None
    estimated_cost_usd: float
    estimated_saved_usd: float
    started: float
    source: str
    logged: bool = False

    def headers(self) -> dict[str, str]:
        route = self.backend_used or "none"
        headers = {
            "x-grok-bridge-route": route,
            "x-grok-bridge-score": f"{self.decision.score:.3f}",
            "x-grok-bridge-reason": header_safe(self.decision.why()),
            "x-grok-bridge-fallback": "true" if self.fallback else "false",
            "x-grok-bridge-version": __version__,
            "cache-control": "no-store",
        }
        if self.decision.privacy_forced:
            headers["x-grok-bridge-privacy"] = "local-only"
        if self.model:
            headers["x-grok-bridge-model"] = header_safe(self.model, limit=80)
        return headers


def header_safe(text: str, limit: int = 180) -> str:
    cleaned = "".join(character if 32 <= ord(character) < 127 else " " for character in text)
    cleaned = " ".join(cleaned.split())
    return cleaned[:limit] or "routed"


def normalize_messages(messages: object) -> list[dict]:
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list")
    cleaned: list[dict] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise RequestError(f"messages[{index}] must be an object")
        role = message.get("role")
        if not isinstance(role, str) or not role.strip():
            raise RequestError(f"messages[{index}].role must be a string")
        cleaned.append(message)
    return cleaned


def resolve_force(
    force: str | None,
    model_hint: str | None,
) -> tuple[str | None, str | None, str | None]:
    """Return ``(force, model_override, override_backend)``.

    A CLI force wins over the model field. The model override is only applied
    to the backend that the ``local:`` / ``cloud:`` hint named, never to the
    fallback.
    """
    if force not in {None, "local", "cloud"}:
        raise RequestError("force must be local or cloud")
    hint_force, model_override = parse_model_hint(model_hint)
    chosen = force or hint_force
    if model_override and hint_force == chosen:
        return chosen, model_override, hint_force
    return chosen, None, None


def prepare_decision(
    messages: list[dict],
    config: AppConfig,
    client: BackendClient,
    *,
    force: str | None = None,
    model_hint: str | None = None,
) -> tuple[Decision, str | None, str | None]:
    """Route without calling the answering model.

    May call the local model when the classifier is on and nothing higher
    priority (privacy, a flag, a hint) has already decided.
    Returns the decision, an optional upstream model override, and the
    backend that override belongs to.
    """
    messages = normalize_messages(messages)
    chosen, model_override, override_backend = resolve_force(force, model_hint)
    privacy_hits = (
        scan_messages(messages, config.privacy.patterns) if config.privacy.enabled else ()
    )
    hint = detect_hint(messages, config)
    classifier_score: float | None = None
    classifier_error: str | None = None
    should_classify = (
        config.classifier.enabled and not privacy_hits and chosen is None and hint is None
    )
    if should_classify:
        try:
            classifier_score = classify(client, config, messages)
        except BackendError as exc:
            classifier_error = str(exc)
    decision = decide(
        messages,
        config,
        force=chosen,
        privacy_hits=privacy_hits,
        hint=hint,
        classifier_score=classifier_score,
        classifier_error=classifier_error,
    )
    return decision, model_override, override_backend


def classify(client: BackendClient, config: AppConfig, messages: list[dict]) -> float:
    excerpt = latest_user_text(messages)[:_CLASSIFIER_INPUT_CHARS]
    target = Target(
        name="local",
        base_url=config.local.base_url,
        model=config.local.model,
        api_key=config.local.api_key.strip() or None,
        timeout=config.classifier.timeout_seconds,
    )
    payload = {
        "model": config.local.model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": CLASSIFIER_SYSTEM},
            {"role": "user", "content": excerpt or "(empty)"},
        ],
    }
    result = client.complete(target, payload)
    return parse_classifier_score(result.text)


def parse_classifier_score(text: str) -> float:
    match = re.search(r"\d+(?:\.\d+)?", text or "")
    if match is None:
        raise BackendError("classifier returned no score", retryable=False)
    value = float(match.group(0))
    if value > 1:
        raise BackendError("classifier score was outside 0..1", retryable=False)
    return value


def handle(
    messages: list[dict],
    config: AppConfig,
    client: BackendClient,
    *,
    source: str,
    force: str | None = None,
    model_hint: str | None = None,
    stream: bool = False,
    request_payload: dict | None = None,
) -> HandleResult:
    messages = normalize_messages(messages)
    decision, model_override, override_backend = prepare_decision(
        messages,
        config,
        client,
        force=force,
        model_hint=model_hint,
    )
    prompt_estimate = estimate_message_tokens(messages)
    order = _attempt_order(decision)
    errors: list[str] = []
    for name in order:
        override = model_override if name == override_backend else None
        try:
            target = _target(name, config, override)
        except BackendError as exc:
            errors.append(str(exc))
            if not exc.retryable or decision.privacy_forced:
                return _fail(
                    config,
                    decision,
                    source=source,
                    errors=errors,
                    prompt_tokens=prompt_estimate,
                    privacy_blocked=decision.privacy_forced,
                )
            continue
        payload = _payload(request_payload, messages, target.model, stream)
        started = time.perf_counter()
        try:
            if stream:
                upstream = client.open_stream(target, payload)
            else:
                upstream_result = client.complete(target, payload)
        except BackendError as exc:
            errors.append(str(exc))
            if not exc.retryable or decision.privacy_forced:
                return _fail(
                    config,
                    decision,
                    source=source,
                    errors=errors,
                    prompt_tokens=prompt_estimate,
                    privacy_blocked=decision.privacy_forced,
                    status_code=exc.status_code,
                )
            continue
        fallback = name != decision.backend
        reason = "; ".join(errors)
        if stream:
            result = HandleResult(
                ok=True,
                status_code=200,
                body=None,
                stream=upstream,
                decision=decision,
                backend_used=name,
                fallback=fallback,
                fallback_reason=reason,
                model=target.model,
                prompt_tokens=prompt_estimate,
                completion_tokens=0,
                tokens_source="estimated",
                latency_ms=0,
                text="",
                error_message=None,
                estimated_cost_usd=0.0,
                estimated_saved_usd=0.0,
                started=started,
                source=source,
            )
            return result
        latency_ms = int((time.perf_counter() - started) * 1000)
        prompt_tokens, completion_tokens, tokens_source = _resolve_tokens(
            prompt_estimate,
            upstream_result.prompt_tokens,
            upstream_result.completion_tokens,
            upstream_result.text,
        )
        cost, saved = estimate_spend(config.pricing, name, prompt_tokens, completion_tokens)
        result = HandleResult(
            ok=True,
            status_code=200,
            body=upstream_result.body,
            stream=None,
            decision=decision,
            backend_used=name,
            fallback=fallback,
            fallback_reason=reason,
            model=target.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tokens_source=tokens_source,
            latency_ms=latency_ms,
            text=upstream_result.text,
            error_message=None,
            estimated_cost_usd=cost,
            estimated_saved_usd=saved,
            started=started,
            source=source,
        )
        _write_log(config, result, status="ok", error="")
        return result
    return _fail(
        config,
        decision,
        source=source,
        errors=errors,
        prompt_tokens=prompt_estimate,
        privacy_blocked=decision.privacy_forced,
    )


def finalize_stream(config: AppConfig, result: HandleResult, *, failed: bool) -> None:
    """Log a streaming call once the body has been consumed."""
    if result.logged or result.stream is None:
        return
    stream = result.stream
    stream.close()
    result.latency_ms = max(0, int((time.perf_counter() - result.started) * 1000))
    result.text = stream.observed_text
    prompt_tokens, completion_tokens, tokens_source = _resolve_tokens(
        result.prompt_tokens,
        stream.prompt_tokens if stream.saw_usage else None,
        stream.completion_tokens if stream.saw_usage else None,
        stream.observed_text,
    )
    result.prompt_tokens = prompt_tokens
    result.completion_tokens = completion_tokens
    result.tokens_source = tokens_source
    if failed:
        result.ok = False
        result.error_message = result.error_message or "stream failed"
        result.estimated_cost_usd = 0.0
        result.estimated_saved_usd = 0.0
        _write_log(config, result, status="error", error=result.error_message)
        return
    cost, saved = estimate_spend(
        config.pricing,
        result.backend_used,
        prompt_tokens,
        completion_tokens,
    )
    result.estimated_cost_usd = cost
    result.estimated_saved_usd = saved
    _write_log(config, result, status="ok", error="")


def iter_stream(config: AppConfig, result: HandleResult):
    """Yield upstream bytes and log when the stream ends."""
    if result.stream is None:
        return
    failed = False
    try:
        yield from result.stream
    except Exception as exc:
        failed = True
        result.error_message = str(exc)
        raise
    finally:
        finalize_stream(config, result, failed=failed)


def _attempt_order(decision: Decision) -> list[str]:
    if decision.privacy_forced:
        return ["local"]
    if decision.backend == "cloud":
        return ["cloud", "local"]
    return ["local", "cloud"]


def _target(name: str, config: AppConfig, model_override: str | None) -> Target:
    if name == "local":
        api_key = config.local.api_key.strip() or None
        return Target(
            name="local",
            base_url=config.local.base_url,
            model=model_override or config.local.model,
            api_key=api_key,
            timeout=config.local.timeout_seconds,
        )
    if name != "cloud":
        raise BackendError(f"unknown backend {name}", retryable=False)
    api_key = os.environ.get(config.cloud.api_key_env, "").strip()
    if not api_key:
        raise BackendError(
            f"cloud API key is not set ({config.cloud.api_key_env})",
            retryable=True,
        )
    return Target(
        name="cloud",
        base_url=config.cloud.base_url,
        model=model_override or config.cloud.model,
        api_key=api_key,
        timeout=config.cloud.timeout_seconds,
    )


def _payload(request_payload: dict | None, messages: list[dict], model: str, stream: bool) -> dict:
    body = dict(request_payload or {})
    body.pop("stream", None)
    body["messages"] = messages
    body["model"] = model
    body["stream"] = stream
    return body


def _resolve_tokens(
    prompt_estimate: int,
    reported_prompt: int | None,
    reported_completion: int | None,
    text: str,
) -> tuple[int, int, str]:
    source = "reported"
    if reported_prompt is None:
        prompt = prompt_estimate
        source = "estimated"
    else:
        prompt = reported_prompt
    if reported_completion is None:
        completion = estimate_tokens(text)
        source = "estimated"
    else:
        completion = reported_completion
    return prompt, completion, source


def _fail(
    config: AppConfig,
    decision: Decision,
    *,
    source: str,
    errors: list[str],
    prompt_tokens: int,
    privacy_blocked: bool,
    status_code: int | None = None,
) -> HandleResult:
    detail = "; ".join(errors) or "no backend available"
    if privacy_blocked:
        message = (
            "local backend failed and the prompt matched a privacy pattern, "
            f"so the cloud was not contacted ({detail})"
        )
        code = "privacy_local_unavailable"
        http_status = 503
    else:
        message = detail
        code = "backends_unavailable"
        http_status = status_code if status_code is not None and 400 <= status_code < 500 else 502
    result = HandleResult(
        ok=False,
        status_code=http_status,
        body={
            "error": {
                "message": message,
                "type": "invalid_request_error" if http_status < 500 else "server_error",
                "code": code if http_status >= 500 else "upstream_rejected",
            }
        },
        stream=None,
        decision=decision,
        backend_used="",
        fallback=False,
        fallback_reason=detail,
        model="",
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        tokens_source="estimated",
        latency_ms=0,
        text="",
        error_message=message,
        estimated_cost_usd=0.0,
        estimated_saved_usd=0.0,
        started=time.perf_counter(),
        source=source,
    )
    _write_log(config, result, status="error", error=message)
    return result


def _write_log(config: AppConfig, result: HandleResult, *, status: str, error: str) -> None:
    if result.logged:
        return
    result.logged = True
    reason = result.decision.why()
    if result.fallback and result.fallback_reason:
        reason = f"{reason}; fallback: {result.fallback_reason}"
    record = UsageRecord(
        created_at=_stamp(),
        source=result.source,
        backend=result.backend_used,
        intended_backend=result.decision.backend,
        fallback=result.fallback,
        fallback_reason=result.fallback_reason[:500],
        score=result.decision.score,
        threshold=result.decision.threshold,
        reason=reason[:500],
        privacy_forced=result.decision.privacy_forced,
        privacy_patterns=",".join(result.decision.privacy_patterns),
        model=result.model,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        tokens_source=result.tokens_source,
        latency_ms=result.latency_ms,
        status=status,
        error=error[:500],
        estimated_cost_usd=result.estimated_cost_usd,
        estimated_saved_usd=result.estimated_saved_usd,
    )
    append(config, record)


def _stamp() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
