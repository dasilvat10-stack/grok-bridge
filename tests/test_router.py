"""The score and the precedence rules."""

from __future__ import annotations

from grok_bridge.config import config_from_dict
from grok_bridge.router import decide, parse_model_hint

EASY = "say hi in five words"
HARD = (
    "Review this architecture, debug the race, and reason about a "
    "thread-safe LRU cache. Prove the complexity."
)


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def test_easy_prompt_stays_local():
    decision = decide(user(EASY), config_from_dict({}))
    assert decision.backend == "local"
    assert decision.score == 0
    assert decision.route_banner() == "route local: score 0.00 < 0.45 (no rule fired)"


def test_hard_prompt_goes_to_cloud():
    decision = decide(user(HARD), config_from_dict({}))
    assert decision.backend == "cloud"
    assert decision.score == 0.5
    assert decision.route_banner() == "route cloud: score 0.50 >= 0.45 (keywords 0.50)"
    assert "debug" in decision.explain()


def test_one_keyword_is_not_enough():
    decision = decide(user("the reason is simple"), config_from_dict({}))
    assert decision.backend == "local"
    assert decision.score == 0.25


def test_two_keywords_cross_the_threshold():
    decision = decide(user("the reason is the code"), config_from_dict({}))
    assert decision.backend == "cloud"


def test_keyword_uses_a_word_boundary():
    decision = decide(user("please encode this"), config_from_dict({}))
    assert decision.backend == "local"


def test_keywords_ignore_the_system_prompt():
    messages = [
        {"role": "system", "content": "you debug architecture and prove code"},
        {"role": "user", "content": EASY},
    ]
    decision = decide(messages, config_from_dict({}))
    assert decision.backend == "local"


def test_disabled_keywords_keep_the_hard_prompt_local():
    config = config_from_dict({"routing": {"rules": {"keywords": {"enabled": False}}}})
    decision = decide(user(HARD), config)
    assert decision.backend == "local"


def test_long_prompt_goes_to_cloud():
    decision = decide(user("a" * 12000), config_from_dict({}))
    assert decision.backend == "cloud"
    token = next(rule for rule in decision.rules if rule.name == "token_length")
    assert token.raw == 1


def test_attachment_goes_to_cloud():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            ],
        }
    ]
    decision = decide(messages, config_from_dict({}))
    assert decision.backend == "cloud"


def test_deep_thread_goes_to_cloud_and_one_shorter_stays_local():
    config = config_from_dict({})
    deep = [{"role": "user", "content": "ok"} for _ in range(24)]
    shorter = [{"role": "user", "content": "ok"} for _ in range(23)]
    assert decide(deep, config).backend == "cloud"
    assert decide(shorter, config).backend == "local"


def test_local_hint_overrides_a_high_score():
    decision = decide(user("[local] " + HARD), config_from_dict({}))
    assert decision.backend == "local"
    assert decision.override == "hint"


def test_cloud_hint_overrides_a_low_score():
    decision = decide(user("[cloud] hi"), config_from_dict({}))
    assert decision.backend == "cloud"
    assert decision.override == "hint"


def test_local_hint_wins_when_both_are_present():
    decision = decide(user("[local] [cloud] hi"), config_from_dict({}))
    assert decision.backend == "local"


def test_cli_force_beats_the_score_and_a_hint():
    config = config_from_dict({})
    assert decide(user(EASY), config, force="cloud").backend == "cloud"
    assert decide(user("[cloud] hi"), config, force="local").backend == "local"


def test_privacy_beats_cloud_force_and_does_not_echo_the_match():
    config = config_from_dict({})
    messages = [
        {"role": "user", "content": "mail me at user@example.com"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": HARD},
    ]
    decision = decide(messages, config, force="cloud", hint="cloud")
    assert decision.backend == "local"
    assert decision.privacy_forced
    assert decision.privacy_patterns == ("email",)
    blob = decision.why() + decision.explain()
    assert "user@example.com" not in blob
    assert "email" in blob


def test_classifier_blend_can_lift_an_easy_prompt():
    decision = decide(
        user(EASY),
        config_from_dict({"classifier": {"enabled": True, "mode": "blend"}}),
        classifier_score=1.0,
    )
    assert decision.backend == "cloud"
    assert decision.score == 0.5


def test_classifier_replace_uses_its_own_score():
    config = config_from_dict({"classifier": {"enabled": True, "mode": "replace"}})
    decision = decide(user(HARD), config, classifier_score=0.1)
    assert decision.backend == "local"
    assert decision.score == 0.1
    assert "classifier 0.10" in decision.why()


def test_classifier_failure_keeps_the_rules():
    config = config_from_dict({"classifier": {"enabled": True, "mode": "replace"}})
    decision = decide(user(HARD), config, classifier_error="local timed out")
    assert decision.backend == "cloud"
    assert "unavailable" in decision.why()


def test_model_hints():
    assert parse_model_hint("grok-bridge") == (None, None)
    assert parse_model_hint("gpt-4") == (None, None)
    assert parse_model_hint("local") == ("local", None)
    assert parse_model_hint("grok") == ("cloud", None)
    assert parse_model_hint("cloud:grok-4.6") == ("cloud", "grok-4.6")
    assert parse_model_hint("local:llama3.1") == ("local", "llama3.1")
