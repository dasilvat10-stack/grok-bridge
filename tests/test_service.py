"""Fallback, privacy, logging, and the optional classifier."""

from __future__ import annotations

from grok_bridge.logstore import read_all
from grok_bridge.service import handle
from tests.conftest import make_config
from tests.fakes import FakeBackend
from tests.test_router import EASY, HARD, user


def test_local_answer_is_logged_without_the_prompt(tmp_path):
    config = make_config(tmp_path)
    fake = FakeBackend()
    prompt = "user@example.com secret-phrase-xyz"
    result = handle(user(prompt), config, fake, source="ask")
    assert result.ok
    assert result.backend_used == "local"
    assert result.fallback is False
    assert result.text == "ack"
    assert result.tokens_source == "reported"
    assert result.estimated_cost_usd == 0
    assert result.estimated_saved_usd > 0
    blob = (tmp_path / "usage.sqlite").read_bytes()
    assert b"secret-phrase-xyz" not in blob
    assert b"user@example.com" not in blob
    rows = read_all(config)
    assert rows[0].privacy_patterns == "email"
    assert rows[0].backend == "local"
    assert rows[0].status == "ok"


def test_dead_local_falls_back_to_cloud(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    config = make_config(tmp_path)
    fake = FakeBackend()
    fake.fail.add("local")
    result = handle(user(EASY), config, fake, source="ask")
    assert result.ok
    assert result.backend_used == "cloud"
    assert result.fallback
    assert result.model == "grok-4.7"
    assert "local down" in result.fallback_reason
    assert [call[1] for call in fake.calls] == ["local", "cloud"]


def test_missing_cloud_key_falls_back_to_local(tmp_path, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    config = make_config(tmp_path)
    fake = FakeBackend()
    result = handle(user(HARD), config, fake, source="ask")
    assert result.ok
    assert result.backend_used == "local"
    assert result.fallback
    assert "XAI_API_KEY" in result.fallback_reason
    assert [call[1] for call in fake.calls] == ["local"]


def test_dead_cloud_falls_back_to_local(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    config = make_config(tmp_path)
    fake = FakeBackend()
    fake.fail.add("cloud")
    result = handle(user(HARD), config, fake, source="serve")
    assert result.backend_used == "local"
    assert result.fallback
    assert [call[1] for call in fake.calls] == ["cloud", "local"]


def test_both_backends_down(tmp_path, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    config = make_config(tmp_path)
    fake = FakeBackend()
    fake.fail.add("local")
    result = handle(user(EASY), config, fake, source="ask")
    assert result.ok is False
    assert result.status_code == 502
    assert "XAI_API_KEY" in (result.error_message or "")
    rows = read_all(config)
    assert rows[0].status == "error"
    assert rows[0].estimated_saved_usd == 0


def test_privacy_never_calls_cloud_even_when_local_is_down(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    config = make_config(tmp_path)
    fake = FakeBackend()
    fake.fail.add("local")
    result = handle(user("user@example.com " + HARD), config, fake, source="ask", force="cloud")
    assert result.ok is False
    assert result.status_code == 503
    assert result.decision.privacy_forced
    assert "was not contacted" in (result.error_message or "")
    assert "user@example.com" not in (result.error_message or "")
    assert [call[1] for call in fake.calls] == ["local"]


def test_terminal_400_does_not_fall_back(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    config = make_config(tmp_path)
    fake = FakeBackend()
    fake.fail.add("local")
    fake.nonretryable.add("local")
    result = handle(user(EASY), config, fake, source="ask")
    assert result.ok is False
    assert result.status_code == 400
    assert [call[1] for call in fake.calls] == ["local"]


def test_model_override_is_not_sent_to_the_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    config = make_config(tmp_path)
    fake = FakeBackend()
    fake.fail.add("local")
    result = handle(
        user(EASY),
        config,
        fake,
        source="ask",
        model_hint="local:custom-model",
    )
    assert result.ok
    assert result.backend_used == "cloud"
    assert fake.calls[0] == ("complete", "local", "custom-model", fake.calls[0][3], "ollama")
    assert fake.calls[1][1] == "cloud"
    assert fake.calls[1][2] == "grok-4.7"


def test_cloud_model_override(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    config = make_config(tmp_path)
    fake = FakeBackend()
    result = handle(user(EASY), config, fake, source="ask", model_hint="cloud:grok-4.6")
    assert result.backend_used == "cloud"
    assert result.model == "grok-4.6"
    assert fake.calls[0][4] == "test-key"


def test_classifier_can_send_an_easy_prompt_to_cloud(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    config = make_config(tmp_path, {"classifier": {"enabled": True, "mode": "blend"}})
    fake = FakeBackend()
    fake.classifier_text = "0.95"
    result = handle(user(EASY), config, fake, source="ask")
    assert result.backend_used == "cloud"
    kinds = [call[1] for call in fake.calls]
    assert kinds == ["local", "cloud"]
    assert "routing classifier" in fake.calls[0][3]["messages"][0]["content"]


def test_classifier_failure_still_routes_on_rules(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    config = make_config(tmp_path, {"classifier": {"enabled": True, "mode": "replace"}})
    fake = FakeBackend()
    fake.classifier_error = True
    result = handle(user(HARD), config, fake, source="ask")
    assert result.backend_used == "cloud"
    assert "unavailable" in result.decision.why()


def test_temperature_is_forwarded(tmp_path):
    config = make_config(tmp_path)
    fake = FakeBackend()
    handle(
        user(EASY),
        config,
        fake,
        source="serve",
        request_payload={"model": "grok-bridge", "temperature": 0.2, "messages": user(EASY)},
    )
    assert fake.calls[0][3]["temperature"] == 0.2
    assert fake.calls[0][3]["model"] == "llama3.2"
    assert fake.calls[0][3]["stream"] is False
