"""The OpenAI-compatible proxy."""

from __future__ import annotations

from starlette.testclient import TestClient

from grok_bridge.logstore import read_all
from grok_bridge.server import create_app, targets_this_server
from tests.conftest import make_config
from tests.fakes import FakeBackend
from tests.test_router import EASY, HARD


def _client(tmp_path, fake: FakeBackend, extra: dict | None = None):
    config = make_config(tmp_path, extra)
    app = create_app(config, fake)
    return TestClient(app), config


def test_models_and_health(tmp_path):
    client, _config = _client(tmp_path, FakeBackend())
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    models = client.get("/v1/models")
    ids = {item["id"] for item in models.json()["data"]}
    assert "grok-bridge" in ids
    assert "local" in ids
    assert "cloud" in ids
    assert client.get("/v1/models/grok-bridge").status_code == 200
    assert client.get("/v1/models/gpt-4").status_code == 404


def test_chat_sets_the_route_header(tmp_path):
    fake = FakeBackend()
    client, config = _client(tmp_path, fake)
    response = client.post(
        "/v1/chat/completions",
        json={"model": "grok-bridge", "messages": [{"role": "user", "content": EASY}]},
    )
    assert response.status_code == 200
    assert response.headers["x-grok-bridge-route"] == "local"
    assert response.headers["x-grok-bridge-fallback"] == "false"
    assert response.json()["choices"][0]["message"]["content"] == "ack"
    assert read_all(config)[0].source == "serve"
    assert fake.calls[0][3]["model"] == "llama3.2"


def test_force_header_and_streaming(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    fake = FakeBackend()
    client, config = _client(tmp_path, fake)
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "grok-bridge",
            "stream": True,
            "messages": [{"role": "user", "content": HARD}],
        },
        headers={"x-grok-bridge-force": "local"},
    ) as response:
        assert response.status_code == 200
        assert response.headers["x-grok-bridge-route"] == "local"
        body = response.read()
    assert b"ack" in body
    assert [call[0] for call in fake.calls] == ["stream"]
    assert read_all(config)[0].status == "ok"
    assert read_all(config)[0].backend == "local"


def test_privacy_header_and_no_cloud_call(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    fake = FakeBackend()
    client, _config = _client(tmp_path, fake)
    response = client.post(
        "/v1/chat/completions",
        json={"model": "cloud", "messages": [{"role": "user", "content": "user@example.com"}]},
    )
    assert response.status_code == 200
    assert response.headers["x-grok-bridge-route"] == "local"
    assert response.headers["x-grok-bridge-privacy"] == "local-only"
    assert "user@example.com" not in response.headers["x-grok-bridge-reason"]
    assert [call[1] for call in fake.calls] == ["local"]


def test_proxy_auth_and_bad_json(tmp_path):
    client, _config = _client(tmp_path, FakeBackend(), {"server": {"api_key": "secret"}})
    denied = client.post(
        "/v1/chat/completions",
        json={"model": "grok-bridge", "messages": [{"role": "user", "content": EASY}]},
    )
    assert denied.status_code == 401
    allowed = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer secret"},
        json={"model": "grok-bridge", "messages": [{"role": "user", "content": EASY}]},
    )
    assert allowed.status_code == 200
    garbage = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer secret"},
        content=b"not-json",
    )
    assert garbage.status_code == 400


def test_upstream_failure_is_a_json_error(tmp_path, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    fake = FakeBackend()
    fake.fail.add("local")
    client, _config = _client(tmp_path, fake)
    response = client.post(
        "/v1/chat/completions",
        json={"model": "grok-bridge", "messages": [{"role": "user", "content": EASY}]},
    )
    assert response.status_code == 502
    assert response.headers["x-grok-bridge-route"] == "none"
    assert "error" in response.json()


def test_bind_collision_detection():
    assert targets_this_server("http://127.0.0.1:8088/v1", "127.0.0.1", 8088)
    assert targets_this_server("http://localhost:8088/v1", "0.0.0.0", 8088)
    assert not targets_this_server("http://localhost:11434/v1", "127.0.0.1", 8088)
    assert not targets_this_server("https://api.x.ai/v1", "127.0.0.1", 8088)
