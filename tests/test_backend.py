"""The HTTP client against a mock transport. No sockets."""

from __future__ import annotations

import json

import httpx
import pytest

from grok_bridge.backend import BackendClient, Target, UpstreamStream
from grok_bridge.errors import BackendError


def _target(name: str = "cloud") -> Target:
    if name == "cloud":
        return Target("cloud", "https://api.x.ai/v1", "grok-4.7", "test-key", 5)
    return Target("local", "http://localhost:11434/v1", "llama3.2", "ollama", 5)


def test_complete_sends_the_openai_body_and_parses_usage():
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.x.ai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        assert request.headers["user-agent"].startswith("grok-bridge/")
        body = json.loads(request.content)
        assert body["model"] == "grok-4.7"
        assert body["messages"][0]["content"] == "hi"
        assert body["stream"] is False
        return httpx.Response(
            200,
            json={
                "model": "grok-4.7",
                "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            },
        )

    result = BackendClient(transport=httpx.MockTransport(handler)).complete(
        _target(),
        {"model": "grok-4.7", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert result.text == "hello"
    assert result.prompt_tokens == 5
    assert result.completion_tokens == 1


def test_retryable_and_terminal_status_codes():
    def handler(request: httpx.Request) -> httpx.Response:
        code = 503 if request.url.host == "down.test" else 400
        return httpx.Response(code, text="nope")

    down = Target("local", "http://down.test/v1", "m", None, 5)
    with pytest.raises(BackendError) as retryable:
        BackendClient(transport=httpx.MockTransport(handler)).complete(down, {"messages": []})
    assert retryable.value.retryable
    assert retryable.value.status_code == 503

    bad = Target("local", "http://bad.test/v1", "m", None, 5)
    with pytest.raises(BackendError) as terminal:
        BackendClient(transport=httpx.MockTransport(handler)).complete(bad, {"messages": []})
    assert terminal.value.retryable is False
    assert terminal.value.status_code == 400


def test_connection_error_is_retryable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(BackendError) as exc:
        BackendClient(transport=httpx.MockTransport(handler)).complete(_target("local"), {})
    assert exc.value.retryable
    assert "unreachable" in str(exc.value)


def test_stream_forwards_bytes_and_reads_usage():
    sse = (
        b'data: {"choices":[{"delta":{"content":"ab"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"c"}}],'
        b'"usage":{"prompt_tokens":8,"completion_tokens":2}}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, content=sse)

    stream = BackendClient(transport=httpx.MockTransport(handler)).open_stream(
        _target("local"),
        {"model": "llama3.2", "messages": [], "stream": True},
    )
    assert b"".join(stream) == sse
    assert stream.observed_text == "abc"
    assert stream.prompt_tokens == 8
    assert stream.completion_tokens == 2


def test_split_sse_chunks_are_reassembled():
    def chunks():
        yield b'data: {"choices":[{"del'
        yield b'ta":{"content":"z"}}]}\n\n'

    stream = UpstreamStream(_iterator=chunks())
    assert b"".join(stream) == b'data: {"choices":[{"delta":{"content":"z"}}]}\n\n'
    assert stream.observed_text == "z"
