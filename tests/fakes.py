"""In-process backends for the router tests."""

from __future__ import annotations

from grok_bridge.backend import UpstreamResult
from grok_bridge.errors import BackendError
from grok_bridge.service import CLASSIFIER_SYSTEM


def _body(model: str, text: str, prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }


class FakeStream:
    def __init__(
        self, payload: bytes, text: str, prompt_tokens: int, completion_tokens: int
    ) -> None:
        self._payload = payload
        self.observed_text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.saw_usage = True
        self.closed = False

    def __iter__(self):
        yield self._payload

    def close(self) -> None:
        self.closed = True


class FakeBackend:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.fail: set[str] = set()
        self.nonretryable: set[str] = set()
        self.text = "ack"
        self.classifier_text = "0.10"
        self.classifier_error = False
        self.stream_bytes = b'data: {"choices":[{"delta":{"content":"ack"}}]}\n\n'

    def complete(self, target, payload: dict) -> UpstreamResult:
        self.calls.append(("complete", target.name, target.model, payload, target.api_key))
        self._maybe_fail(target, payload)
        text = self.classifier_text if _is_classifier(payload) else self.text
        tokens = (5, 1) if _is_classifier(payload) else (20, 4)
        return UpstreamResult(
            body=_body(target.model, text, tokens[0], tokens[1]),
            text=text,
            prompt_tokens=tokens[0],
            completion_tokens=tokens[1],
        )

    def open_stream(self, target, payload: dict) -> FakeStream:
        self.calls.append(("stream", target.name, target.model, payload, target.api_key))
        self._maybe_fail(target, payload)
        return FakeStream(self.stream_bytes, "ack", 20, 1)

    def _maybe_fail(self, target, payload: dict) -> None:
        if _is_classifier(payload):
            if self.classifier_error or target.name in self.fail:
                raise BackendError(f"{target.name} down", retryable=True)
            return
        if target.name in self.fail:
            retryable = target.name not in self.nonretryable
            raise BackendError(
                f"{target.name} down",
                retryable=retryable,
                status_code=None if retryable else 400,
            )


def _is_classifier(payload: dict) -> bool:
    for message in payload.get("messages") or []:
        if message.get("role") == "system" and message.get("content") == CLASSIFIER_SYSTEM:
            return True
    return False
