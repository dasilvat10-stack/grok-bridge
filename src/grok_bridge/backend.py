"""HTTP calls to an OpenAI-compatible chat server.

The local server and Grok's API share this client. A failure that means
"this backend cannot answer" is marked retryable so the router can try the
other one. A 400-class rejection is not retried: the other backend would
see the same body.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field

import httpx

from grok_bridge import __version__
from grok_bridge.errors import BackendError

RETRYABLE_STATUS = {401, 403, 404, 408, 409, 425, 429, 500, 502, 503, 504}
_ERROR_BODY_LIMIT = 300


@dataclass
class Target:
    name: str
    base_url: str
    model: str
    api_key: str | None
    timeout: float


@dataclass
class UpstreamResult:
    body: dict
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None


@dataclass
class UpstreamStream:
    """Bytes from the upstream SSE response, plus whatever usage we could see."""

    _iterator: Iterator[bytes]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    observed_text: str = ""
    saw_usage: bool = False
    _closed: bool = False
    _buffer: bytearray = field(default_factory=bytearray)
    _raw_close: object = None

    def __iter__(self) -> Iterator[bytes]:
        try:
            for chunk in self._iterator:
                self._observe_chunk(chunk)
                yield chunk
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        closer = self._raw_close
        if callable(closer):
            closer()

    def _observe_chunk(self, chunk: bytes) -> None:
        self._buffer.extend(chunk)
        while b"\n" in self._buffer:
            line, _, rest = self._buffer.partition(b"\n")
            self._buffer = bytearray(rest)
            _observe_sse_line(line.decode("utf-8", "replace"), self)
        # Keep a partial line in the buffer. Cap it so a broken server cannot
        # grow memory without bound while we wait for a newline.
        if len(self._buffer) > 1_000_000:
            self._buffer = self._buffer[-10_000:]


def _observe_sse_line(line: str, stream: UpstreamStream) -> None:
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return
    data = stripped[5:].strip()
    if not data or data == "[DONE]":
        return
    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return
    if not isinstance(payload, dict):
        return
    prompt, completion = usage_from_body(payload)
    if prompt is not None:
        stream.prompt_tokens = prompt
        stream.saw_usage = True
    if completion is not None:
        stream.completion_tokens = completion
        stream.saw_usage = True
    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta") or {}
        message = choice.get("message") or {}
        for container in (delta, message):
            if not isinstance(container, dict):
                continue
            content = container.get("content")
            if isinstance(content, str):
                stream.observed_text += content


def usage_from_body(body: dict) -> tuple[int | None, int | None]:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return None, None
    prompt = _as_int(usage.get("prompt_tokens"))
    if prompt is None:
        prompt = _as_int(usage.get("input_tokens"))
    completion = _as_int(usage.get("completion_tokens"))
    if completion is None:
        completion = _as_int(usage.get("output_tokens"))
    return prompt, completion


def completion_text(body: dict) -> str:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return "" if content is None else str(content)


def _as_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _headers(api_key: str | None) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "User-Agent": f"grok-bridge/{__version__}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _clip(text: str) -> str:
    flat = " ".join(text.split())
    if len(flat) > _ERROR_BODY_LIMIT:
        return flat[:_ERROR_BODY_LIMIT] + "..."
    return flat


def _status_error(name: str, status_code: int, body: str) -> BackendError:
    detail = _clip(body) or "empty body"
    retryable = status_code in RETRYABLE_STATUS
    return BackendError(
        f"{name} returned HTTP {status_code}: {detail}",
        retryable=retryable,
        status_code=status_code,
    )


class BackendClient:
    """Small wrapper so tests can pass ``transport=httpx.MockTransport(...)``."""

    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        self._transport = transport

    def complete(self, target: Target, payload: dict) -> UpstreamResult:
        url = target.base_url.rstrip("/") + "/chat/completions"
        try:
            with httpx.Client(
                transport=self._transport, timeout=target.timeout, trust_env=False
            ) as client:
                response = client.post(url, headers=_headers(target.api_key), json=payload)
        except httpx.TimeoutException as exc:
            raise BackendError(
                f"{target.name} timed out",
                retryable=True,
            ) from exc
        except httpx.TransportError as exc:
            raise BackendError(
                f"{target.name} is unreachable ({exc.__class__.__name__})",
                retryable=True,
            ) from exc
        if response.status_code >= 400:
            raise _status_error(target.name, response.status_code, response.text)
        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            raise BackendError(
                f"{target.name} returned non-JSON",
                retryable=False,
                status_code=response.status_code,
            ) from exc
        if not isinstance(body, dict):
            raise BackendError(
                f"{target.name} returned a JSON {type(body).__name__}, expected an object",
                retryable=False,
                status_code=response.status_code,
            )
        prompt, completion = usage_from_body(body)
        return UpstreamResult(
            body=body,
            text=completion_text(body),
            prompt_tokens=prompt,
            completion_tokens=completion,
        )

    def open_stream(self, target: Target, payload: dict) -> UpstreamStream:
        url = target.base_url.rstrip("/") + "/chat/completions"
        client = httpx.Client(transport=self._transport, timeout=target.timeout, trust_env=False)
        try:
            request = client.build_request(
                "POST",
                url,
                headers=_headers(target.api_key),
                json=payload,
            )
            response = client.send(request, stream=True)
        except httpx.TimeoutException as exc:
            client.close()
            raise BackendError(f"{target.name} timed out", retryable=True) from exc
        except httpx.TransportError as exc:
            client.close()
            raise BackendError(
                f"{target.name} is unreachable ({exc.__class__.__name__})",
                retryable=True,
            ) from exc
        if response.status_code >= 400:
            try:
                raw = response.read().decode("utf-8", "replace")
            except httpx.HTTPError:
                raw = ""
            response.close()
            client.close()
            raise _status_error(target.name, response.status_code, raw)

        def _close() -> None:
            response.close()
            client.close()

        return UpstreamStream(_iterator=response.iter_bytes(), _raw_close=_close)

    def probe(
        self, base_url: str, api_key: str | None, *, timeout: float = 3.0
    ) -> tuple[bool, str]:
        url = base_url.rstrip("/") + "/models"
        try:
            response = httpx.get(
                url,
                headers=_headers(api_key),
                timeout=timeout,
                trust_env=False,
            )
        except httpx.TimeoutException:
            return False, "timed out"
        except httpx.TransportError as exc:
            return False, f"unreachable ({exc.__class__.__name__})"
        if response.status_code == 200:
            return True, "ok"
        return False, f"HTTP {response.status_code}"
