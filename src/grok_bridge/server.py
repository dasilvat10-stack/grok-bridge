"""OpenAI-compatible proxy.

Point any client at ``http://127.0.0.1:8088/v1``. The ``model`` field is a
routing hint (``grok-bridge``, ``local``, ``cloud``, ``local:<name>``,
``cloud:<name>``). The upstream model name comes from the config file.
Successful responses carry ``x-grok-bridge-route``.
"""

from __future__ import annotations

import asyncio
import json
import secrets
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from grok_bridge import __version__
from grok_bridge.backend import BackendClient
from grok_bridge.config import AppConfig
from grok_bridge.errors import ConfigError, RequestError
from grok_bridge.router import is_routing_model
from grok_bridge.service import HandleResult, handle, iter_stream

_LOOPBACKS = {"localhost", "127.0.0.1", "::1"}
_WILDCARDS = {"0.0.0.0", "::"}


def targets_this_server(base_url: str, host: str, port: int) -> bool:
    """True when `base_url` would call the proxy we are about to bind."""
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"}:
        return False
    try:
        target_port = parsed.port
    except ValueError:
        return False
    if target_port is None:
        target_port = 443 if parsed.scheme == "https" else 80
    if target_port != port:
        return False
    target = (parsed.hostname or "").lower().strip("[]")
    bind = host.lower().strip("[]")
    if target == bind:
        return True
    if bind in _LOOPBACKS | _WILDCARDS and target in _LOOPBACKS:
        return True
    if target in _WILDCARDS and bind in _LOOPBACKS:
        return True
    return False


def _error(message: str, error_type: str, code: str) -> dict:
    return {"error": {"message": message, "type": error_type, "code": code}}


def model_cards() -> list[dict]:
    specs = (
        ("grok-bridge", "Score the prompt and pick a backend"),
        ("auto", "Same as grok-bridge"),
        ("router", "Same as grok-bridge"),
        ("grok-bridge-local", "Force the local model"),
        ("local", "Force the local model"),
        ("grok-bridge-cloud", "Force Grok"),
        ("cloud", "Force Grok"),
        ("grok", "Force Grok"),
    )
    return [
        {
            "id": model_id,
            "object": "model",
            "created": 0,
            "owned_by": "grok-bridge",
            "description": description,
        }
        for model_id, description in specs
    ]


def _authorized(request: Request, config: AppConfig) -> bool:
    expected = config.server.api_key
    if not expected:
        return True
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or len(token) != len(expected):
        return False
    return secrets.compare_digest(token, expected)


def create_app(config: AppConfig, client: BackendClient | None = None) -> FastAPI:
    app = FastAPI(
        title="grok-bridge", version=__version__, docs_url=None, redoc_url=None, openapi_url=None
    )
    app.state.config = config
    app.state.client = client or BackendClient()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/models")
    def list_models() -> dict:
        return {"object": "list", "data": model_cards()}

    @app.get("/v1/models/{model_id}")
    def get_model(model_id: str) -> JSONResponse:
        for card in model_cards():
            if card["id"] == model_id:
                return JSONResponse(card)
        if is_routing_model(model_id):
            return JSONResponse(
                {
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "grok-bridge",
                }
            )
        return JSONResponse(
            _error(
                f"model {model_id!r} is not a grok-bridge routing id",
                "invalid_request_error",
                "model_not_found",
            ),
            status_code=404,
        )

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(request: Request) -> JSONResponse | StreamingResponse:
        if not _authorized(request, config):
            return JSONResponse(
                _error("invalid proxy token", "invalid_request_error", "unauthorized"),
                status_code=401,
            )
        try:
            payload = await request.json()
        except json.JSONDecodeError:
            return JSONResponse(
                _error("request body must be JSON", "invalid_request_error", "invalid_json"),
                status_code=400,
            )
        if not isinstance(payload, dict):
            return JSONResponse(
                _error(
                    "request body must be a JSON object", "invalid_request_error", "invalid_json"
                ),
                status_code=400,
            )
        stream = payload.get("stream", False)
        if not isinstance(stream, bool):
            return JSONResponse(
                _error("stream must be true or false", "invalid_request_error", "invalid_stream"),
                status_code=400,
            )
        model_hint = payload.get("model")
        if model_hint is not None and not isinstance(model_hint, str):
            return JSONResponse(
                _error("model must be a string", "invalid_request_error", "invalid_model"),
                status_code=400,
            )
        force_header = request.headers.get("x-grok-bridge-force")
        force: str | None = None
        if force_header is not None:
            force = force_header.strip().lower()
            if force not in {"local", "cloud"}:
                return JSONResponse(
                    _error(
                        "x-grok-bridge-force must be local or cloud",
                        "invalid_request_error",
                        "invalid_force",
                    ),
                    status_code=400,
                )
        try:
            result: HandleResult = await asyncio.to_thread(
                handle,
                payload.get("messages"),
                config,
                app.state.client,
                source="serve",
                force=force,
                model_hint=model_hint,
                stream=stream,
                request_payload=payload,
            )
        except RequestError as exc:
            return JSONResponse(
                _error(str(exc), "invalid_request_error", "invalid_request"),
                status_code=400,
            )
        if result.stream is not None:
            return StreamingResponse(
                iter_stream(config, result),
                status_code=200,
                media_type="text/event-stream",
                headers=result.headers(),
            )
        return JSONResponse(
            result.body or {}, status_code=result.status_code, headers=result.headers()
        )

    return app


def check_bind(config: AppConfig, host: str, port: int) -> None:
    for label, base_url in (("local", config.local.base_url), ("cloud", config.cloud.base_url)):
        if targets_this_server(base_url, host, port):
            raise ConfigError(
                f"{label}.base_url {base_url} points at this proxy ({host}:{port}). "
                "Use the real model server URL, or bind grok-bridge on another port."
            )


def serve(config: AppConfig, host: str, port: int, client: BackendClient | None = None) -> None:
    check_bind(config, host, port)
    import uvicorn

    app = create_app(config, client)
    uvicorn.run(app, host=host, port=port, log_level="info")
