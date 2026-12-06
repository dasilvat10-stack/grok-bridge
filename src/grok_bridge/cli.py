"""Command line: init, route, ask, serve, stats, doctor."""

from __future__ import annotations

import argparse
import json
import os
import sys

from grok_bridge import __version__
from grok_bridge.backend import BackendClient
from grok_bridge.config import AppConfig, load_config, write_default_config
from grok_bridge.errors import ConfigError, RequestError
from grok_bridge.server import serve
from grok_bridge.service import handle, prepare_decision
from grok_bridge.stats import collect, parse_since, render, to_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grok-bridge",
        description=(
            "Route easy prompts to a local OpenAI-compatible model and hard ones to Grok. "
            "Decisions are scored, printed, and logged."
        ),
    )
    parser.add_argument("--config", help="config file (default: ~/.config/grok-bridge/config.yaml)")
    parser.add_argument("--version", action="version", version=f"grok-bridge {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="write the default config file")
    init.add_argument("--force", action="store_true", help="replace an existing config file")

    route = commands.add_parser("route", help="print the routing decision without answering")
    _add_prompt_args(route)

    ask = commands.add_parser("ask", help="route a prompt and print the answer")
    _add_prompt_args(ask)

    server = commands.add_parser("serve", help="run an OpenAI-compatible routing proxy")
    server.add_argument("--host", help="bind address (default from config)")
    server.add_argument("--port", type=int, help="bind port (default from config)")

    stats = commands.add_parser("stats", help="summarize the usage log")
    stats.add_argument("--json", action="store_true", help="print JSON")
    stats.add_argument("--since", help="window: 24h, 7d, or YYYY-MM-DD")

    commands.add_parser(
        "doctor", help="check config, the local server, and whether a cloud key is set"
    )
    return parser


def _add_prompt_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("prompt", help='the user prompt, or "-" to read stdin')
    parser.add_argument("--system", help="optional system message placed before the prompt")
    parser.add_argument(
        "--model",
        help="routing hint: grok-bridge, local, cloud, local:<name>, cloud:<name>",
    )
    parser.add_argument("--local", action="store_true", help="force the local model")
    parser.add_argument(
        "--cloud", action="store_true", help="force Grok, unless a privacy rule matches"
    )
    parser.add_argument("--explain", action="store_true", help="print each rule's contribution")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 1
    try:
        return _dispatch(args)
    except ConfigError as exc:
        print(f"grok-bridge: {exc}", file=sys.stderr)
        return 1
    except RequestError as exc:
        print(f"grok-bridge: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "init":
        path = write_default_config(args.config, force=args.force)
        print(f"wrote {path}")
        return 0
    config = load_config(args.config)
    if not config.exists:
        print(
            f"grok-bridge: no config at {config.path}; using defaults. "
            "Run `grok-bridge init` to write one.",
            file=sys.stderr,
        )
    if args.command == "route":
        return _route(args, config)
    if args.command == "ask":
        return _ask(args, config)
    if args.command == "serve":
        return _serve(args, config)
    if args.command == "stats":
        return _stats(args, config)
    if args.command == "doctor":
        return _doctor(config)
    print(f"grok-bridge: unknown command {args.command}", file=sys.stderr)
    return 2


def _messages(args: argparse.Namespace) -> list[dict]:
    prompt = args.prompt
    if prompt == "-":
        prompt = sys.stdin.read()
    if not prompt.strip():
        raise RequestError("prompt is empty")
    messages: list[dict] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt.strip()})
    return messages


def _force(args: argparse.Namespace) -> str | None:
    if args.local and args.cloud:
        raise RequestError("use only one of --local and --cloud")
    if args.local:
        return "local"
    if args.cloud:
        return "cloud"
    return None


def _route(args: argparse.Namespace, config: AppConfig) -> int:
    decision, _, _ = prepare_decision(
        _messages(args),
        config,
        BackendClient(),
        force=_force(args),
        model_hint=args.model,
    )
    print(decision.route_banner(), flush=True)
    print(decision.explain(), flush=True)
    return 0


def _ask(args: argparse.Namespace, config: AppConfig) -> int:
    result = handle(
        _messages(args),
        config,
        BackendClient(),
        source="ask",
        force=_force(args),
        model_hint=args.model,
        stream=False,
    )
    if result.ok:
        banner = result.decision.route_banner(
            used=result.backend_used,
            fallback_reason=result.fallback_reason or None,
        )
    else:
        banner = result.decision.route_banner()
    print(banner, file=sys.stderr, flush=True)
    if args.explain:
        print(result.decision.explain(), file=sys.stderr, flush=True)
        if result.fallback_reason:
            print(f"fallback: {result.fallback_reason}", file=sys.stderr, flush=True)
    if not result.ok:
        print(f"grok-bridge: {result.error_message}", file=sys.stderr, flush=True)
        return 1
    text = result.text
    sys.stdout.write(text)
    if not text.endswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.flush()
    return 0


def _serve(args: argparse.Namespace, config: AppConfig) -> int:
    host = args.host or config.server.host
    port = args.port if args.port is not None else config.server.port
    serve(config, host, port)
    return 0


def _stats(args: argparse.Namespace, config: AppConfig) -> int:
    since = None
    if args.since:
        try:
            since = parse_since(args.since)
        except ValueError as exc:
            print(f"grok-bridge: {exc}", file=sys.stderr)
            return 2
    summary = collect(config, since=since, since_label=args.since)
    if args.json:
        print(json.dumps(to_json(summary), indent=2))
    else:
        print(render(summary))
    return 0


def _doctor(config: AppConfig) -> int:
    found = "found" if config.exists else "missing, using defaults"
    print(f"config: {config.path} ({found})")
    print(f"local: {config.local.base_url}  model {config.local.model}")
    client = BackendClient()
    up, detail = client.probe(config.local.base_url, config.local.api_key.strip() or None)
    print(f"local probe: {'up' if up else 'down'} ({detail})")
    key_set = bool(os.environ.get(config.cloud.api_key_env, "").strip())
    print(f"cloud: {config.cloud.base_url}  model {config.cloud.model}")
    state = "set" if key_set else "not set"
    print(f"cloud key {config.cloud.api_key_env}: {state}")
    privacy = "on" if config.privacy.enabled else "off"
    names = ", ".join(pattern.name for pattern in config.privacy.patterns) or "none"
    print(f"privacy: {privacy} ({names})")
    logging = "on" if config.logging.enabled else "off"
    print(f"log: {config.logging.path} ({config.logging.format}, {logging})")
    if up or key_set:
        return 0
    print("neither backend is usable: local is down and the cloud key is not set", file=sys.stderr)
    return 1
