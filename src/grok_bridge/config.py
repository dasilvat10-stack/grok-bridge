"""YAML config at ~/.config/grok-bridge/config.yaml.

Missing keys inherit the defaults baked into this module. `grok-bridge init`
writes the commented template, which parses back to those same defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from grok_bridge.errors import ConfigError
from grok_bridge.privacy import CompiledPattern, compile_patterns

CONFIG_ENV = "GROK_BRIDGE_CONFIG"

DEFAULT_KEYWORDS: tuple[str, ...] = (
    "code",
    "coding",
    "debug",
    "refactor",
    "architecture",
    "analysis",
    "analyze",
    "analyse",
    "reasoning",
    "reason",
    "prove",
    "proof",
    "algorithm",
    "optimize",
    "optimise",
)

# Short-context public rates for grok-4.7 (<200k prompt tokens), from
# https://docs.x.ai/developers/models — input $2.00 / 1M, output $6.00 / 1M.
# At or above 200k prompt tokens the same page lists $4.00 / $12.00.
# Cached-input discounts and reasoning-token billing are not modeled.
DEFAULT_PATTERNS: tuple[dict[str, object], ...] = (
    {
        "name": "email",
        "regex": r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b",
    },
    {
        "name": "us_ssn",
        "regex": r"\b\d{3}-\d{2}-\d{4}\b",
    },
    {
        "name": "credit_card",
        "regex": r"\b(?:\d[ -]?){13,19}\b",
        "luhn": True,
    },
    {
        "name": "phone",
        "regex": r"\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b",
    },
    {
        "name": "api_key",
        "regex": r"\b(?:sk|xai|ghp|github_pat|AKIA)[-_][A-Za-z0-9_\-]{16,}\b",
    },
    {
        "name": "private_key",
        "regex": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    },
)


def _defaults() -> dict:
    return {
        "local": {
            "base_url": "http://localhost:11434/v1",
            "model": "llama3.2",
            "api_key": "ollama",
            "timeout_seconds": 60,
        },
        "cloud": {
            "base_url": "https://api.x.ai/v1",
            "model": "grok-4.7",
            "api_key_env": "XAI_API_KEY",
            "timeout_seconds": 120,
        },
        "routing": {
            "cloud_threshold": 0.45,
            "rules": {
                "token_length": {
                    "enabled": True,
                    "weight": 0.50,
                    "soft_limit": 500,
                    "hard_limit": 2500,
                },
                "keywords": {
                    "enabled": True,
                    "weight": 0.50,
                    "saturate": 2,
                    "patterns": list(DEFAULT_KEYWORDS),
                },
                "attachments": {
                    "enabled": True,
                    "weight": 0.50,
                },
                "conversation_depth": {
                    "enabled": True,
                    "weight": 0.45,
                    "soft_limit": 8,
                    "hard_limit": 24,
                },
                "explicit_hints": {
                    "enabled": True,
                    "local": ["[local]", "[[local]]", "route:local"],
                    "cloud": ["[cloud]", "[[cloud]]", "route:cloud", "[grok]"],
                },
            },
        },
        "classifier": {
            "enabled": False,
            "mode": "blend",
            "weight": 0.50,
            "timeout_seconds": 15,
        },
        "privacy": {
            "enabled": True,
            "patterns": [dict(item) for item in DEFAULT_PATTERNS],
        },
        "logging": {
            "enabled": True,
            "format": "sqlite",
            "path": "",
        },
        "pricing": {
            "currency": "USD",
            "cloud_input_per_million": 2.0,
            "cloud_output_per_million": 6.0,
            "local_input_per_million": 0.0,
            "local_output_per_million": 0.0,
            "long_context_prompt_tokens": 200_000,
            "long_context_input_per_million": 4.0,
            "long_context_output_per_million": 12.0,
        },
        "server": {
            "host": "127.0.0.1",
            "port": 8088,
            "api_key": "",
        },
    }


DEFAULTS: dict = _defaults()

# Comments here are the user-facing config reference that `init` installs.
# tests/test_config.py checks that this document parses to DEFAULTS.
TEMPLATE = r"""# grok-bridge configuration
# Written by `grok-bridge init`. Missing keys fall back to these defaults.
# The cloud API key is NOT stored here. Export XAI_API_KEY instead.

local:
  # Any OpenAI-compatible server. Ollama is the default.
  # LM Studio is often http://localhost:1234/v1
  # llama.cpp server is often http://127.0.0.1:8080/v1
  base_url: http://localhost:11434/v1
  model: llama3.2
  # Sent as a Bearer token. Ollama ignores it. Do not put a cloud key here.
  api_key: ollama
  timeout_seconds: 60

cloud:
  base_url: https://api.x.ai/v1
  # Model id sent to Grok. grok-4.7 is the model the public docs currently
  # recommend for code and chat: https://docs.x.ai/developers/models
  model: grok-4.7
  api_key_env: XAI_API_KEY
  timeout_seconds: 120

routing:
  # Score is the sum of (rule value * weight), capped at 1.
  # Weights are NOT renormalized, so a single strong rule can cross this.
  # score >= cloud_threshold routes to Grok. Otherwise the prompt stays local.
  cloud_threshold: 0.45
  rules:
    token_length:
      enabled: true
      weight: 0.50
      # Estimated tokens (about 4 characters each). 0 at or below soft_limit,
      # 1 at or above hard_limit, linear in between.
      soft_limit: 500
      hard_limit: 2500
    keywords:
      enabled: true
      weight: 0.50
      # Distinct hits in the latest user message, divided by saturate, capped at 1.
      # Single words use word boundaries. Phrases match as written.
      saturate: 2
      patterns:
        - code
        - coding
        - debug
        - refactor
        - architecture
        - analysis
        - analyze
        - analyse
        - reasoning
        - reason
        - prove
        - proof
        - algorithm
        - optimize
        - optimise
    attachments:
      enabled: true
      weight: 0.50
    conversation_depth:
      enabled: true
      weight: 0.45
      soft_limit: 8
      hard_limit: 24
    # Hints in the latest user message override the score.
    # They do not override a privacy match. If both kinds match, local wins.
    explicit_hints:
      enabled: true
      local:
        - "[local]"
        - "[[local]]"
        - "route:local"
      cloud:
        - "[cloud]"
        - "[[cloud]]"
        - "route:cloud"
        - "[grok]"

classifier:
  # When enabled, the local model scores difficulty from 0 to 1.
  # blend: add weight * score on top of the rules (then cap at 1).
  # replace: the classifier score IS the score. If it fails, rules are used.
  enabled: false
  mode: blend
  weight: 0.50
  timeout_seconds: 15

privacy:
  # A match forces the local model. Grok is never called for that request,
  # even with --cloud, and a dead local server does not fall back to the cloud.
  # Only pattern names are logged, never the text that matched.
  enabled: true
  patterns:
    - name: email
      regex: '\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b'
    - name: us_ssn
      regex: '\b\d{3}-\d{2}-\d{4}\b'
    - name: credit_card
      regex: '\b(?:\d[ -]?){13,19}\b'
      luhn: true
    - name: phone
      regex: '\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b'
    - name: api_key
      regex: '\b(?:sk|xai|ghp|github_pat|AKIA)[-_][A-Za-z0-9_\-]{16,}\b'
    - name: private_key
      regex: '-----BEGIN [A-Z ]*PRIVATE KEY-----'

logging:
  # sqlite or jsonl. Prompts are not stored.
  enabled: true
  format: sqlite
  # Empty uses ~/.local/share/grok-bridge/usage.sqlite (or usage.jsonl).
  path: ""

pricing:
  # ESTIMATES. grok-bridge does not read an invoice.
  # Defaults are the public grok-4.7 rates from docs.x.ai/developers/models:
  # short context (<200k prompt tokens) $2.00 / 1M input and $6.00 / 1M output,
  # long context $4.00 / $12.00. Cached input and extra reasoning charges are
  # not modeled. Edit these when you change cloud.model or when prices change.
  currency: USD
  cloud_input_per_million: 2.0
  cloud_output_per_million: 6.0
  local_input_per_million: 0.0
  local_output_per_million: 0.0
  long_context_prompt_tokens: 200000
  long_context_input_per_million: 4.0
  long_context_output_per_million: 12.0

server:
  host: 127.0.0.1
  port: 8088
  # If set, clients must send Authorization: Bearer <api_key>.
  api_key: ""
"""


@dataclass(frozen=True)
class LocalConfig:
    base_url: str
    model: str
    api_key: str
    timeout_seconds: float


@dataclass(frozen=True)
class CloudConfig:
    base_url: str
    model: str
    api_key_env: str
    timeout_seconds: float


@dataclass(frozen=True)
class RampRule:
    enabled: bool
    weight: float
    soft_limit: float
    hard_limit: float


@dataclass(frozen=True)
class KeywordRule:
    enabled: bool
    weight: float
    saturate: int
    patterns: tuple[str, ...]


@dataclass(frozen=True)
class WeightRule:
    enabled: bool
    weight: float


@dataclass(frozen=True)
class HintRule:
    enabled: bool
    local: tuple[str, ...]
    cloud: tuple[str, ...]


@dataclass(frozen=True)
class RoutingConfig:
    cloud_threshold: float
    token_length: RampRule
    keywords: KeywordRule
    attachments: WeightRule
    conversation_depth: RampRule
    explicit_hints: HintRule


@dataclass(frozen=True)
class ClassifierConfig:
    enabled: bool
    mode: str
    weight: float
    timeout_seconds: float


@dataclass(frozen=True)
class PrivacyConfig:
    enabled: bool
    patterns: tuple[CompiledPattern, ...]


@dataclass(frozen=True)
class LoggingConfig:
    enabled: bool
    format: str
    path: Path


@dataclass(frozen=True)
class PricingConfig:
    currency: str
    cloud_input_per_million: float
    cloud_output_per_million: float
    local_input_per_million: float
    local_output_per_million: float
    long_context_prompt_tokens: int
    long_context_input_per_million: float
    long_context_output_per_million: float


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int
    api_key: str


@dataclass(frozen=True)
class AppConfig:
    local: LocalConfig
    cloud: CloudConfig
    routing: RoutingConfig
    classifier: ClassifierConfig
    privacy: PrivacyConfig
    logging: LoggingConfig
    pricing: PricingConfig
    server: ServerConfig
    path: Path | None
    exists: bool


def config_path(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get(CONFIG_ENV)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".config" / "grok-bridge" / "config.yaml"


def default_log_path(fmt: str) -> Path:
    name = "usage.jsonl" if fmt == "jsonl" else "usage.sqlite"
    return Path.home() / ".local" / "share" / "grok-bridge" / name


def deep_merge(base: dict, override: dict) -> dict:
    """Merge mappings. Lists and scalars in override replace the base."""
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _bool(value: object, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{path} must be true or false")
    return value


def _str(value: object, path: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{path} must be a string")
    if not allow_empty and not value.strip():
        raise ConfigError(f"{path} must not be empty")
    return value


def _number(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path} must be a number")
    return float(value)


def _int(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path} must be an integer")
    return value


def _string_list(value: object, path: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ConfigError(f"{path} must be a list of strings")
    items: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(f"{path}[{index}] must be a non-empty string")
        items.append(item)
    return tuple(items)


def _ramp(data: dict, path: str) -> RampRule:
    soft = _number(data["soft_limit"], f"{path}.soft_limit")
    hard = _number(data["hard_limit"], f"{path}.hard_limit")
    if soft < 0:
        raise ConfigError(f"{path}.soft_limit must be >= 0")
    if hard <= soft:
        raise ConfigError(f"{path}.hard_limit must be greater than soft_limit")
    return RampRule(
        enabled=_bool(data["enabled"], f"{path}.enabled"),
        weight=_weight(data["weight"], f"{path}.weight"),
        soft_limit=soft,
        hard_limit=hard,
    )


def _weight(value: object, path: str) -> float:
    weight = _number(value, path)
    if weight < 0:
        raise ConfigError(f"{path} must be >= 0")
    return weight


def _section(data: dict, key: str) -> dict:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"{key} must be a mapping")
    return value


def config_from_dict(data: dict, *, path: Path | None = None, exists: bool = False) -> AppConfig:
    if not isinstance(data, dict):
        raise ConfigError("config must be a mapping")
    merged = deep_merge(_defaults(), data)
    local = _section(merged, "local")
    cloud = _section(merged, "cloud")
    routing = _section(merged, "routing")
    rules = _section(routing, "rules")
    classifier = _section(merged, "classifier")
    privacy = _section(merged, "privacy")
    logging_cfg = _section(merged, "logging")
    pricing = _section(merged, "pricing")
    server = _section(merged, "server")

    threshold = _number(routing["cloud_threshold"], "routing.cloud_threshold")
    if not 0 <= threshold <= 1:
        raise ConfigError("routing.cloud_threshold must be between 0 and 1")

    keywords = _section(rules, "keywords")
    saturate = _int(keywords["saturate"], "routing.rules.keywords.saturate")
    if saturate < 1:
        raise ConfigError("routing.rules.keywords.saturate must be >= 1")

    mode = _str(classifier["mode"], "classifier.mode").lower()
    if mode not in {"blend", "replace"}:
        raise ConfigError("classifier.mode must be 'blend' or 'replace'")
    classifier_timeout = _number(classifier["timeout_seconds"], "classifier.timeout_seconds")
    if classifier_timeout <= 0:
        raise ConfigError("classifier.timeout_seconds must be > 0")

    log_format = _str(logging_cfg["format"], "logging.format").lower()
    if log_format not in {"sqlite", "jsonl"}:
        raise ConfigError("logging.format must be 'sqlite' or 'jsonl'")
    raw_log_path = _str(logging_cfg["path"], "logging.path", allow_empty=True).strip()
    if raw_log_path:
        log_path = Path(raw_log_path).expanduser()
    else:
        log_path = default_log_path(log_format)

    local_timeout = _number(local["timeout_seconds"], "local.timeout_seconds")
    cloud_timeout = _number(cloud["timeout_seconds"], "cloud.timeout_seconds")
    if local_timeout <= 0 or cloud_timeout <= 0:
        raise ConfigError("timeout_seconds must be > 0")

    port = _int(server["port"], "server.port")
    if not 1 <= port <= 65535:
        raise ConfigError("server.port must be between 1 and 65535")

    long_tokens = _int(pricing["long_context_prompt_tokens"], "pricing.long_context_prompt_tokens")
    if long_tokens < 0:
        raise ConfigError("pricing.long_context_prompt_tokens must be >= 0")
    for key in (
        "cloud_input_per_million",
        "cloud_output_per_million",
        "local_input_per_million",
        "local_output_per_million",
        "long_context_input_per_million",
        "long_context_output_per_million",
    ):
        price = _number(pricing[key], f"pricing.{key}")
        if price < 0:
            raise ConfigError(f"pricing.{key} must be >= 0")
        pricing[key] = price

    pattern_items = privacy.get("patterns", [])
    if not isinstance(pattern_items, list):
        raise ConfigError("privacy.patterns must be a list")

    hints = _section(rules, "explicit_hints")
    return AppConfig(
        local=LocalConfig(
            base_url=_str(local["base_url"], "local.base_url").rstrip("/"),
            model=_str(local["model"], "local.model").strip(),
            api_key=_str(local["api_key"], "local.api_key", allow_empty=True),
            timeout_seconds=local_timeout,
        ),
        cloud=CloudConfig(
            base_url=_str(cloud["base_url"], "cloud.base_url").rstrip("/"),
            model=_str(cloud["model"], "cloud.model").strip(),
            api_key_env=_str(cloud["api_key_env"], "cloud.api_key_env").strip(),
            timeout_seconds=cloud_timeout,
        ),
        routing=RoutingConfig(
            cloud_threshold=threshold,
            token_length=_ramp(_section(rules, "token_length"), "routing.rules.token_length"),
            keywords=KeywordRule(
                enabled=_bool(keywords["enabled"], "routing.rules.keywords.enabled"),
                weight=_weight(keywords["weight"], "routing.rules.keywords.weight"),
                saturate=saturate,
                patterns=_string_list(keywords["patterns"], "routing.rules.keywords.patterns"),
            ),
            attachments=WeightRule(
                enabled=_bool(
                    rules["attachments"]["enabled"],
                    "routing.rules.attachments.enabled",
                ),
                weight=_weight(rules["attachments"]["weight"], "routing.rules.attachments.weight"),
            ),
            conversation_depth=_ramp(
                _section(rules, "conversation_depth"),
                "routing.rules.conversation_depth",
            ),
            explicit_hints=HintRule(
                enabled=_bool(hints["enabled"], "routing.rules.explicit_hints.enabled"),
                local=_string_list(hints["local"], "routing.rules.explicit_hints.local"),
                cloud=_string_list(hints["cloud"], "routing.rules.explicit_hints.cloud"),
            ),
        ),
        classifier=ClassifierConfig(
            enabled=_bool(classifier["enabled"], "classifier.enabled"),
            mode=mode,
            weight=_weight(classifier["weight"], "classifier.weight"),
            timeout_seconds=classifier_timeout,
        ),
        privacy=PrivacyConfig(
            enabled=_bool(privacy["enabled"], "privacy.enabled"),
            patterns=compile_patterns(pattern_items),
        ),
        logging=LoggingConfig(
            enabled=_bool(logging_cfg["enabled"], "logging.enabled"),
            format=log_format,
            path=log_path,
        ),
        pricing=PricingConfig(
            currency=_str(pricing["currency"], "pricing.currency").strip(),
            cloud_input_per_million=pricing["cloud_input_per_million"],
            cloud_output_per_million=pricing["cloud_output_per_million"],
            local_input_per_million=pricing["local_input_per_million"],
            local_output_per_million=pricing["local_output_per_million"],
            long_context_prompt_tokens=long_tokens,
            long_context_input_per_million=pricing["long_context_input_per_million"],
            long_context_output_per_million=pricing["long_context_output_per_million"],
        ),
        server=ServerConfig(
            host=_str(server["host"], "server.host").strip(),
            port=port,
            api_key=_str(server["api_key"], "server.api_key", allow_empty=True),
        ),
        path=path,
        exists=exists,
    )


def load_config(explicit: str | None = None) -> AppConfig:
    path = config_path(explicit)
    if not path.exists():
        return config_from_dict({}, path=path, exists=False)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"could not read {path}: {exc}") from exc
    try:
        loaded = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse {path}: {exc}") from exc
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return config_from_dict(loaded, path=path, exists=True)


def write_default_config(explicit: str | None = None, *, force: bool = False) -> Path:
    path = config_path(explicit)
    if path.exists() and not force:
        raise ConfigError(f"{path} already exists (pass --force to replace it)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE, encoding="utf-8")
    return path
