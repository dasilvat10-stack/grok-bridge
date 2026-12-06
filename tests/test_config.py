"""Config defaults, the init template, and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from grok_bridge.config import TEMPLATE, config_from_dict, load_config, write_default_config
from grok_bridge.errors import ConfigError


def _same(left, right, prefix: str = "") -> None:
    if hasattr(left, "__dataclass_fields__"):
        for name in left.__dataclass_fields__:
            if name in {"path", "exists"}:
                continue
            _same(getattr(left, name), getattr(right, name), f"{prefix}.{name}")
        return
    if isinstance(left, tuple) and left and hasattr(left[0], "regex"):
        assert len(left) == len(right)
        for index, (pattern, other) in enumerate(zip(left, right, strict=True)):
            assert pattern.name == other.name, prefix
            assert pattern.regex.pattern == other.regex.pattern, index
            assert pattern.luhn == other.luhn
        return
    assert left == right, prefix


def test_template_parses_to_the_defaults():
    loaded = yaml.safe_load(TEMPLATE)
    _same(config_from_dict({}), config_from_dict(loaded))


def test_defaults_point_at_ollama_and_grok():
    config = config_from_dict({})
    assert config.local.base_url == "http://localhost:11434/v1"
    assert config.local.model == "llama3.2"
    assert config.cloud.base_url == "https://api.x.ai/v1"
    assert config.cloud.model == "grok-4.7"
    assert config.cloud.api_key_env == "XAI_API_KEY"
    assert config.server.host == "127.0.0.1"
    assert config.server.port == 8088
    assert config.routing.cloud_threshold == 0.45
    assert config.pricing.cloud_input_per_million == 2.0
    assert config.pricing.cloud_output_per_million == 6.0
    assert config.pricing.long_context_input_per_million == 4.0
    assert config.pricing.long_context_output_per_million == 12.0
    assert config.pricing.long_context_prompt_tokens == 200_000


def test_partial_file_inherits_the_rest(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("local:\n  model: demo\n", encoding="utf-8")
    monkeypatch.setenv("GROK_BRIDGE_CONFIG", str(path))
    config = load_config()
    assert config.exists
    assert config.local.model == "demo"
    assert config.cloud.model == "grok-4.7"
    assert config.local.base_url == "http://localhost:11434/v1"


def test_missing_file_uses_defaults(home, monkeypatch):
    monkeypatch.delenv("GROK_BRIDGE_CONFIG", raising=False)
    config = load_config()
    assert config.exists is False
    assert config.path == Path(home) / ".config" / "grok-bridge" / "config.yaml"
    assert config.cloud.model == "grok-4.7"


def test_init_writes_and_refuses_to_clobber(home):
    path = write_default_config()
    assert path.exists()
    assert "grok-4.7" in path.read_text(encoding="utf-8")
    with pytest.raises(ConfigError, match="already exists"):
        write_default_config()
    write_default_config(force=True)
    loaded = load_config()
    assert loaded.exists
    assert loaded.cloud.model == "grok-4.7"


def test_bad_yaml_and_bad_threshold(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("[\n", encoding="utf-8")
    monkeypatch.setenv("GROK_BRIDGE_CONFIG", str(path))
    with pytest.raises(ConfigError, match="parse"):
        load_config()
    with pytest.raises(ConfigError, match="cloud_threshold"):
        config_from_dict({"routing": {"cloud_threshold": 1.5}})
