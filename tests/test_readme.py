"""The quickstart has to describe the program that actually ships."""

from __future__ import annotations

import re
from pathlib import Path

from grok_bridge.config import config_from_dict
from grok_bridge.router import decide
from grok_bridge.stats import DISCLAIMER

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")

EASY = "say hi in five words"
HARD = (
    "Review this architecture, debug the race, and reason about a "
    "thread-safe LRU cache. Prove the complexity."
)


def test_quickstart_prompts_route_as_written():
    config = config_from_dict({})
    easy = decide([{"role": "user", "content": EASY}], config)
    hard = decide([{"role": "user", "content": HARD}], config)
    assert easy.backend == "local"
    assert hard.backend == "cloud"
    assert easy.route_banner() in README
    assert hard.route_banner() in README
    assert f'grok-bridge route "{EASY}"' in README
    assert HARD in README
    assert EASY in README


def test_quickstart_commands_exist():
    commands = set(re.findall(r"(?:^|`)grok-bridge ([a-z]+)", README, re.MULTILINE))
    assert commands <= {"init", "route", "ask", "serve", "stats", "doctor"}
    for snippet in (
        "pip install .",
        "pipx install .",
        "grok-bridge init",
        "grok-bridge ask",
        "grok-bridge serve",
        "grok-bridge stats",
        "grok-bridge doctor",
        "http://127.0.0.1:8088/v1",
        "x-grok-bridge-route",
    ):
        assert snippet in README
    assert "```mermaid" in README
    assert "flowchart TD" in README


def test_readme_matches_defaults_and_roadmap():
    config = config_from_dict({})
    assert config.cloud.model in README
    assert config.local.base_url in README
    assert config.cloud.base_url in README
    assert "XAI_API_KEY" in README
    assert "$2.00" in README or "$2" in README
    assert "$6.00" in README or "$6" in README
    assert DISCLAIMER in README
    lowered = README.lower()
    assert "mcp" in lowered
    assert "home assistant" in lowered
    assert "learned router" in lowered
    assert "mit" in lowered
    assert "Tiago Da Silva" in README
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Tiago Da Silva" in license_text
