"""Shared fixtures.

Backend tests pass ``httpx.MockTransport`` or ``FakeBackend``. Nothing here
should call a live model server.
"""

from __future__ import annotations

import pytest

from grok_bridge.config import config_from_dict, deep_merge


@pytest.fixture
def home(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("GROK_BRIDGE_CONFIG", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    return tmp_path


def make_config(tmp_path, extra: dict | None = None):
    data: dict = {"logging": {"path": str(tmp_path / "usage.sqlite")}}
    if extra:
        data = deep_merge(data, extra)
    return config_from_dict(data)
