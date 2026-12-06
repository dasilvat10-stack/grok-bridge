"""Cost estimates and the stats report."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from grok_bridge.config import config_from_dict
from grok_bridge.logstore import read_all
from grok_bridge.service import handle
from grok_bridge.stats import DISCLAIMER, collect, parse_since, render, to_json
from grok_bridge.tokens import estimate_spend
from tests.conftest import make_config
from tests.fakes import FakeBackend
from tests.test_router import EASY, user


def test_price_table_short_and_long_context():
    pricing = config_from_dict({}).pricing
    cost, saved = estimate_spend(pricing, "local", 20, 4)
    assert cost == 0
    assert saved == pytest.approx(20 / 1_000_000 * 2 + 4 / 1_000_000 * 6)
    cost, saved = estimate_spend(pricing, "cloud", 200_000, 1_000)
    assert saved == 0
    assert cost == pytest.approx(200_000 / 1_000_000 * 4 + 1_000 / 1_000_000 * 12)
    short, _saved = estimate_spend(pricing, "cloud", 199_999, 0)
    assert short == pytest.approx(199_999 / 1_000_000 * 2)


def test_parse_since_relative_and_absolute():
    now = datetime(2026, 12, 6, tzinfo=timezone.utc)
    assert parse_since("24h", now=now) == now - timedelta(hours=24)
    assert parse_since("7d", now=now) == now - timedelta(days=7)
    assert parse_since("2026-12-01") == datetime(2026, 12, 1, tzinfo=timezone.utc)
    with pytest.raises(ValueError):
        parse_since("later")


def test_jsonl_log_round_trip(tmp_path):
    path = tmp_path / "usage.jsonl"
    config = make_config(
        tmp_path,
        {"logging": {"format": "jsonl", "path": str(path)}},
    )
    handle(user(EASY), config, FakeBackend(), source="ask")
    text = path.read_text(encoding="utf-8")
    assert EASY not in text
    assert read_all(config)[0].backend == "local"
    assert collect(config).local.requests == 1


def test_report_sums_backends_and_labels_estimates(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    config = make_config(tmp_path)
    local = FakeBackend()
    handle(user(EASY), config, local, source="ask")
    cloud = FakeBackend()
    handle(user(EASY), config, cloud, source="ask", force="cloud")
    summary = collect(config)
    assert summary.local.requests == 1
    assert summary.cloud.requests == 1
    assert summary.errors == 0
    assert summary.prompt_tokens == 40
    assert summary.completion_tokens == 8
    assert summary.cloud_spend == pytest.approx(20 / 1_000_000 * 2 + 4 / 1_000_000 * 6)
    assert summary.saved_by_local == summary.cloud_spend
    text = render(summary)
    assert DISCLAIMER in text
    assert "do not come from an invoice" in text
    payload = to_json(summary)
    assert payload["estimates"] is True
    assert payload["requests"]["cloud"] == 1

    recent = collect(
        config, since=datetime.now(timezone.utc) - timedelta(hours=1), since_label="1h"
    )
    assert recent.local.requests == 1
    future = collect(
        config, since=datetime.now(timezone.utc) + timedelta(days=1), since_label="future"
    )
    assert future.local.requests == 0
    assert "n/a" in render(future)
