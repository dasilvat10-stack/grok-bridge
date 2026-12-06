"""Aggregate the usage log into a short report.

Every cost figure is an estimate from the config price table. This module
never claims to have seen an invoice.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from grok_bridge.config import AppConfig
from grok_bridge.logstore import UsageRecord, read_all

DISCLAIMER = (
    "Estimates only. Figures use the price table in your config "
    "(defaults are the published grok-4.7 rates) and do not come from an invoice."
)

_SINCE = re.compile(r"^(\d+)([hd])$")


@dataclass(frozen=True)
class BackendStats:
    requests: int
    latency_avg_ms: float | None
    latency_max_ms: int | None


@dataclass(frozen=True)
class Summary:
    currency: str
    path: str
    since_label: str | None
    local: BackendStats
    cloud: BackendStats
    errors: int
    prompt_tokens: int
    completion_tokens: int
    reported_rows: int
    estimated_rows: int
    cloud_spend: float
    saved_by_local: float
    disclaimer: str = DISCLAIMER


def parse_since(text: str, *, now: datetime | None = None) -> datetime:
    """Accept ``24h``, ``7d``, ``YYYY-MM-DD``, or an ISO timestamp."""
    raw = text.strip()
    if not raw:
        raise ValueError("since must not be empty")
    match = _SINCE.fullmatch(raw.lower())
    moment = now or datetime.now(timezone.utc)
    if match:
        count = int(match.group(1))
        unit = match.group(2)
        delta = timedelta(hours=count) if unit == "h" else timedelta(days=count)
        return moment - delta
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        parsed = datetime.fromisoformat(raw).replace(tzinfo=timezone.utc)
        return parsed
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("since must look like 24h, 7d, or YYYY-MM-DD") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_stamp(value: str) -> datetime:
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def collect(
    config: AppConfig, *, since: datetime | None = None, since_label: str | None = None
) -> Summary:
    records = read_all(config)
    if since is not None:
        records = [record for record in records if _parse_stamp(record.created_at) >= since]
    return _summarize(
        records,
        currency=config.pricing.currency,
        path=str(config.logging.path),
        since_label=since_label,
    )


def _backend(records: list[UsageRecord], name: str) -> BackendStats:
    rows = [record for record in records if record.status == "ok" and record.backend == name]
    if not rows:
        return BackendStats(requests=0, latency_avg_ms=None, latency_max_ms=None)
    latencies = [record.latency_ms for record in rows]
    return BackendStats(
        requests=len(rows),
        latency_avg_ms=sum(latencies) / len(latencies),
        latency_max_ms=max(latencies),
    )


def _summarize(
    records: list[UsageRecord],
    *,
    currency: str,
    path: str,
    since_label: str | None,
) -> Summary:
    ok = [record for record in records if record.status == "ok"]
    return Summary(
        currency=currency,
        path=path,
        since_label=since_label,
        local=_backend(records, "local"),
        cloud=_backend(records, "cloud"),
        errors=sum(1 for record in records if record.status != "ok"),
        prompt_tokens=sum(record.prompt_tokens for record in records),
        completion_tokens=sum(record.completion_tokens for record in records),
        reported_rows=sum(1 for record in ok if record.tokens_source == "reported"),
        estimated_rows=sum(1 for record in ok if record.tokens_source != "reported"),
        cloud_spend=sum(
            record.estimated_cost_usd for record in records if record.backend == "cloud"
        ),
        saved_by_local=sum(
            record.estimated_saved_usd for record in records if record.backend == "local"
        ),
    )


def _latency(stats: BackendStats) -> str:
    if stats.latency_avg_ms is None or stats.latency_max_ms is None:
        return "n/a"
    return f"avg {stats.latency_avg_ms:.0f} ms, max {stats.latency_max_ms} ms"


def render(summary: Summary) -> str:
    window = f"since {summary.since_label}" if summary.since_label else "all time"
    lines = [
        "grok-bridge stats",
        DISCLAIMER,
        f"log: {summary.path}",
        f"window: {window}",
        "",
        "requests",
        f"  local    {summary.local.requests}",
        f"  cloud    {summary.cloud.requests}",
        f"  errors   {summary.errors}",
        "",
        "latency",
        f"  local    {_latency(summary.local)}",
        f"  cloud    {_latency(summary.cloud)}",
        "",
        "tokens",
        f"  prompt        {summary.prompt_tokens}",
        f"  completion    {summary.completion_tokens}",
        f"  reported rows {summary.reported_rows}",
        f"  estimated rows {summary.estimated_rows}",
        "",
        f"cost ({summary.currency}, estimates)",
        f"  cloud spend      {summary.cloud_spend:.6f}",
        f"  saved by local   {summary.saved_by_local:.6f}",
    ]
    return "\n".join(lines)


def to_json(summary: Summary) -> dict:
    def backend(stats: BackendStats) -> dict:
        return {
            "requests": stats.requests,
            "latency_avg_ms": stats.latency_avg_ms,
            "latency_max_ms": stats.latency_max_ms,
        }

    return {
        "estimates": True,
        "disclaimer": summary.disclaimer,
        "currency": summary.currency,
        "log": summary.path,
        "since": summary.since_label,
        "requests": {
            "local": summary.local.requests,
            "cloud": summary.cloud.requests,
            "errors": summary.errors,
        },
        "latency_ms": {
            "local": backend(summary.local),
            "cloud": backend(summary.cloud),
        },
        "tokens": {
            "prompt": summary.prompt_tokens,
            "completion": summary.completion_tokens,
            "reported_rows": summary.reported_rows,
            "estimated_rows": summary.estimated_rows,
        },
        "cost": {
            "cloud_spend": summary.cloud_spend,
            "saved_by_local": summary.saved_by_local,
        },
    }
