"""Usage log. SQLite by default, JSONL if configured.

Rows store routing metadata, token counts, and cost estimates. They do not
store the prompt or the answer.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from grok_bridge.config import AppConfig

_LOCK = threading.Lock()

_COLUMNS = (
    "created_at",
    "source",
    "backend",
    "intended_backend",
    "fallback",
    "fallback_reason",
    "score",
    "threshold",
    "reason",
    "privacy_forced",
    "privacy_patterns",
    "model",
    "prompt_tokens",
    "completion_tokens",
    "tokens_source",
    "latency_ms",
    "status",
    "error",
    "estimated_cost_usd",
    "estimated_saved_usd",
)


@dataclass
class UsageRecord:
    created_at: str
    source: str
    backend: str
    intended_backend: str
    fallback: bool
    fallback_reason: str
    score: float
    threshold: float
    reason: str
    privacy_forced: bool
    privacy_patterns: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    tokens_source: str
    latency_ms: int
    status: str
    error: str
    estimated_cost_usd: float
    estimated_saved_usd: float


def append(config: AppConfig, record: UsageRecord) -> None:
    if not config.logging.enabled:
        return
    path = config.logging.path
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        if config.logging.format == "jsonl":
            _append_jsonl(path, record)
        else:
            _append_sqlite(path, record)


def read_all(config: AppConfig) -> list[UsageRecord]:
    path = config.logging.path
    if not path.exists():
        return []
    with _LOCK:
        if config.logging.format == "jsonl" or path.suffix == ".jsonl":
            return _read_jsonl(path)
        return _read_sqlite(path)


def _append_sqlite(path: Path, record: UsageRecord) -> None:
    connection = sqlite3.connect(path, timeout=5)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                backend TEXT NOT NULL,
                intended_backend TEXT NOT NULL,
                fallback INTEGER NOT NULL,
                fallback_reason TEXT NOT NULL,
                score REAL NOT NULL,
                threshold REAL NOT NULL,
                reason TEXT NOT NULL,
                privacy_forced INTEGER NOT NULL,
                privacy_patterns TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                tokens_source TEXT NOT NULL,
                latency_ms INTEGER NOT NULL,
                status TEXT NOT NULL,
                error TEXT NOT NULL,
                estimated_cost_usd REAL NOT NULL,
                estimated_saved_usd REAL NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_created ON requests(created_at)"
        )
        placeholders = ", ".join("?" for _ in _COLUMNS)
        columns = ", ".join(_COLUMNS)
        values = _row(record)
        connection.execute(
            f"INSERT INTO requests ({columns}) VALUES ({placeholders})",
            values,
        )
        connection.commit()
    finally:
        connection.close()


def _read_sqlite(path: Path) -> list[UsageRecord]:
    connection = sqlite3.connect(path, timeout=5)
    connection.row_factory = sqlite3.Row
    try:
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='requests'"
        ).fetchone()
        if tables is None:
            return []
        rows = connection.execute(
            f"SELECT {', '.join(_COLUMNS)} FROM requests ORDER BY id"
        ).fetchall()
    finally:
        connection.close()
    return [_from_mapping(row) for row in rows]


def _append_jsonl(path: Path, record: UsageRecord) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record), ensure_ascii=True) + "\n")


def _read_jsonl(path: Path) -> list[UsageRecord]:
    records: list[UsageRecord] = []
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            records.append(_from_mapping(payload))
    return records


def _row(record: UsageRecord) -> tuple:
    data = asdict(record)
    return tuple(
        int(data[column]) if isinstance(data[column], bool) else data[column] for column in _COLUMNS
    )


def _from_mapping(row: sqlite3.Row | dict) -> UsageRecord:
    def value(name: str) -> object:
        return row[name]

    return UsageRecord(
        created_at=str(value("created_at")),
        source=str(value("source")),
        backend=str(value("backend")),
        intended_backend=str(value("intended_backend")),
        fallback=bool(value("fallback")),
        fallback_reason=str(value("fallback_reason") or ""),
        score=float(value("score") or 0),
        threshold=float(value("threshold") or 0),
        reason=str(value("reason") or ""),
        privacy_forced=bool(value("privacy_forced")),
        privacy_patterns=str(value("privacy_patterns") or ""),
        model=str(value("model") or ""),
        prompt_tokens=int(value("prompt_tokens") or 0),
        completion_tokens=int(value("completion_tokens") or 0),
        tokens_source=str(value("tokens_source") or "estimated"),
        latency_ms=int(value("latency_ms") or 0),
        status=str(value("status") or "error"),
        error=str(value("error") or ""),
        estimated_cost_usd=float(value("estimated_cost_usd") or 0),
        estimated_saved_usd=float(value("estimated_saved_usd") or 0),
    )
