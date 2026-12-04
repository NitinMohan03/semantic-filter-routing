"""SQLite-backed cache for model responses.

Every model call (Jev, local LLM, strong LLM) goes through this cache so that
experiments can be rerun without paying for the same call twice. The key is a
sha256 over a canonical JSON encoding of (model, prompt, params), so any change
to the prompt template or decoding params produces a new entry.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


OFFLINE_ENV = "SEMROUTE_OFFLINE"


class CacheMiss(RuntimeError):
    """A model call was needed while offline mode was on."""


def offline_mode() -> bool:
    """True when SEMROUTE_OFFLINE is set to anything but '' or '0' (`--offline` sets it)."""
    import os

    return os.environ.get(OFFLINE_ENV, "") not in ("", "0")


def check_offline(model_id: str, n_missing: int) -> None:
    """Raise CacheMiss instead of calling a model when offline mode is on."""
    if n_missing and offline_mode():
        raise CacheMiss(f"{n_missing} uncached prompts for {model_id} in offline mode "
                        f"({OFFLINE_ENV}=1); the cache is incomplete for this config")


def make_key(model: str, prompt: str, params: dict[str, Any] | None = None) -> str:
    payload = json.dumps(
        {"model": model, "prompt": prompt, "params": params or {}},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """Persistent key -> JSON response store. Safe to share across threads."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS responses (
                   key TEXT PRIMARY KEY,
                   model TEXT NOT NULL,
                   response TEXT NOT NULL,
                   latency_s REAL,
                   created REAL NOT NULL
               )"""
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT response, latency_s FROM responses WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return {"response": json.loads(row[0]), "latency_s": row[1]}

    def put(self, key: str, model: str, response: Any, latency_s: float | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses (key, model, response, latency_s, created) "
                "VALUES (?, ?, ?, ?, ?)",
                (key, model, json.dumps(response, ensure_ascii=False), latency_s, time.time()),
            )
            self._conn.commit()

    def __contains__(self, key: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM responses WHERE key = ?", (key,)
            ).fetchone()
        return row is not None

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
