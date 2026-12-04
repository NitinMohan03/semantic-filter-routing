"""Cost and latency ledger.

Records one row per model call with a `purpose` tag so the report can split
total cost into: calibration labels, threshold-selection labels, cheap-model
scoring, and routed strong-LLM calls in the final run (proposal section 4.6).
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PURPOSES = {"pilot", "score", "oracle_collect", "calibration_label", "threshold_label", "routed", "probe"}


@dataclass(frozen=True)
class Pricing:
    """USD per 1M tokens. `per_call` covers APIs billed per request."""

    input_per_m: float = 0.0
    output_per_m: float = 0.0
    per_call: float = 0.0

    def cost(self, input_tokens: int = 0, output_tokens: int = 0) -> float:
        return (
            input_tokens * self.input_per_m / 1e6
            + output_tokens * self.output_per_m / 1e6
            + self.per_call
        )


class Ledger:
    def __init__(self, path: str | Path, pricing: dict[str, Pricing] | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.pricing = pricing or {}
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS calls (
                   ts REAL NOT NULL,
                   run_id TEXT,
                   model TEXT NOT NULL,
                   purpose TEXT NOT NULL,
                   query_id TEXT,
                   record_id TEXT,
                   input_tokens INTEGER,
                   output_tokens INTEGER,
                   cost_usd REAL NOT NULL,
                   latency_s REAL,
                   cache_hit INTEGER NOT NULL
               )"""
        )
        self._conn.commit()

    def log(
        self,
        model: str,
        purpose: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_s: float | None = None,
        cache_hit: bool = False,
        query_id: str | None = None,
        record_id: str | None = None,
        run_id: str | None = None,
    ) -> float:
        """Log one call and return its cost. Cache hits cost $0 in real spend."""
        if purpose not in PURPOSES:
            raise ValueError(f"unknown purpose {purpose!r}; expected one of {sorted(PURPOSES)}")
        price = self.pricing.get(model, Pricing())
        cost = 0.0 if cache_hit else price.cost(input_tokens, output_tokens)
        with self._lock:
            self._conn.execute(
                "INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    time.time(), run_id, model, purpose, query_id, record_id,
                    input_tokens, output_tokens, cost, latency_s, int(cache_hit),
                ),
            )
            self._conn.commit()
        return cost

    def frame(self) -> pd.DataFrame:
        with self._lock:
            return pd.read_sql_query("SELECT * FROM calls", self._conn)

    def summary(self) -> pd.DataFrame:
        """Spend and call counts per (model, purpose)."""
        df = self.frame()
        if df.empty:
            return df
        return (
            df.groupby(["model", "purpose"])
            .agg(
                calls=("model", "size"),
                cache_hits=("cache_hit", "sum"),
                cost_usd=("cost_usd", "sum"),
                latency_s=("latency_s", "sum"),
            )
            .reset_index()
        )

    def total(self) -> float:
        with self._lock:
            return self._conn.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM calls").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
