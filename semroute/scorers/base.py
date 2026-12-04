"""Cheap-model scorer interface.

A scorer maps (query, record) -> score in [0, 1] = the model's P(record matches).
The base class owns caching and cost logging so every concrete scorer behaves
the same way:

* the *raw* model response is cached (key = model id + prompt + call params),
  and the score is extracted from it on every read. Changing how a score is
  extracted (e.g. Jev confidence semantics) never needs a new API call, and two
  scorers that read different fields of the same response (Jev probability vs.
  Jev confidence) share one cached call.
* every call, hit or miss, is written to the ledger with purpose "score".
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from semroute.cache import ResponseCache, check_offline, make_key
from semroute.data.types import Query, Record, render_prompt
from semroute.ledger import Ledger

EPS = 1e-6


def to_logit(p: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(z: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ScoreResult:
    record_id: str
    score: float          # P(match) in [0, 1]
    logit: float          # log-odds of score (what temperature scaling acts on)
    answer: bool | None   # model's discrete yes/no, if it gave one
    cached: bool
    latency_s: float | None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


class Scorer(ABC):
    """Subclasses implement `_call` (one model request) and `_extract`."""

    name: str = "scorer"
    purpose: str = "score"  # ledger purpose tag; an oracle built on a scorer uses "oracle_collect"

    def __init__(self, model_id: str, cache: ResponseCache | None = None,
                 ledger: Ledger | None = None, params: dict[str, Any] | None = None):
        self.model_id = model_id
        self.cache = cache
        self.ledger = ledger
        self.params = params or {}

    # ---- to implement ----
    @abstractmethod
    def _call(self, prompt: str) -> tuple[dict[str, Any], Usage]:
        """Make one uncached model request. Return (raw JSON-able response, usage)."""

    @abstractmethod
    def _extract(self, raw: dict[str, Any]) -> tuple[float, float | None, bool | None]:
        """raw response -> (score in [0,1], logit or None, answer or None)."""

    # ---- optional batching hook (local models override for speed) ----
    def _call_many(self, prompts: list[str]) -> list[tuple[dict[str, Any], Usage, float]]:
        out = []
        for p in prompts:
            t0 = time.perf_counter()
            raw, usage = self._call(p)
            out.append((raw, usage, time.perf_counter() - t0))
        return out

    # ---- public API ----
    def key(self, prompt: str) -> str:
        return make_key(self.model_id, prompt, self.params)

    def score_records(self, query: Query, records: list[Record],
                      run_id: str | None = None) -> list[ScoreResult]:
        prompts = [render_prompt(query, r) for r in records]
        keys = [self.key(p) for p in prompts]
        raws: list[tuple[dict, float | None, bool]] = [None] * len(records)  # type: ignore[list-item]

        missing = []
        for i, k in enumerate(keys):
            hit = self.cache.get(k) if self.cache is not None else None
            if hit is not None:
                raws[i] = (hit["response"], hit["latency_s"], True)
                self._log(query, records[i], Usage(), hit["latency_s"], True, run_id)
            else:
                missing.append(i)

        if missing:
            check_offline(self.model_id, len(missing))
            fresh = self._call_many([prompts[i] for i in missing])
            for i, (raw, usage, latency) in zip(missing, fresh):
                if self.cache is not None:
                    self.cache.put(keys[i], self.model_id, raw, latency)
                raws[i] = (raw, latency, False)
                self._log(query, records[i], usage, latency, False, run_id)

        results = []
        for rec, (raw, latency, cached) in zip(records, raws):
            score, logit, answer = self._extract(raw)
            score = float(np.clip(score, 0.0, 1.0))
            if logit is None or not math.isfinite(logit):
                logit = float(to_logit(score))
            results.append(ScoreResult(rec.id, score, float(logit), answer, cached, latency, raw))
        return results

    def score(self, query: Query, records: list[Record]) -> np.ndarray:
        return np.array([r.score for r in self.score_records(query, records)])

    def _log(self, query, record, usage: Usage, latency, cached: bool, run_id) -> None:
        if self.ledger is None:
            return
        self.ledger.log(self.model_id, self.purpose, input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens, latency_s=latency,
                        cache_hit=cached, query_id=query.id, record_id=record.id, run_id=run_id)
