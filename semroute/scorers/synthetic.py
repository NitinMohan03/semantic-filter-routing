"""Synthetic scorer with *known* calibration, for tests and pipeline dry runs.

Model: latent z ~ N(+mu, 1) for matches and N(-mu, 1) for non-matches. With
match prior pi, the Bayes-optimal (perfectly calibrated) log-odds is
    L = 2*mu*z + log(pi / (1 - pi)).
The scorer reports sigmoid(k * L):
    k = 1  -> calibrated,   k > 1 -> overconfident,   k < 1 -> underconfident.
Temperature scaling should therefore recover T ~= k.

Draws are seeded from (seed, query id, record id), so results are deterministic
and independent of record order. Requires labelled records.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from semroute.data.types import Query, Record
from semroute.scorers.base import Scorer, ScoreResult, Usage, sigmoid


class SyntheticScorer(Scorer):
    def __init__(self, name: str, mu: float = 1.0, k: float = 1.0, seed: int = 0, **kw):
        super().__init__(model_id=f"synthetic:{name}", **kw)
        self.name = name
        self.mu, self.k, self.seed = mu, k, seed

    def _z(self, query_id: str, record: Record) -> float:
        h = hashlib.sha256(f"{self.seed}:{query_id}:{record.id}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
        mean = self.mu if record.label else -self.mu
        return float(rng.normal(mean, 1.0))

    def score_records(self, query: Query, records: list[Record], run_id=None) -> list[ScoreResult]:
        if any(r.label is None for r in records):
            raise ValueError("SyntheticScorer needs labelled records")
        pi = np.clip(np.mean([bool(r.label) for r in records]), 1e-3, 1 - 1e-3)
        prior = float(np.log(pi / (1 - pi)))
        out = []
        for r in records:
            logit = self.k * (2 * self.mu * self._z(query.id, r) + prior)
            s = float(sigmoid(logit))
            out.append(ScoreResult(r.id, s, logit, s >= 0.5, cached=False, latency_s=0.0))
        return out

    # Not used: score_records is overridden. Defined to satisfy the ABC.
    def _call(self, prompt: str) -> tuple[dict[str, Any], Usage]:  # pragma: no cover
        raise NotImplementedError

    def _extract(self, raw):  # pragma: no cover
        raise NotImplementedError
