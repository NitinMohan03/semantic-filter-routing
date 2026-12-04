"""Two-threshold router (proposal 4.1).

    score >= hi          -> accept as match       (no strong-LLM call)
    score <= lo          -> reject as non-match   (no strong-LLM call)
    lo < score < hi      -> ask the strong LLM, use its answer

lo = -inf / hi = +inf disable auto-reject / auto-accept. lo must be < hi.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Thresholds:
    lo: float
    hi: float

    def __post_init__(self):
        if not self.lo < self.hi:
            raise ValueError(f"need lo < hi, got lo={self.lo}, hi={self.hi}")

    @classmethod
    def oracle_all(cls) -> "Thresholds":
        return cls(-np.inf, np.inf)

    @classmethod
    def cheap_only(cls, cut: float = 0.5) -> "Thresholds":
        """Accept s >= cut, reject s < cut; never call the oracle."""
        return cls(float(np.nextafter(cut, -np.inf)), cut)


@dataclass
class Routed:
    pred: np.ndarray      # bool, final answer per record
    to_oracle: np.ndarray  # bool, which records were sent to the strong LLM

    @property
    def oracle_frac(self) -> float:
        return float(self.to_oracle.mean()) if len(self.to_oracle) else 0.0

    @property
    def n_oracle(self) -> int:
        return int(self.to_oracle.sum())


def route(scores: np.ndarray, oracle: np.ndarray, th: Thresholds) -> Routed:
    s = np.asarray(scores, dtype=float)
    o = np.asarray(oracle, dtype=bool)
    accept = s >= th.hi
    reject = s <= th.lo
    middle = ~(accept | reject)
    pred = accept | (middle & o)
    return Routed(pred=pred, to_oracle=middle)
