"""Strong-LLM ("oracle") interface.

Providers:
  `local`     open-weight model via HF transformers (semroute/oracle/local.py); $0, the default
              for real runs (free Kaggle/Colab GPU, see docs/free_compute.md)
  `anthropic` Claude via the Messages API (semroute/oracle/anthropic.py); paid (D-18)
  `mock`      returns the human label, for tests and dry runs
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from semroute.config import MockOracleCfg
from semroute.data.types import Query, Record


@dataclass
class OracleResult:
    record_id: str
    answer: bool          # False when the oracle gave no answer (see `refused`)
    cached: bool
    latency_s: float | None
    refused: bool = False  # declined, truncated or unparseable: no real answer
    detail: dict = field(default_factory=dict, repr=False)


class StrongLLM(ABC):
    model_id: str

    @abstractmethod
    def judge_records(self, query: Query, records: list[Record]) -> list[OracleResult]: ...


class MockOracle(StrongLLM):
    """Returns the human label, flipped with probability `flip` (deterministic per record).

    `flip=0` makes the oracle agree with ground truth exactly, which isolates the
    routing logic in tests. A small `flip` mimics a strong but imperfect LLM.
    """

    def __init__(self, cfg: MockOracleCfg | None = None):
        self.cfg = cfg or MockOracleCfg()
        self.model_id = f"mock(flip={self.cfg.flip})"

    def _flipped(self, query_id: str, record_id: str) -> bool:
        if self.cfg.flip <= 0:
            return False
        h = hashlib.sha256(f"oracle:{self.cfg.seed}:{query_id}:{record_id}".encode()).digest()
        return np.random.default_rng(int.from_bytes(h[:8], "little")).random() < self.cfg.flip

    def judge_records(self, query, records):
        out = []
        for r in records:
            if r.label is None:
                raise ValueError("MockOracle needs labelled records")
            ans = bool(r.label) ^ self._flipped(query.id, r.id)
            out.append(OracleResult(r.id, ans, cached=False, latency_s=0.0))
        return out


def make_oracle(cfg, cache=None, ledger=None) -> StrongLLM:
    if cfg.strong_provider == "mock":
        return MockOracle(cfg.mock_oracle)
    if cfg.strong_provider == "local":
        from semroute.oracle.local import LocalLLMOracle

        return LocalLLMOracle(cfg.strong_local, cache=cache, ledger=ledger)
    if cfg.strong_provider == "anthropic":
        from semroute.oracle.anthropic import AnthropicOracle

        return AnthropicOracle(cfg.anthropic, cache=cache, ledger=ledger)
    raise NotImplementedError(f"strong_provider={cfg.strong_provider!r} is not implemented")
