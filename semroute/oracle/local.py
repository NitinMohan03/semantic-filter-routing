"""Open-weight strong LLM as the oracle ($0: runs on your own or a free Kaggle/Colab GPU).

Uses the same prompt and the same yes/no next-token method as the cheap scorer
(semroute/scorers/local_llm.py): answer = log-odds(yes vs no) >= 0. Prefill only, no
generation, so judging ~16k records with a 4-bit 14B model takes on the order of an
hour on a T4. Responses go through the shared ResponseCache, so an interrupted run
resumes where it stopped; calls are logged with purpose "oracle_collect".
"""

from __future__ import annotations

from semroute.config import LocalLLMCfg
from semroute.oracle.base import OracleResult, StrongLLM
from semroute.scorers.local_llm import LocalLLMScorer


class _OracleScorer(LocalLLMScorer):
    name = "oracle"
    purpose = "oracle_collect"


class LocalLLMOracle(StrongLLM):
    def __init__(self, cfg: LocalLLMCfg, cache=None, ledger=None, scorer: LocalLLMScorer | None = None):
        self.cfg = cfg
        self._scorer = scorer or _OracleScorer(cfg, cache=cache, ledger=ledger)
        self.model_id = self._scorer.model_id

    def judge_records(self, query, records, run_id: str | None = None) -> list[OracleResult]:
        out = []
        for r in self._scorer.score_records(query, records, run_id=run_id):
            out.append(OracleResult(r.record_id, bool(r.logit >= 0), cached=r.cached,
                                    latency_s=r.latency_s, detail={"log_odds": r.logit}))
        return out
