"""Build base scorers by name from an ExperimentCfg."""

from __future__ import annotations

from semroute.config import ExperimentCfg
from semroute.scorers.base import Scorer


def build_base_scorers(cfg: ExperimentCfg, cache=None, ledger=None,
                       offline: bool = False) -> dict[str, Scorer]:
    """`offline=True` builds API scorers without a client: cache hits work, misses raise."""
    out: dict[str, Scorer] = {}
    names = list(cfg.base_scorers)

    jev_names = [n for n in names if n.startswith("jev_")]
    if jev_names:
        from semroute.scorers.jev import make_jev_scorers

        jev = make_jev_scorers(cfg.jev, cache=cache, ledger=ledger, offline=offline)
        for n in jev_names:
            if n not in jev:
                raise ValueError(f"{n} requested but jev.{n.removeprefix('jev_')} is not configured "
                                 "(set it from docs/jev_api.md)")
            out[n] = jev[n]

    if "cheap_raw" in names:
        from semroute.scorers.local_llm import LocalLLMScorer

        out["cheap_raw"] = LocalLLMScorer(cfg.local, cache=cache, ledger=ledger)

    from semroute.scorers.synthetic import SyntheticScorer

    if "synthetic_cal" in names:
        out["synthetic_cal"] = SyntheticScorer("synthetic_cal", mu=1.0, k=1.0, seed=cfg.split.seed)
    if "synthetic_over" in names:
        out["synthetic_over"] = SyntheticScorer("synthetic_over", mu=1.0, k=2.5, seed=cfg.split.seed + 1)

    return {n: out[n] for n in names}
