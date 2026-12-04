"""T5.4 (Q4): confidently wrong cheap-model answers, for the report's failure examples.

A record is a *confident error* for a scorer when its log-odds point the wrong way
(logit >= 0 but the human label is False, or the reverse). These are exactly the records a
router auto-accepts or auto-rejects wrongly once |logit| clears the threshold, so the
largest-|logit| errors are the ones no threshold can save. Uses the eval split only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def confident_errors(frames: dict[str, pd.DataFrame], scorers: list[str], k: int = 5,
                     split: str = "eval") -> pd.DataFrame:
    """Top-k wrong records by |logit| per (filter, scorer), plus per-scorer error stats.

    Columns: filter, scorer, record_id, label, oracle, logit, p_match, abs_logit_pct
    (percentile of |logit| among all eval records of that filter: 1.0 = most confident),
    n_eval, n_wrong, rank.
    """
    from semroute.experiments.runner import _z
    from semroute.scorers.base import sigmoid

    rows = []
    for fid, df in frames.items():
        ev = df[df["split"] == split]
        if ev.empty:
            continue
        y = ev["label"].astype(bool).to_numpy()
        for scorer in scorers:
            if f"logit_{scorer}" not in ev and f"score_{scorer}" not in ev:
                continue
            z = _z(ev, scorer)
            a = np.abs(z)
            wrong = (z >= 0) != y
            pct = pd.Series(a).rank(pct=True).to_numpy()
            idx = np.flatnonzero(wrong)
            idx = idx[np.argsort(-a[idx], kind="stable")][:k]
            for rank, i in enumerate(idx, 1):
                rows.append({
                    "filter": fid, "scorer": scorer, "record_id": ev["record_id"].iloc[i],
                    "label": bool(y[i]),
                    "oracle": bool(ev["oracle"].iloc[i]) if "oracle" in ev else None,
                    "logit": float(z[i]), "p_match": float(sigmoid(z[i])),
                    "abs_logit_pct": float(pct[i]), "n_eval": len(ev),
                    "n_wrong": int(wrong.sum()), "rank": rank})
    return pd.DataFrame(rows)


def attach_text(ex: pd.DataFrame, raw_dir, max_chars: int = 300) -> pd.DataFrame:
    """Add the record text and the filter condition from the SemBench raw data, if present."""
    from semroute.data.sembench import FILTERS, load_task

    if ex.empty:
        return ex
    texts, conds = {}, {}
    for fid in ex["filter"].unique():
        if fid not in FILTERS:
            continue
        task = load_task(fid, raw_dir)
        conds[fid] = task.query.filter
        wanted = set(ex.loc[ex["filter"] == fid, "record_id"])
        texts.update({(fid, r.id): r.text for r in task.records if r.id in wanted})
    out = ex.copy()
    out["condition"] = out["filter"].map(conds)
    out["text"] = [(texts.get((f, r)) or "")[:max_chars]
                   for f, r in zip(out["filter"], out["record_id"])]
    return out
