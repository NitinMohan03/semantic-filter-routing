"""Pilot gate for the strong LLM (T4.0a, decision D-11): is the oracle clearly better than
the cheap model, judged on filters with enough positives to tell?

Neither accuracy nor F1 can decide this on skewed filters. At 4.2% selectivity a model that
always says "no" is 95.8% accurate; at 74% (movie_positive) one that always says "yes" has
F1 0.85. Balanced accuracy (mean of the true-positive and true-negative rates) is 0.5 for
any constant answer, so the gate uses it, and only counts filters with at least `min_pos`
positives *and* negatives. F1 and accuracy are reported for reference.

PASS needs, for every scenario (movie, medical) with at least one counted filter:
  * mean oracle balanced accuracy >= `min_bal_acc`, and
  * mean (oracle - cheap) balanced accuracy >= `min_gap`,
and, over all counted filters, mean both_wrong <= `max_both_wrong`.
A scenario with no counted filter makes the verdict INCONCLUSIVE.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from semroute.eval.metrics import prf


def _bal_acc(pred: np.ndarray, y: np.ndarray) -> float:
    tpr = (pred & y).sum() / y.sum() if y.sum() else np.nan
    tnr = (~pred & ~y).sum() / (~y).sum() if (~y).sum() else np.nan
    return float(np.nanmean([tpr, tnr]))


def scenario_of(fid: str) -> str:
    from semroute.data.sembench import FILTERS

    return FILTERS[fid].scenario if fid in FILTERS else fid.split("_")[0]


def oracle_quality(frames: dict[str, pd.DataFrame], cheap: str = "cheap_raw") -> pd.DataFrame:
    """Per filter: oracle vs cheap model against human labels (all splits)."""
    rows = []
    for fid, df in frames.items():
        y = df["label"].astype(bool).to_numpy()
        o = df["oracle"].astype(bool).to_numpy()
        c = df[f"score_{cheap}"].to_numpy() >= 0.5
        eo, ec = o != y, c != y
        corr = np.corrcoef(eo, ec)[0, 1] if eo.std() > 0 and ec.std() > 0 else np.nan
        rows.append({
            "filter": fid, "scenario": scenario_of(fid), "n": len(df), "n_pos": int(y.sum()),
            "n_neg": int((~y).sum()),
            "f1_oracle": prf(o, y)["f1"], "f1_cheap": prf(c, y)["f1"],
            "bal_acc_oracle": _bal_acc(o, y), "bal_acc_cheap": _bal_acc(c, y),
            "acc_oracle": 1 - eo.mean(), "acc_cheap": 1 - ec.mean(),
            "err_corr": corr, "both_wrong": float((eo & ec).mean()),
            "oracle_refused": int(df["oracle_refused"].sum()) if "oracle_refused" in df else 0,
            "s_per_prompt_oracle": df["latency_oracle"].mean() if "latency_oracle" in df else np.nan,
            "s_per_prompt_cheap": df[f"latency_{cheap}"].mean() if f"latency_{cheap}" in df else np.nan,
        })
    t = pd.DataFrame(rows)
    if not t.empty:
        t["f1_gap"] = t["f1_oracle"] - t["f1_cheap"]
        t["bal_acc_gap"] = t["bal_acc_oracle"] - t["bal_acc_cheap"]
    return t


@dataclass
class GateResult:
    verdict: str                      # PASS / FAIL / INCONCLUSIVE
    reasons: list[str] = field(default_factory=list)
    per_scenario: pd.DataFrame | None = None


def gate(q: pd.DataFrame, min_pos: int = 10, min_bal_acc: float = 0.85, min_gap: float = 0.05,
         max_both_wrong: float = 0.05) -> GateResult:
    counted = q[(q["n_pos"] >= min_pos) & (q["n_neg"] >= min_pos)]
    skipped = sorted(set(q["filter"]) - set(counted["filter"]))
    reasons = ([f"not counted (< {min_pos} positives or negatives): {', '.join(skipped)}"]
               if skipped else [])
    scen = (counted.groupby("scenario")
            .agg(filters=("filter", "size"), bal_acc_oracle=("bal_acc_oracle", "mean"),
                 bal_acc_gap=("bal_acc_gap", "mean"), f1_oracle=("f1_oracle", "mean"),
                 both_wrong=("both_wrong", "mean"))
            .reindex(sorted(set(q["scenario"]))).reset_index())

    missing = scen.loc[scen["filters"].isna(), "scenario"].tolist()
    if missing:
        reasons.append(f"no filter with >= {min_pos} positives and negatives for: "
                       f"{', '.join(missing)}")
        return GateResult("INCONCLUSIVE", reasons, scen)

    ok = True
    for r in scen.itertuples(index=False):
        if r.bal_acc_oracle < min_bal_acc:
            ok = False
            reasons.append(f"{r.scenario}: oracle balanced accuracy {r.bal_acc_oracle:.3f} "
                           f"< {min_bal_acc}")
        if r.bal_acc_gap < min_gap:
            ok = False
            reasons.append(f"{r.scenario}: balanced-accuracy gap {r.bal_acc_gap:.3f} < {min_gap}")
    bw = float(counted["both_wrong"].mean())
    if bw > max_both_wrong:
        ok = False
        reasons.append(f"both_wrong {bw:.3f} > {max_both_wrong}")
    return GateResult("PASS" if ok else "FAIL", reasons, scen)


def project_hours(q: pd.DataFrame, n_records: int) -> float:
    """Lower-bound hours to score `n_records` with both models at the pilot's per-prompt
    latency (forward passes only; excludes model download and loading)."""
    per = float(np.nansum([q["s_per_prompt_oracle"].mean(), q["s_per_prompt_cheap"].mean()]))
    return per * n_records / 3600.0


# --------------------------------------------------------------------------- scorer check
def _auc(score: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC with ties counted as half (rank-based, no sklearn)."""
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def scorer_quality(frames: dict[str, pd.DataFrame], scorers: list[str],
                   extreme: float = 0.005) -> pd.DataFrame:
    """Per filter x scorer, vs human labels: can the router use these scores?

    auc          ranking quality; sample/adaptive depend only on the ranking (README design rule 8)
    bal_acc      balanced accuracy of score >= 0.5
    frac_extreme share of scores within `extreme` of 0 or 1 (clipped to one log-odds value,
                 so they tie and cannot be ranked against each other)
    top_tie      share of records on the single most common score value
    n_unique     distinct score values (Jev rounds to 2 decimals)
    yes_bias     share predicted yes minus the true positive rate (> 0: over-says yes)
    """
    rows = []
    for fid, df in frames.items():
        y = df["label"].astype(bool).to_numpy()
        for s in scorers:
            col = f"score_{s}"
            if col not in df:
                continue
            p = df[col].to_numpy(dtype=float)
            pred = p >= 0.5
            vc = pd.Series(p).value_counts(normalize=True)
            rows.append({
                "filter": fid, "scorer": s, "n": len(df), "n_pos": int(y.sum()),
                "auc": _auc(p, y), "bal_acc": _bal_acc(pred, y),
                "frac_extreme": float(((p <= extreme) | (p >= 1 - extreme)).mean()),
                "top_tie": float(vc.iloc[0]) if len(vc) else np.nan,
                "n_unique": int(len(vc)),
                "yes_bias": float(pred.mean() - y.mean()),
            })
    return pd.DataFrame(rows)


def scorer_check(sq: pd.DataFrame, ref: str = "cheap_raw", max_extreme: float = 0.20,
                 auc_margin: float = 0.05) -> dict[str, list[str]]:
    """Warnings per scorer, compared with `ref` on the same filters (decision D-13):
    frac_extreme above `max_extreme`, mean balanced accuracy below ref's, or mean AUC more
    than `auc_margin` below ref's. An empty list means no warning."""
    out: dict[str, list[str]] = {}
    if sq.empty:
        return out
    m = sq.groupby("scorer")[["auc", "bal_acc", "frac_extreme"]].mean()
    for s, r in m.iterrows():
        if s == ref:
            continue
        w = []
        if r["frac_extreme"] > max_extreme:
            w.append(f"{r['frac_extreme']:.0%} of scores at 0/1 (> {max_extreme:.0%}): ties hurt ranking")
        if ref in m.index:
            if r["bal_acc"] < m.loc[ref, "bal_acc"]:
                w.append(f"balanced accuracy {r['bal_acc']:.3f} < {ref} {m.loc[ref, 'bal_acc']:.3f}")
            if r["auc"] < m.loc[ref, "auc"] - auc_margin:
                w.append(f"AUC {r['auc']:.3f} more than {auc_margin} below {ref} {m.loc[ref, 'auc']:.3f}")
        out[str(s)] = w
    return out
