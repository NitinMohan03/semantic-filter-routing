"""Threshold selectors (proposal 4.3).

  fixed_apriori  thresholds come from the target alone, no data:  hi = P*, lo = 1 - R*.
                 Read as per-record risk caps: auto-accept only if P(match) >= P*,
                 auto-reject only if P(match) <= 1 - R*. If scores are calibrated, the
                 auto-accepted set has precision >= P*. Recall is NOT guaranteed (it
                 depends on how many matches sit near lo), which is exactly what Q2/Q4
                 probe, e.g. for rare matches.
  fixed_global   one (lo, hi) tuned on the thresh splits of *other* filters, reused
                 unchanged on the new filter (Q3). Picks the pair that meets the target
                 on the most training filters, then fewest oracle calls.
  sample         LOTUS-style [1]: label a uniform sample of n records with the oracle,
                 take the cheapest (lo, hi) that meets the target *on the sample*.
                 No guarantee: it overfits the sample.
  adaptive       BARGAIN-style [2] (simplified): thresholds must pass Clopper-Pearson
                 tests at level delta/2 each, scanned in a fixed order and stopping at
                 the first failure (fixed-sequence testing, so no multiplicity
                 correction is needed). The sample grows in batches and stops early once
                 the estimated oracle fraction stops improving.
                 Differences from BARGAIN: no importance-weighted sampling, and the
                 early-stopping rule peeks at labels, so the 1 - delta guarantee is
                 approximate. Validate against the authors' code before claiming it.

All labels a selector consumes are oracle labels on the *thresh* split and are
counted in Selection.n_labels (charged as threshold_label cost).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import beta

from semroute.routing.router import Thresholds
from semroute.routing.search import best_thresholds, evaluate_grid, fixed_grid


@dataclass
class Selection:
    thresholds: Thresholds
    n_labels: int
    info: dict = field(default_factory=dict)


def _safe(lo: float, hi: float) -> Thresholds:
    if lo >= hi:
        lo = float(np.nextafter(hi, -np.inf))
    return Thresholds(lo, hi)


# ---------------- fixed ----------------

def select_fixed_apriori(precision: float, recall: float) -> Selection:
    return Selection(_safe(1.0 - recall, precision), 0, {"rule": "hi=P*, lo=1-R*"})


def select_fixed_global(train: list[tuple[np.ndarray, np.ndarray]], precision: float,
                        recall: float, step: float = 0.01,
                        grid: tuple[np.ndarray, np.ndarray] | None = None) -> Selection:
    """train: list of (scores, oracle) from the thresh splits of the training filters.
    `grid` = (lo candidates, hi candidates) on the same scale as the scores; defaults to
    a probability grid with spacing `step`."""
    lo_c, hi_c = grid if grid is not None else fixed_grid(step)
    n_ok = None
    frac_sum = None
    for s, o in train:
        g = evaluate_grid(s, o, lo_c, hi_c)
        ok = (g.precision >= precision) & (g.recall >= recall)
        frac = g.calls / max(g.n, 1)
        n_ok = ok.astype(int) if n_ok is None else n_ok + ok
        frac_sum = frac if frac_sum is None else frac_sum + frac
    if n_ok is None:
        return Selection(Thresholds.oracle_all(), 0, {"train_filters": 0})
    valid = lo_c[:, None] < hi_c[None, :]
    best_ok = np.where(valid, n_ok, -1).max()
    cand = np.where(valid & (n_ok == best_ok), frac_sum, np.inf)
    i, j = np.unravel_index(np.argmin(cand), cand.shape)
    return Selection(Thresholds(float(lo_c[i]), float(hi_c[j])), 0,
                     {"train_filters": len(train), "train_filters_met": int(best_ok),
                      "train_labels": int(sum(len(s) for s, _ in train)),
                      "train_mean_oracle_frac": float(frac_sum[i, j] / len(train))})


# ---------------- sample (LOTUS-style) ----------------

def select_sample(scores: np.ndarray, oracle: np.ndarray, n: int, precision: float,
                  recall: float, rng: np.random.Generator) -> Selection:
    m = min(n, len(scores))
    idx = rng.choice(len(scores), size=m, replace=False)
    res = best_thresholds(scores[idx], oracle[idx], precision, recall)
    return Selection(res.thresholds, m, {"est_precision": res.est_precision,
                                         "est_recall": res.est_recall,
                                         "est_oracle_frac": res.est_oracle_frac})


# ---------------- adaptive (BARGAIN-style, simplified) ----------------

def cp_lower(k: int, n: int, alpha: float) -> float:
    return 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))


def cp_upper(k: int, n: int, alpha: float) -> float:
    return 1.0 if k == n else float(beta.ppf(1 - alpha, k + 1, n - k))


def _guaranteed_thresholds(s: np.ndarray, o: np.ndarray, precision: float, recall: float,
                           alpha: float) -> tuple[Thresholds, dict]:
    u = np.unique(s)

    # hi: scan from the top down. Candidates whose accepted set is too small to ever
    # pass (even if all positive) are skipped; that depends on set size only, not on
    # labels, so the fixed-sequence argument still holds.
    if precision <= 0:
        m_min = 1
    elif precision >= 1:
        m_min = len(s) + 1  # a CP lower bound never reaches 1
    else:
        m_min = math.ceil(math.log(alpha) / math.log(precision))
    hi = np.inf
    for v in u[::-1]:
        acc = s >= v
        m = int(acc.sum())
        if m < m_min:
            continue
        if cp_lower(int(o[acc].sum()), m, alpha) >= precision:
            hi = float(v)
        else:
            break

    # lo: scan from the bottom up; test the share of sampled positives auto-rejected.
    lo = -np.inf
    pos = s[o]
    n1 = len(pos)
    if n1 > 0:
        for v in u:
            if v >= hi:
                break
            k = int((pos <= v).sum())
            if cp_upper(k, n1, alpha) <= 1.0 - recall:
                lo = float(v)
            else:
                break
    return _safe(lo, hi), {"n_pos": n1}


def select_adaptive(scores: np.ndarray, oracle: np.ndarray, n_max: int, precision: float,
                    recall: float, delta: float, rng: np.random.Generator,
                    batch: int = 50, min_gain: float = 0.01) -> Selection:
    """Grow the oracle-labelled sample in batches; stop at n_max or when one more batch
    lowered the estimated oracle fraction by less than `min_gain`."""
    order = rng.permutation(len(scores))
    n_max = min(n_max, len(scores))
    alpha = delta / 2
    used, prev_frac = 0, np.inf
    th, info, frac = Thresholds.oracle_all(), {}, 1.0
    while used < n_max:
        used = min(used + batch, n_max)
        s, o = scores[order[:used]], oracle[order[:used]].astype(bool)
        th, info = _guaranteed_thresholds(s, o, precision, recall, alpha)
        frac = float(((s > th.lo) & (s < th.hi)).mean())
        # only stop once thresholds save something; a still-all-oracle result means the
        # sample is too small for any test to pass yet, so keep sampling
        if used > batch and frac < 1.0 and prev_frac - frac < min_gain:
            break
        prev_frac = frac
    return Selection(th, used, {"est_oracle_frac": frac, "delta": delta, **info})
