"""Empirical threshold search: the cheapest (lo, hi) that meets a precision/recall target
on labelled data. Used by the LOTUS-style selector (on an oracle-labelled sample) and
the global fixed selector (pooled over training filters).

Quality is measured against `ref` labels with the router's own semantics: records sent
to the oracle are answered by `ref` itself, so for a candidate (lo, hi)

    TP = P1 - R1(lo)                 (every positive not auto-rejected ends up positive)
    FP = A(hi) - A1(hi)              (auto-accepted non-matches)
    precision = TP / (TP + FP),  recall = TP / P1,  oracle calls = n - A(hi) - R(lo)

where A(hi) = #{s >= hi}, A1 = #{s >= hi, ref}, R(lo) = #{s <= lo}, R1 = #{s <= lo, ref},
P1 = #{ref}. All candidates are scored at once with cumulative counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from semroute.routing.router import Thresholds


@dataclass
class GridEval:
    lo: np.ndarray         # (L,) candidate lo values
    hi: np.ndarray         # (H,) candidate hi values
    precision: np.ndarray  # (L, H)
    recall: np.ndarray     # (L, H)  (constant along H)
    calls: np.ndarray      # (L, H)  oracle calls
    valid: np.ndarray      # (L, H)  lo < hi
    n: int


def evaluate_grid(scores, ref, lo_cands, hi_cands) -> GridEval:
    s = np.asarray(scores, dtype=float)
    r = np.asarray(ref, dtype=bool)
    order = np.argsort(s, kind="stable")
    ss, rr = s[order], r[order]
    cum1 = np.concatenate([[0], np.cumsum(rr)])          # cum1[k] = positives among k smallest
    n, p1 = len(ss), int(rr.sum())
    lo = np.asarray(lo_cands, dtype=float)
    hi = np.asarray(hi_cands, dtype=float)

    k_lo = np.searchsorted(ss, lo, side="right")          # R(lo) = #{s <= lo}
    R, R1 = k_lo, cum1[k_lo]
    k_hi = np.searchsorted(ss, hi, side="left")           # first index with s >= hi
    A, A1 = n - k_hi, p1 - cum1[k_hi]

    tp = (p1 - R1)[:, None].astype(float)
    fp = (A - A1)[None, :].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 1.0)
        rec = np.where(p1 > 0, (p1 - R1) / max(p1, 1), 1.0).astype(float)
    recall = np.broadcast_to(rec[:, None], precision.shape)
    calls = n - A[None, :] - R[:, None]
    valid = lo[:, None] < hi[None, :]
    return GridEval(lo, hi, precision, recall, calls, valid, n)


def candidates_from_scores(scores) -> tuple[np.ndarray, np.ndarray]:
    u = np.unique(np.asarray(scores, dtype=float))
    return np.concatenate([[-np.inf], u]), np.concatenate([u, [np.inf]])


def fixed_grid(step: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    g = np.round(np.arange(0.0, 1.0 + step / 2, step), 10)
    return np.concatenate([[-np.inf], g]), np.concatenate([g, [np.inf]])


@dataclass
class SearchResult:
    thresholds: Thresholds
    est_precision: float
    est_recall: float
    est_oracle_frac: float
    feasible: bool


def best_thresholds(scores, ref, precision: float, recall: float,
                    lo_cands=None, hi_cands=None) -> SearchResult:
    """Fewest oracle calls subject to precision/recall >= target on (scores, ref).

    Ties are broken by the larger total slack (precision - target) + (recall - target).
    (lo=-inf, hi=+inf) always meets the target, so a result always exists.
    """
    if lo_cands is None or hi_cands is None:
        lo_cands, hi_cands = candidates_from_scores(scores)
    g = evaluate_grid(scores, ref, lo_cands, hi_cands)
    if g.n == 0:
        return SearchResult(Thresholds.oracle_all(), 1.0, 1.0, 1.0, True)
    ok = g.valid & (g.precision >= precision) & (g.recall >= recall)
    if not ok.any():  # cannot happen: oracle_all is always feasible
        raise AssertionError("no feasible thresholds")
    slack = (g.precision - precision) + (g.recall - recall)
    calls = np.where(ok, g.calls, np.iinfo(np.int64).max)
    best_calls = calls.min()
    cand = np.where(calls == best_calls, slack, -np.inf)
    i, j = np.unravel_index(np.argmax(cand), cand.shape)
    return SearchResult(Thresholds(float(g.lo[i]), float(g.hi[j])), float(g.precision[i, j]),
                        float(g.recall[i, j]), float(g.calls[i, j] / g.n), True)
