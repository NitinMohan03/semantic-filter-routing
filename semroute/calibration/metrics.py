"""Calibration metrics (proposal 4.6): ECE, Brier score, reliability tables.

Everything here measures calibration of P(match), i.e. the score the router
thresholds, not "top-label" confidence. A score of 0.1 that is right 90% of the
time (record really does not match) counts as well calibrated.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

Strategy = Literal["uniform", "quantile"]


def _bin_edges(scores: np.ndarray, n_bins: int, strategy: Strategy) -> np.ndarray:
    if strategy == "uniform":
        return np.linspace(0.0, 1.0, n_bins + 1)
    if strategy == "quantile":
        edges = np.quantile(scores, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
        return np.unique(edges)  # ties in scores can merge bins
    raise ValueError(strategy)


def reliability_table(scores, labels, n_bins: int = 15, strategy: Strategy = "uniform") -> pd.DataFrame:
    """One row per non-empty bin: mean predicted P(match), observed match rate, count."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    edges = _bin_edges(s, n_bins, strategy)
    idx = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        rows.append({
            "bin": b, "lo": edges[b], "hi": edges[b + 1], "count": int(m.sum()),
            "mean_score": float(s[m].mean()), "frac_pos": float(y[m].mean()),
        })
    return pd.DataFrame(rows, columns=["bin", "lo", "hi", "count", "mean_score", "frac_pos"])


def ece(scores, labels, n_bins: int = 15, strategy: Strategy = "uniform") -> float:
    """Expected calibration error: count-weighted |mean score - match rate| over bins."""
    t = reliability_table(scores, labels, n_bins, strategy)
    if t.empty:
        return float("nan")
    w = t["count"] / t["count"].sum()
    return float((w * (t["mean_score"] - t["frac_pos"]).abs()).sum())


def brier(scores, labels) -> float:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    return float(np.mean((s - y) ** 2))


def summarize(scores, labels, n_bins: int = 15) -> dict[str, float]:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    acc = float(np.mean((s >= 0.5) == (y >= 0.5))) if len(s) else float("nan")
    return {
        "n": int(len(s)),
        "pos_rate": float(y.mean()) if len(y) else float("nan"),
        "ece": ece(s, y, n_bins, "uniform"),
        "ece_quantile": ece(s, y, n_bins, "quantile"),
        "brier": brier(s, y),
        "acc@0.5": acc,
    }
