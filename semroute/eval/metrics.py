"""Quality metrics for routed filter output (proposal 4.6).

Conventions for empty denominators: precision = 1 when nothing is predicted
positive (no false positives), recall = 1 when there are no true positives
(nothing to miss). Both are reported alongside counts so these cases are visible.
"""

from __future__ import annotations

import numpy as np


def prf(pred, truth) -> dict[str, float]:
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(truth, dtype=bool)
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def meets(m: dict[str, float], precision: float, recall: float) -> bool:
    return m["precision"] >= precision and m["recall"] >= recall
