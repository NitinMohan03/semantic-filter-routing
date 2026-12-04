"""Disjoint calib / thresh / eval splits (proposal 4.5).

Splits are made per filter, stratified on the label when ground truth exists,
and are deterministic given (seed, query id) so reruns see identical splits.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from semroute.config import SplitCfg
from semroute.data.types import FilterTask, Record


@dataclass
class Splits:
    calib: list[Record]
    thresh: list[Record]
    eval: list[Record]

    def ids(self) -> dict[str, set[str]]:
        return {
            "calib": {r.id for r in self.calib},
            "thresh": {r.id for r in self.thresh},
            "eval": {r.id for r in self.eval},
        }


def _rng_for(seed: int, query_id: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{query_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _cut(items: list[Record], cfg: SplitCfg) -> tuple[list[Record], list[Record], list[Record]]:
    n = len(items)
    n_calib = int(round(n * cfg.calib))
    n_thresh = int(round(n * cfg.thresh))
    n_calib = min(n_calib, n)
    n_thresh = min(n_thresh, n - n_calib)
    return items[:n_calib], items[n_calib:n_calib + n_thresh], items[n_calib + n_thresh:]


def split_task(task: FilterTask, cfg: SplitCfg) -> Splits:
    rng = _rng_for(cfg.seed, task.query.id)
    records = sorted(task.records, key=lambda r: r.id)  # input-order independent

    if task.has_ground_truth:
        groups = [[r for r in records if r.label], [r for r in records if not r.label]]
    else:
        groups = [records]

    calib, thresh, evl = [], [], []
    for group in groups:
        perm = [group[i] for i in rng.permutation(len(group))]
        c, t, e = _cut(perm, cfg)
        calib += c
        thresh += t
        evl += e
    return Splits(calib=calib, thresh=thresh, eval=evl)
