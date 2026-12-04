"""Baselines (proposal 4.6): strong LLM on everything, cheap model only, random routing."""

from __future__ import annotations

import numpy as np

from semroute.routing.router import Routed, Thresholds, route


def oracle_all(scores, oracle) -> Routed:
    return route(scores, oracle, Thresholds.oracle_all())


def cheap_only(scores, oracle, cut: float = 0.5) -> Routed:
    return route(scores, oracle, Thresholds.cheap_only(cut))


def random_routing(scores, oracle, frac: float, rng: np.random.Generator, cut: float = 0.5) -> Routed:
    """Send a uniformly random `frac` of records to the oracle; the rest use the cheap
    model's answer at `cut`. Compared at the same budget as a real selector."""
    s = np.asarray(scores, dtype=float)
    o = np.asarray(oracle, dtype=bool)
    k = int(round(frac * len(s)))
    to_oracle = np.zeros(len(s), dtype=bool)
    to_oracle[rng.choice(len(s), size=k, replace=False)] = True
    pred = np.where(to_oracle, o, s >= cut)
    return Routed(pred=pred, to_oracle=to_oracle)
