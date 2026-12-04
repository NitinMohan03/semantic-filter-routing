import itertools

import numpy as np
import pandas as pd
import pytest

from semroute.config import ExperimentCfg, Target
from semroute.eval.metrics import prf
from semroute.experiments.runner import base_of, run_grid, summarize_results
from semroute.routing.baselines import cheap_only, oracle_all, random_routing
from semroute.routing.router import Thresholds, route
from semroute.routing.search import best_thresholds, evaluate_grid
from semroute.routing.selectors import (cp_lower, cp_upper, select_adaptive, select_fixed_apriori,
                                        select_fixed_global, select_sample)
from semroute.scorers.base import sigmoid


def population(n, pi=0.3, mu=1.0, k=1.0, seed=0):
    """Synthetic scores with known calibration (see scorers/synthetic.py): k=1 calibrated."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < pi
    z = rng.normal(np.where(y, mu, -mu), 1.0)
    s = sigmoid(k * (2 * mu * z + np.log(pi / (1 - pi))))
    return s, y


# ---------------- router / metrics / baselines ----------------

def test_route_semantics():
    s = np.array([0.95, 0.5, 0.05, 0.9, 0.1])
    o = np.array([False, True, True, True, False])
    r = route(s, o, Thresholds(0.1, 0.9))
    assert r.pred.tolist() == [True, True, False, True, False]
    assert r.to_oracle.tolist() == [False, True, False, False, False]
    assert r.oracle_frac == pytest.approx(0.2)


def test_thresholds_validate_and_baselines():
    with pytest.raises(ValueError):
        Thresholds(0.5, 0.5)
    s = np.array([0.2, 0.7])
    o = np.array([True, False])
    assert oracle_all(s, o).pred.tolist() == [True, False] and oracle_all(s, o).oracle_frac == 1
    co = cheap_only(s, o)
    assert co.pred.tolist() == [False, True] and co.oracle_frac == 0
    assert cheap_only(np.array([0.5]), np.array([False])).pred.tolist() == [True]
    rr = random_routing(np.linspace(0, 1, 100), np.ones(100, bool), 0.3, np.random.default_rng(0))
    assert rr.n_oracle == 30


def test_prf_conventions():
    assert prf([False, False], [False, False]) == {"precision": 1.0, "recall": 1.0, "f1": 1.0,
                                                   "tp": 0, "fp": 0, "fn": 0}
    m = prf([True, True, False], [True, False, True])
    assert (m["precision"], m["recall"]) == (0.5, 0.5)


# ---------------- empirical search ----------------

def test_grid_matches_direct_routing():
    s, y = population(300, seed=1)
    lo_c, hi_c = np.array([-np.inf, 0.1, 0.3]), np.array([0.6, 0.9, np.inf])
    g = evaluate_grid(s, y, lo_c, hi_c)
    for i, j in itertools.product(range(3), range(3)):
        r = route(s, y, Thresholds(lo_c[i], hi_c[j]))
        m = prf(r.pred, y)
        assert g.precision[i, j] == pytest.approx(m["precision"])
        assert g.recall[i, j] == pytest.approx(m["recall"])
        assert g.calls[i, j] == r.n_oracle


def test_best_thresholds_is_cheapest_feasible_brute_force():
    s, y = population(80, seed=2)
    res = best_thresholds(s, y, 0.9, 0.9)
    r = route(s, y, res.thresholds)
    m = prf(r.pred, y)
    assert m["precision"] >= 0.9 and m["recall"] >= 0.9
    u = np.unique(s)
    best = r.n_oracle
    for lo in np.concatenate([[-np.inf], u]):
        for hi in np.concatenate([u, [np.inf]]):
            if lo >= hi:
                continue
            rr = route(s, y, Thresholds(lo, hi))
            mm = prf(rr.pred, y)
            if mm["precision"] >= 0.9 and mm["recall"] >= 0.9:
                assert rr.n_oracle >= best


def test_best_thresholds_empty_and_trivial():
    assert best_thresholds([], [], 0.9, 0.9).thresholds == Thresholds.oracle_all()
    s = np.array([0.0, 1.0])
    res = best_thresholds(s, np.array([False, True]), 1.0, 1.0)
    assert res.est_oracle_frac == 0.0


# ---------------- selectors ----------------

def test_cp_bounds():
    assert cp_lower(0, 10, 0.025) == 0.0 and cp_upper(10, 10, 0.025) == 1.0
    assert cp_lower(10, 10, 0.025) == pytest.approx(0.025 ** (1 / 10))
    assert cp_lower(50, 100, 0.025) < 0.5 < cp_upper(50, 100, 0.025)


def test_fixed_apriori_values():
    th = select_fixed_apriori(0.9, 0.8).thresholds
    assert (th.lo, th.hi) == (pytest.approx(0.2), 0.9)
    th2 = select_fixed_apriori(0.5, 0.5).thresholds
    assert th2.lo < th2.hi == 0.5


def test_fixed_apriori_precision_holds_when_calibrated_not_when_overconfident():
    """Calibrated scores: auto-accept set has precision >= P*. Overconfident: it does not."""
    s_cal, y_cal = population(200_000, k=1.0, seed=3)
    s_over, y_over = population(200_000, k=2.5, seed=3)
    th = select_fixed_apriori(0.9, 0.9).thresholds
    acc_cal = y_cal[s_cal >= th.hi].mean()
    acc_over = y_over[s_over >= th.hi].mean()
    assert acc_cal >= 0.9
    assert acc_over < 0.9


def test_fixed_global_meets_training_filters_when_possible():
    train = [population(400, pi=p, seed=i) for i, p in enumerate([0.2, 0.3, 0.4])]
    sel = select_fixed_global(train, 0.9, 0.9, step=0.02)
    assert sel.info["train_filters_met"] == 3 and sel.n_labels == 0
    assert sel.info["train_mean_oracle_frac"] < 1.0


def test_sample_meets_target_on_its_sample():
    s, y = population(2000, seed=4)
    rng = np.random.default_rng(0)
    sel = select_sample(s, y, 200, 0.9, 0.9, rng)
    assert sel.n_labels == 200
    assert sel.info["est_precision"] >= 0.9 and sel.info["est_recall"] >= 0.9


def test_adaptive_guarantee_holds_across_seeds():
    """Simplified BARGAIN: the target should hold on the population with prob >= ~1 - delta.

    Population precision/recall are measured on a large held-out draw (the 'eval split').
    Reported failure rates: sample-based selection is expected to fail far more often.
    """
    delta, P, R = 0.1, 0.9, 0.9
    pop_s, pop_y = population(100_000, pi=0.3, k=2.5, seed=99)   # overconfident scorer
    fails_adapt, fails_sample, fracs = 0, 0, []
    n_runs = 200
    for seed in range(n_runs):
        th_s, th_y = population(1000, pi=0.3, k=2.5, seed=1000 + seed)
        a = select_adaptive(th_s, th_y, 500, P, R, delta, np.random.default_rng(seed), batch=100)
        ra = route(pop_s, pop_y, a.thresholds)
        m = prf(ra.pred, pop_y)
        fails_adapt += not (m["precision"] >= P and m["recall"] >= R)
        fracs.append(ra.oracle_frac)
        b = select_sample(th_s, th_y, 500, P, R, np.random.default_rng(seed))
        mb = prf(route(pop_s, pop_y, b.thresholds).pred, pop_y)
        fails_sample += not (mb["precision"] >= P and mb["recall"] >= R)
    assert fails_adapt / n_runs <= delta + 0.03
    assert fails_sample > fails_adapt
    assert np.mean(fracs) < 1.0  # it still saves oracle calls


def test_adaptive_rare_positives_falls_back_to_no_auto_reject():
    s, y = population(400, pi=0.01, seed=5)
    sel = select_adaptive(s, y, 400, 0.9, 0.9, 0.05, np.random.default_rng(0))
    assert sel.thresholds.lo == -np.inf  # too few sampled positives to certify recall


# ---------------- runner ----------------

def _frames(n_filters=3, n=1500, k=1.0):
    frames = {}
    for f in range(n_filters):
        s, y = population(n, pi=0.2 + 0.1 * f, k=k, seed=f)
        split = np.array(["calib"] * (n // 5) + ["thresh"] * (n // 5) + ["eval"] * (n - 2 * (n // 5)))
        frames[f"f{f}"] = pd.DataFrame({
            "record_id": [f"r{i}" for i in range(n)], "split": split, "label": y, "oracle": y,
            "score_syn": s, "score_syn_temp": s, "latency_syn": 0.01, "latency_oracle": 1.0,
        })
    return frames


def test_runner_grid_shape_and_invariants():
    cfg = ExperimentCfg(name="t", scorers=["syn", "syn_temp"],
                        selectors=["fixed_apriori", "fixed_global", "sample", "adaptive"],
                        baselines=["oracle_all", "cheap_only", "random"],
                        targets=[Target(precision=0.9, recall=0.9)], sample_sizes=[100], n_seeds=2)
    res = run_grid(_frames(), cfg, log=lambda *_: None)
    per_filter = 1 + 2 * (1 + 1 + 1 + 2 * 2 * 2)   # oracle_all + scorers*(cheap+apriori+global+seeds*(sel+random)*2)
    assert len(res) == 3 * per_filter
    oa = res[res["selector"] == "oracle_all"]
    assert (oa["oracle_frac"] == 1).all() and oa["met"].all()
    co = res[res["selector"] == "cheap_only"]
    assert (co["oracle_frac"] == 0).all()
    # calibrated scorer is charged its calib split; raw is not
    assert (res[res["scorer"] == "syn_temp"]["n_calib_labels"] == 300).all()
    assert (res[res["scorer"] == "syn"]["n_calib_labels"] == 0).all()
    # random baseline matches the budget of the selector it shadows
    for name in ("sample", "adaptive"):
        a = res[res["selector"] == name].reset_index(drop=True)
        b = res[res["selector"] == f"random@{name}"].reset_index(drop=True)
        assert np.allclose(a["oracle_frac"], b["oracle_frac"], atol=1 / 900)
    s = summarize_results(res)
    assert {"saved_frac", "met_rate", "met_rate_vs_oracle"} <= set(s.columns)


def test_rank_only_selectors_ignore_monotone_recalibration():
    """sample/adaptive choose thresholds from ranks only, so a monotone transform of the
    scores (temperature / Platt) must give identical routing; fixed_apriori must not."""
    frames = _frames(2, k=2.5)
    for f in frames.values():
        # very overconfident log-odds: many probabilities saturate to exactly 0.0/1.0,
        # so routing must use the logit columns to keep the ranking intact
        z = 20 * np.log(f["score_syn"] / (1 - f["score_syn"]))
        f["logit_syn"], f["score_syn"] = z, sigmoid(z)
        f["logit_syn_temp"] = z / 25
        f["score_syn_temp"] = sigmoid(z / 25)
        assert (f["score_syn"] == 1.0).sum() > 10  # saturation really happens
    cfg = ExperimentCfg(name="t", scorers=["syn", "syn_temp"],
                        selectors=["fixed_apriori", "sample", "adaptive"], baselines=[],
                        targets=[Target(precision=0.9, recall=0.9)], sample_sizes=[150], n_seeds=3)
    res = run_grid(frames, cfg, log=lambda *_: None)
    for sel in ("sample", "adaptive"):
        a = res[(res.selector == sel) & (res.scorer == "syn")].reset_index(drop=True)
        b = res[(res.selector == sel) & (res.scorer == "syn_temp")].reset_index(drop=True)
        assert np.array_equal(a["oracle_frac"], b["oracle_frac"])
        assert np.array_equal(a["precision"], b["precision"])
    fa = res[res.selector == "fixed_apriori"].set_index(["filter", "scorer"])["oracle_frac"]
    assert not np.allclose(fa.xs("syn", level="scorer"), fa.xs("syn_temp", level="scorer"))


def test_runner_requires_oracle_column():
    f = _frames(1)
    f["f0"] = f["f0"].drop(columns=["oracle"])
    with pytest.raises(ValueError, match="oracle"):
        run_grid(f, ExperimentCfg(name="t", scorers=["syn"]), log=lambda *_: None)


def test_base_of():
    assert base_of("cheap_raw_temp") == "cheap_raw" and base_of("jev_prob") == "jev_prob"
