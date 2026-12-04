"""Pilot gate (D-11): balanced accuracy, enough positives/negatives, per-scenario verdict."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from semroute.analysis.oracle_gate import gate, oracle_quality, project_hours, scenario_of


def _frame(y, oracle, cheap_score, lat=(0.5, 0.1)):
    y = np.asarray(y, bool)
    return pd.DataFrame({"label": y, "oracle": np.asarray(oracle, bool),
                         "score_cheap_raw": np.asarray(cheap_score, float),
                         "latency_oracle": lat[0], "latency_cheap_raw": lat[1]})


def _noisy(y, err, seed):
    rng = np.random.default_rng(seed)
    return y ^ (rng.random(len(y)) < err)


def _frames(oracle_err=0.03, cheap_err=0.25, movie_oracle=None):
    rng = np.random.default_rng(0)
    y_movie = rng.random(400) < 0.74
    y_skin = rng.random(400) < 0.21
    y_allergy = rng.random(100) < 0.042          # a few positives: reported, not gated
    mo = _noisy(y_movie, oracle_err, 1) if movie_oracle is None else movie_oracle(y_movie)
    return {
        "movie_positive": _frame(y_movie, mo, _noisy(y_movie, cheap_err, 2)),
        "med_skin": _frame(y_skin, _noisy(y_skin, oracle_err, 3), _noisy(y_skin, cheap_err, 4)),
        "med_allergy": _frame(y_allergy, _noisy(y_allergy, oracle_err, 5), np.zeros(100)),
    }


def test_scenario_of():
    assert scenario_of("med_skin") == "medical" and scenario_of("movie_harsh") == "movie"


def test_pass_and_rare_filter_not_counted():
    g = gate(oracle_quality(_frames()))
    assert g.verdict == "PASS", g.reasons
    assert g.reasons and "med_allergy" in g.reasons[0]   # too few positives: not counted
    assert set(g.per_scenario["scenario"]) == {"medical", "movie"}


def test_constant_oracle_fails_despite_high_f1():
    # "always yes" on a 74%-positive filter: F1 ~0.85, balanced accuracy exactly 0.5
    q = oracle_quality(_frames(movie_oracle=lambda y: np.ones_like(y)))
    mp = q.set_index("filter").loc["movie_positive"]
    assert mp["f1_oracle"] > 0.8 and mp["bal_acc_oracle"] == pytest.approx(0.5)
    g = gate(q)
    assert g.verdict == "FAIL"
    assert any(r.startswith("movie: oracle balanced accuracy") for r in g.reasons)


def test_small_gap_and_shared_errors_fail():
    g = gate(oracle_quality(_frames(oracle_err=0.10, cheap_err=0.12)))
    assert g.verdict == "FAIL" and any("gap" in r for r in g.reasons)
    # oracle makes exactly the cheap model's errors -> both_wrong = 20%
    fr = _frames()
    for d in fr.values():
        wrong = _noisy(d["label"].to_numpy(), 0.2, 9)
        d["score_cheap_raw"], d["oracle"] = wrong.astype(float), wrong
    g = gate(oracle_quality(fr), min_bal_acc=0.0, min_gap=-1.0)
    assert g.verdict == "FAIL" and any(r.startswith("both_wrong") for r in g.reasons)


def test_inconclusive_without_enough_positives():
    fr = _frames()
    del fr["med_skin"]                       # medical left with only the rare filter
    g = gate(oracle_quality(fr))
    assert g.verdict == "INCONCLUSIVE" and any("medical" in r for r in g.reasons)


def test_project_hours():
    q = oracle_quality(_frames())
    assert project_hours(q, 7200) == pytest.approx((0.5 + 0.1) * 7200 / 3600)
