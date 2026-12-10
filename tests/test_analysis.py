"""M4 report tables and the reference frontier (semroute/analysis/tables.py). Offline."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from semroute.analysis import tables as T
from semroute.eval.metrics import prf
from semroute.routing.router import Thresholds, route


def test_clopper_pearson_known_values():
    lo, hi = T.clopper_pearson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.3085, abs=1e-4)
    lo, hi = T.clopper_pearson(10, 10)
    assert hi == 1.0 and lo == pytest.approx(0.6915, abs=1e-4)
    lo, hi = T.clopper_pearson(5, 10)
    assert lo < 0.5 < hi
    assert np.isnan(T.clopper_pearson(0, 0)[0])


def test_t_interval():
    m, lo, hi = T.t_interval([1.0])
    assert m == 1.0 and np.isnan(lo) and np.isnan(hi)
    m, lo, hi = T.t_interval([0.0, 1.0, 2.0, np.nan])
    assert m == 1.0 and lo < 1.0 < hi


def _brute_frontier(s, y, o, grid):
    cands = np.concatenate([[-np.inf], np.unique(s), [np.inf]])
    pts = []
    for lo, hi in itertools.product(cands, cands):
        if not lo < hi:
            continue
        r = route(s, o, Thresholds(lo, hi))
        pts.append((r.oracle_frac, prf(r.pred, y)["f1"]))
    pts = np.array(pts)
    return np.array([pts[pts[:, 0] <= x + 1e-12, 1].max() for x in grid])


def test_reference_frontier_matches_brute_force():
    rng = np.random.default_rng(0)
    n = 40
    y = rng.random(n) < 0.3
    s = np.round(np.where(y, 1.0, -1.0) + rng.normal(0, 1.2, n), 1)   # rounding -> ties
    o = y ^ (rng.random(n) < 0.1)                                     # imperfect oracle
    grid = np.linspace(0, 1, 11)
    fr = T.reference_frontier(s, y, o, max_cands=10_000, grid=grid)
    np.testing.assert_allclose(fr["f1"].to_numpy(), _brute_frontier(s, y, o, grid), atol=1e-12)
    assert (np.diff(fr["f1"].to_numpy()) >= -1e-12).all()             # monotone in budget


def test_reference_frontier_perfect_scorer():
    y = np.array([0, 0, 0, 1, 1], bool)
    fr = T.reference_frontier(np.arange(5.0), y, ~y, grid=np.array([0.0, 1.0]))
    assert fr["f1"].iloc[0] == 1.0          # perfect ranking needs no oracle calls


def _fake_results() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for fid, scorer, (p, r) in itertools.product(["f1", "f2", "f3"], ["a", "b"], [(0.9, 0.9)]):
        for sel in ["fixed_apriori", "fixed_global"]:
            rows.append(dict(filter=fid, scorer=scorer, selector=sel, n=0, seed=0))
        for sel, n, seed in itertools.product(["sample", "adaptive"], [50, 100], range(3)):
            rows.append(dict(filter=fid, scorer=scorer, selector=sel, n=n, seed=seed))
    rows.append(dict(filter="f1", scorer="-", selector="oracle_all", n=0, seed=0))
    df = pd.DataFrame(rows).assign(target_p=0.9, target_r=0.9, n_eval=100)
    df["oracle_frac"] = rng.uniform(0.1, 0.9, len(df))
    df.loc[df["selector"] == "oracle_all", "oracle_frac"] = 1.0
    df["n_calib_labels"] = 0
    df["oracle_calls"] = (df["oracle_frac"] * 100).round() + df["n"]
    df["f1"] = rng.uniform(0.7, 1.0, len(df))
    df["met"] = rng.random(len(df)) < 0.6
    df["met_vs_oracle"] = rng.random(len(df)) < 0.8
    return df


def test_q1_and_q2_tables():
    res = _fake_results()
    q1 = T.q1_table(res)
    assert set(q1.loc[q1["selector"].isin(["sample", "adaptive"]), "n"]) == {100}   # largest n
    row = q1[(q1["scorer"] == "a") & (q1["selector"] == "sample")].iloc[0]
    sub = res[(res["scorer"] == "a") & (res["selector"] == "sample") & (res["n"] == 100)]
    assert row["saved_frac"] == pytest.approx(1 - sub["oracle_frac"].mean())
    assert row["met_rate"] == pytest.approx(sub["met"].mean())
    assert row["met_rate_lo"] <= row["met_rate"] <= row["met_rate_hi"]
    assert row["filters"] == 3 and row["rows"] == 9
    assert T.q1_table(res, n=50)["n"].max() == 50

    q2 = T.q2_table(res)
    assert set(q2["selector"]) == {"fixed_apriori", "fixed_global"}
    assert (q2["rows"] == 3).all()


def test_q1_paired_zero_for_identical_scorer():
    res = _fake_results()
    copy = res[res["scorer"] == "a"].assign(scorer="a_copy")
    p = T.q1_paired(pd.concat([res, copy]), "a")
    same = p[p["scorer"] == "a_copy"]
    assert len(same) == 4
    assert np.allclose(same["d_saved_frac"], 0) and np.allclose(same["d_met_rate"], 0)
    with pytest.raises(ValueError):
        T.q1_paired(res, "missing")


def test_label_efficiency_and_ablation():
    res = _fake_results()
    le = T.label_efficiency(res)
    assert set(le["n"]) == {50, 100} and set(le["selector"]) == {"sample", "adaptive"}
    perfect = res.assign(met=True)
    ab = T.ablation_table(res, perfect)
    assert (ab["met_rate_perfect"] == 1.0).all()
    assert np.allclose(ab["met_gap"], 1.0 - ab["met_rate_oracle"])


def test_calls_at_target_picks_cheapest_met_setup():
    res = _fake_results()
    res["met"] = False
    # scorer a: two setups meet the target; the cheaper one (fixed_global) must win
    for sel, frac in [("fixed_apriori", 0.6), ("fixed_global", 0.3)]:
        m = (res["scorer"] == "a") & (res["selector"] == sel)
        res.loc[m, "met"], res.loc[m, "oracle_frac"] = True, frac
        res.loc[m, "oracle_calls"] = frac * 100
    t = T.calls_at_target(res)
    a = t[t["scorer"] == "a"].iloc[0]
    assert a["selector"] == "fixed_global" and a["n_ok"] == 2
    assert a["calls_rel"] == pytest.approx(0.3) and a["calls_saved"] == pytest.approx(0.7)
    # scorer b: nothing meets it, not even oracle_all
    b = t[t["scorer"] == "b"].iloc[0]
    assert b["selector"] == "none" and np.isnan(b["calls_rel"]) and b["n_ok"] == 0
    # a perfect oracle_all is the fallback: calls_rel 1
    res.loc[res["selector"] == "oracle_all", "met"] = True
    b = T.calls_at_target(res).set_index("scorer").loc["b"]
    assert b["selector"] == "oracle_all" and b["calls_rel"] == pytest.approx(1.0)
    # candidates: 2 fixed + 2 selectors x 2 budgets + oracle_all
    assert b["n_cands"] == 7


def test_to_markdown():
    md = T.to_markdown(pd.DataFrame({"a": ["x"], "b": [0.12345], "c": [np.nan]}))
    assert md.splitlines()[0] == "| a | b | c |"
    assert "| x | 0.123 |  |" in md
    assert "no rows" in T.to_markdown(pd.DataFrame())
