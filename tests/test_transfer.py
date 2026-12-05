"""M5: category transfer, LOFO / failure-bucket tables, confident-error examples. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from semroute.analysis import tables as T
from semroute.analysis.failures import confident_errors
from semroute.config import ExperimentCfg, Target
from semroute.experiments.runner import run_grid
from semroute.experiments.transfer import filter_category, run_transfer

# real SemBench ids so categories / tags resolve: 2 factual (1 rare, 1 grouped), 2 subjective (1 vague)
FIDS = ["med_acne", "med_skin", "movie_positive", "movie_harsh"]


def _frames(n=600):
    frames = {}
    for i, fid in enumerate(FIDS):
        rng = np.random.default_rng(i)
        y = rng.random(n) < 0.15 + 0.1 * i
        z = np.where(y, 1.5, -1.5) + rng.normal(0, 1.5 + 0.3 * i, n)
        split = np.array(["calib"] * (n // 5) + ["thresh"] * (n // 5) + ["eval"] * (n - 2 * (n // 5)))
        frames[fid] = pd.DataFrame({
            "record_id": [f"{fid}-{j}" for j in range(n)], "split": split, "label": y,
            "oracle": y ^ (rng.random(n) < 0.03), "score_syn": 1 / (1 + np.exp(-z)),
            "logit_syn": z, "latency_syn": 0.0, "latency_oracle": 0.0})
    return frames


def _cfg(**kw):
    return ExperimentCfg(name="t", scorers=["syn"], selectors=["fixed_global"],
                         baselines=[], targets=[Target(precision=0.8, recall=0.8)],
                         sample_sizes=[50], n_seeds=1, **kw)


def test_filter_category_and_buckets():
    assert filter_category("med_acne") == "factual"
    assert filter_category("movie_harsh") == "subjective"
    assert filter_category("nope") == "unknown"
    assert T.filter_buckets("med_acne") == {"category": "factual", "selectivity": "rare",
                                            "vagueness": "crisp"}
    assert T.filter_buckets("movie_harsh")["vagueness"] == "vague"


def test_transfer_all_equals_runner_fixed_global():
    frames, cfg = _frames(), _cfg()
    tr = run_transfer(frames, cfg)
    res = run_grid(frames, cfg, log=lambda *_: None)
    fg = res[res["selector"] == "fixed_global"].set_index("filter")
    allsrc = tr[tr["source"] == "all"].set_index("filter")
    assert len(allsrc) == len(fg) == 4
    for col in ("lo", "hi", "oracle_frac", "met", "f1"):
        assert (allsrc[col] == fg.loc[allsrc.index, col]).all(), col


def test_transfer_sources_exclude_test_filter():
    tr = run_transfer(_frames(), _cfg())
    assert set(tr["source"]) == {"factual", "subjective", "all"}
    # within-category: the one other filter of that category; cross: both of the other
    same = tr[tr["source"] == tr["test_category"]]
    cross = tr[(tr["source"] != tr["test_category"]) & (tr["source"] != "all")]
    assert (same["train_filters"] == 1).all() and (cross["train_filters"] == 2).all()
    assert (tr.loc[tr["source"] == "all", "train_filters"] == 3).all()
    m = T.transfer_matrix(tr)
    assert len(m) == 3 * 2 and (m.groupby("source")["filters"].sum() == 4).all()


def test_transfer_human_labels_mode():
    tr = run_transfer(_frames(), _cfg(oracle_mode="human_labels"))
    assert tr["met_vs_oracle"].equals(tr["met"])


def test_lofo_and_failure_buckets():
    frames = _frames()
    cfg = _cfg().model_copy(update={"selectors": ["fixed_apriori", "fixed_global", "sample"]})
    res = run_grid(frames, cfg, log=lambda *_: None)
    per, summ = T.lofo_table(res)
    assert len(per) == 4 and set(summ["category"]) == {"factual", "subjective", "all"}
    assert summ.loc[summ["category"] == "all", "filters"].iloc[0] == 4
    b = T.failure_buckets(res)
    sel = b[(b["dimension"] == "selectivity") & (b["selector"] == "fixed_apriori")]
    assert set(sel["bucket"]) == {"rare", "common"}
    assert sel.set_index("bucket").loc["rare", "filters"] == 1


def test_confident_errors():
    df = pd.DataFrame({
        "record_id": list("abcdef"), "split": ["eval"] * 5 + ["thresh"],
        "label": [True, True, False, False, True, False],
        "oracle": [True, True, False, True, True, False],
        "logit_syn": [-5.0, 2.0, 3.0, -1.0, -0.5, 9.0], "score_syn": 0.5})
    ex = confident_errors({"med_acne": df}, ["syn", "missing"], k=5)
    assert list(ex["record_id"]) == ["a", "c", "e"]           # wrong, by |logit| desc
    assert list(ex["rank"]) == [1, 2, 3] and (ex["n_wrong"] == 3).all()
    assert ex["abs_logit_pct"].iloc[0] == 1.0                 # most confident eval record
    assert "f" not in set(ex["record_id"])                    # thresh split ignored
    assert len(confident_errors({"med_acne": df}, ["syn"], k=1)) == 1
