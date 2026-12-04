import json

import httpx
import numpy as np
import pandas as pd
import pytest

from semroute.cache import ResponseCache
from semroute.calibration.fit import IsotonicCalibration, PlattScaling, TemperatureScaling, make_calibrator
from semroute.calibration.metrics import brier, ece, reliability_table
from semroute.calibration.run import calibrate_frame, headline_table, run_calibration
from semroute.config import ExperimentCfg, JevCfg, JevField, load_config
from semroute.data.types import FilterTask, Query, Record
from semroute.experiments.collect import collect, load_scores
from semroute.ledger import Ledger
from semroute.oracle.base import MockOracle
from semroute.config import MockOracleCfg
from semroute.scorers.base import Scorer, Usage, sigmoid
from semroute.scorers.jev import JevClient, get_path, make_jev_scorers, parse_answer, yes_prob_from_top_logprobs
from semroute.scorers.local_llm import yes_no_log_odds
from semroute.scorers.synthetic import SyntheticScorer


def _task(n=600, pos_every=4, qid="q"):
    recs = [Record(id=f"r{i:04d}", text=f"text {i}", label=(i % pos_every == 0)) for i in range(n)]
    return FilterTask(Query(id=qid, filter="cond"), recs)


def _synthetic_arrays(k, n=4000, mu=1.0, seed=0):
    t = _task(n=n)
    res = SyntheticScorer("s", mu=mu, k=k, seed=seed).score_records(t.query, t.records)
    return np.array([r.score for r in res]), np.array([float(r.label) for r in t.records])


# ---------------- metrics ----------------

def test_ece_brier_basic():
    s = np.array([0.0, 1.0, 0.0, 1.0])
    y = np.array([0, 1, 0, 1])
    assert ece(s, y) == 0.0 and brier(s, y) == 0.0
    s2 = np.full(4, 0.9)
    assert ece(s2, np.array([1, 0, 1, 0])) == pytest.approx(0.4)
    assert brier(s2, np.array([1, 1, 1, 1])) == pytest.approx(0.01)


def test_reliability_table_counts_sum():
    s, y = _synthetic_arrays(1.0, n=500)
    for strategy in ("uniform", "quantile"):
        t = reliability_table(s, y, 10, strategy)
        assert t["count"].sum() == 500


def test_synthetic_calibrated_vs_overconfident():
    s_cal, y = _synthetic_arrays(1.0)
    s_over, _ = _synthetic_arrays(2.5)
    assert ece(s_cal, y) < 0.04
    assert ece(s_over, y) > 2 * ece(s_cal, y)


# ---------------- calibrators ----------------

def test_temperature_recovers_k_and_reduces_ece():
    s, y = _synthetic_arrays(2.5)
    t = TemperatureScaling().fit(s, y)
    assert t.T == pytest.approx(2.5, rel=0.15)
    assert ece(t.transform(s), y) < ece(s, y) / 2


@pytest.mark.parametrize("cls", [PlattScaling, IsotonicCalibration])
def test_other_calibrators_reduce_ece(cls):
    s, y = _synthetic_arrays(2.5)
    fit_s, fit_y, ev_s, ev_y = s[:2000], y[:2000], s[2000:], y[2000:]
    cal = cls().fit(fit_s, fit_y)
    out = cal.transform(ev_s)
    assert np.all((out >= 0) & (out <= 1))
    assert ece(out, ev_y) < ece(ev_s, ev_y)


def test_temp_and_platt_preserve_order():
    s, y = _synthetic_arrays(2.5, n=500)
    for m in ("temp", "platt"):
        out = make_calibrator(m).fit(s, y).transform(s)
        assert np.all(np.diff(out[np.argsort(s)]) >= -1e-12)


def test_platt_single_class_falls_back_to_identity():
    s = np.array([0.2, 0.7, 0.9])
    out = PlattScaling().fit(s, np.ones(3)).transform(s)
    assert np.allclose(out, s)


def test_unknown_method():
    with pytest.raises(ValueError):
        make_calibrator("nope")


# ---------------- scorer base: caching + ledger ----------------

class CountingScorer(Scorer):
    name = "count"

    def __init__(self, **kw):
        super().__init__(model_id="fake", **kw)
        self.calls = 0

    def _call(self, prompt):
        self.calls += 1
        return {"p": 0.8 if "yes-ish" in prompt else 0.1}, Usage(input_tokens=10, output_tokens=1)

    def _extract(self, raw):
        return raw["p"], None, None


def test_scorer_caches_and_logs(tmp_path):
    cache = ResponseCache(tmp_path / "c.sqlite")
    led = Ledger(tmp_path / "l.sqlite")
    sc = CountingScorer(cache=cache, ledger=led)
    q = Query(id="q", filter="f")
    recs = [Record(id="a", text="yes-ish"), Record(id="b", text="nope")]
    r1 = sc.score_records(q, recs)
    r2 = sc.score_records(q, recs)
    assert sc.calls == 2
    assert [x.score for x in r1] == [0.8, 0.1] == [x.score for x in r2]
    assert [x.cached for x in r2] == [True, True]
    assert r1[0].logit == pytest.approx(np.log(0.8 / 0.2))
    df = led.frame()
    assert len(df) == 4 and df["cache_hit"].sum() == 2 and set(df["purpose"]) == {"score"}


# ---------------- Jev extraction ----------------

def test_get_path_and_parse_answer():
    obj = {"choices": [{"message": {"content": " Yes."}, "lp": [{"token": "Yes", "logprob": -0.1}]}]}
    assert get_path(obj, "choices[0].message.content") == " Yes."
    assert parse_answer(" Yes.") is True and parse_answer("no") is False and parse_answer("maybe") is None
    with pytest.raises(KeyError):
        get_path(obj, "choices[1].message")


def test_top_logprobs_to_prob():
    p = yes_prob_from_top_logprobs([{"token": " Yes", "logprob": np.log(0.6)},
                                    {"token": "yes", "logprob": np.log(0.1)},
                                    {"token": "No", "logprob": np.log(0.3)},
                                    {"token": "Maybe", "logprob": np.log(0.0001)}])
    assert p == pytest.approx(0.7)
    assert yes_prob_from_top_logprobs([{"token": "x", "logprob": 0.0}]) == 0.5


def _mock_jev(responses):
    """httpx client whose transport returns canned JSON in order and counts requests."""
    state = {"n": 0}

    def handler(request):
        body = json.loads(request.content)
        assert "{prompt}" not in json.dumps(body)
        r = responses[state["n"] % len(responses)]
        state["n"] += 1
        return httpx.Response(200, json=r)

    return httpx.Client(transport=httpx.MockTransport(handler)), state


def test_jev_prob_and_conf_share_one_call(tmp_path):
    cfg = JevCfg(base_url="http://jev.test", body={"input": "{prompt}"}, answer_path="answer",
                 prob=JevField(path="probability", kind="p_match"),
                 conf=JevField(path="confidence", kind="p_chosen", scale="percent"),
                 input_tokens_path=None, max_workers=1)
    http, state = _mock_jev([{"answer": "no", "probability": 0.2, "confidence": 90}])
    client = JevClient(cfg, client=http)
    cache = ResponseCache(tmp_path / "c.sqlite")
    sc = make_jev_scorers(cfg, cache=cache, client=client)
    q, recs = Query(id="q", filter="f"), [Record(id="a", text="t")]
    prob = sc["jev_prob"].score_records(q, recs)[0]
    conf = sc["jev_conf"].score_records(q, recs)[0]
    assert state["n"] == 1                      # second scorer hit the cache
    assert prob.score == pytest.approx(0.2)
    assert conf.score == pytest.approx(0.1)     # 90% sure of "no" -> P(match)=0.1
    assert prob.answer is False and conf.cached


def test_jev_offline_miss_raises(tmp_path):
    cfg = JevCfg(base_url="http://jev.test", prob=JevField(path="p"))
    sc = make_jev_scorers(cfg, cache=ResponseCache(tmp_path / "c.sqlite"), offline=True)["jev_prob"]
    with pytest.raises(RuntimeError, match="cache-only"):
        sc.score_records(Query(id="q", filter="f"), [Record(id="a", text="t")])


def test_jev_client_requires_env(monkeypatch):
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.delenv("JEV_BASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="JEV_API_KEY"):
        JevClient(JevCfg())


# ---------------- local LLM aggregation (no torch needed) ----------------

def test_yes_no_log_odds():
    logits = np.full((2, 6), -10.0)
    logits[0, [1, 2]] = [np.log(0.3), np.log(0.3)]   # yes ids 1,2
    logits[0, 4] = np.log(0.2)                        # no id 4
    logits[1, 4] = 0.0                                # only "no" is likely
    z = yes_no_log_odds(logits, [1, 2], [4, 5])
    assert sigmoid(z[0]) == pytest.approx(0.75, abs=1e-3)
    assert sigmoid(z[1]) < 0.01
    with pytest.raises(ValueError):
        yes_no_log_odds(logits, [1], [1])


# ---------------- oracle ----------------

def test_mock_oracle_flip_rate_deterministic():
    t = _task(n=2000)
    a = MockOracle(MockOracleCfg(flip=0.1)).judge_records(t.query, t.records)
    b = MockOracle(MockOracleCfg(flip=0.1)).judge_records(t.query, t.records)
    flips = np.mean([x.answer != r.label for x, r in zip(a, t.records)])
    assert [x.answer for x in a] == [x.answer for x in b]
    assert 0.08 < flips < 0.12
    exact = MockOracle().judge_records(t.query, t.records)
    assert all(x.answer == r.label for x, r in zip(exact, t.records))


# ---------------- collect -> calibrate pipeline ----------------

def test_collect_and_calibrate_end_to_end(tmp_path):
    cfg = ExperimentCfg(name="t", data_dir=tmp_path / "data", results_dir=tmp_path / "res",
                        base_scorers=["synthetic_cal", "synthetic_over"],
                        calibration={"bases": ["synthetic_over"], "methods": ["temp", "platt", "iso"]})
    tasks = [_task(n=1500, qid="q1"), _task(n=1500, pos_every=10, qid="q2")]
    scorers = {"synthetic_cal": SyntheticScorer("synthetic_cal", k=1.0),
               "synthetic_over": SyntheticScorer("synthetic_over", k=2.5, seed=1)}
    collect(tasks, cfg, scorers, MockOracle(), log=lambda *_: None)

    frames = load_scores(cfg)
    assert set(frames) == {"q1", "q2"}
    df = frames["q1"]
    assert {"record_id", "split", "label", "oracle", "score_synthetic_cal", "logit_synthetic_over"} <= set(df)
    assert set(df["split"]) == {"calib", "thresh", "eval"}

    new, metrics, fits = run_calibration(frames, cfg, tmp_path / "res" / "t", plots=True)
    assert "score_synthetic_over_temp" in new["q1"]
    assert (tmp_path / "res" / "t" / "calibration_summary.csv").exists()
    assert (tmp_path / "res" / "t" / "reliability" / "ALL.png").exists()
    head = headline_table(metrics)
    assert head.loc["synthetic_over_temp", "ece"] < head.loc["synthetic_over", "ece"]
    # true T = 2.5; q2's calib split has only ~30 positives, so its estimate has sd ~0.3
    t_fit = fits[fits["scorer"] == "synthetic_over_temp"]["T"]
    assert t_fit.between(1.5, 3.5).all()


def test_calibrators_only_see_calib_split():
    """Changing labels outside the calib split must not change the fitted calibrator."""
    cfg = ExperimentCfg(name="t", calibration={"bases": ["s"], "methods": ["temp"]})
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"record_id": [str(i) for i in range(n)],
                       "split": ["calib"] * 100 + ["eval"] * 200,
                       "label": rng.random(n) < 0.3,
                       "score_s": rng.random(n)})
    a, _ = calibrate_frame(df, cfg)
    df2 = df.copy()
    df2.loc[df2["split"] == "eval", "label"] = ~df2.loc[df2["split"] == "eval", "label"]
    b, _ = calibrate_frame(df2, cfg)
    assert np.allclose(a["score_s_temp"], b["score_s_temp"])


def test_configs_load():
    for p in ("configs/kaggle_pilot.yaml", "configs/dryrun.yaml"):
        load_config(p)
