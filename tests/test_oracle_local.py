"""Free local oracle, perfect-oracle ablation and modeled oracle cost (no torch, no network)."""

import numpy as np
import pandas as pd
import pytest

from semroute.cache import ResponseCache
from semroute.config import ExperimentCfg, LocalLLMCfg, PricingCfg, Target
from semroute.data.types import Query, Record
from semroute.experiments.runner import _oracle_cpc, oracle_cost, run_grid
from semroute.ledger import Ledger
from semroute.oracle.base import make_oracle
from semroute.oracle.local import LocalLLMOracle, _OracleScorer
from semroute.scorers.base import Usage
from semroute.scorers.local_llm import LocalLLMScorer

Q = Query(id="q", filter="The text contains the magic word.")


class FakeStrong(_OracleScorer):
    """Strong scorer whose 'model' returns log-odds +3 if 'magic' is in the prompt's record, else -3."""

    def __init__(self, cfg, **kw):
        super().__init__(cfg, **kw)
        self.n_calls = 0

    def _call_many(self, prompts):
        self.n_calls += len(prompts)
        return [({"log_odds": 3.0 if "abracadabra" in p else -3.0}, Usage(input_tokens=50), 0.1)
                for p in prompts]


def test_local_oracle_answers_logs_and_caches(tmp_path):
    cache = ResponseCache(tmp_path / "c.sqlite")
    led = Ledger(tmp_path / "l.sqlite")
    cfg = LocalLLMCfg(model="fake/strong", quantization="4bit")
    scorer = FakeStrong(cfg, cache=cache, ledger=led)
    orc = LocalLLMOracle(cfg, scorer=scorer)
    recs = [Record("a", "abracadabra here", True), Record("b", "nothing", False)]

    res = orc.judge_records(Q, recs)
    assert [r.answer for r in res] == [True, False]
    assert res[0].detail["log_odds"] == 3.0 and not res[0].cached
    assert orc.model_id == "local:fake/strong@main"

    res2 = orc.judge_records(Q, recs)       # rerun: all from cache, no model calls
    assert scorer.n_calls == 2 and all(r.cached for r in res2)
    df = led.frame()
    assert set(df["purpose"]) == {"oracle_collect"}
    assert df["cache_hit"].sum() == 2


def test_quantization_is_part_of_cache_key():
    a = LocalLLMScorer(LocalLLMCfg(model="m"))
    b = LocalLLMScorer(LocalLLMCfg(model="m", quantization="4bit"))
    assert "quant" not in a.params  # existing fp16 cache keys stay valid
    assert a.key("p") != b.key("p")


def test_make_oracle_local_is_lazy():
    cfg = ExperimentCfg(name="t", strong_provider="local")
    orc = make_oracle(cfg)  # must not load torch / weights
    assert isinstance(orc, LocalLLMOracle)
    assert orc.model_id == cfg.oracle_model_id() == "local:Qwen/Qwen2.5-14B-Instruct@main"
    assert orc._scorer._model is None


def test_modeled_cost_uses_reference_price(tmp_path):
    cfg = ExperimentCfg(name="t", strong_provider="local", ledger_path=tmp_path / "l.sqlite",
                        oracle_reference_price=PricingCfg(input_per_m=0.2, output_per_m=0.2))
    led = Ledger(cfg.ledger_path)  # no pricing: the local model really costs $0
    for n_in in (100, 300):
        led.log(cfg.oracle_model_id(), "oracle_collect", input_tokens=n_in)
    led.log(cfg.oracle_model_id(), "oracle_collect", input_tokens=10_000, cache_hit=True)  # ignored
    led.log(cfg.oracle_model_id(), "score", input_tokens=10_000)                           # ignored
    led.close()

    _oracle_cpc.cache_clear()
    assert oracle_cost(cfg) == (pytest.approx(200 * 0.2 / 1e6), "modeled")
    _oracle_cpc.cache_clear()
    cost, basis = oracle_cost(cfg.model_copy(update={"oracle_reference_price": None}))
    assert (cost, basis) == (0.0, "measured")
    _oracle_cpc.cache_clear()
    assert oracle_cost(ExperimentCfg(name="t")) == (0.0, "none")  # mock oracle


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.3
    z = np.where(y, 2.0, -2.0) + rng.normal(0, 1.5, n)
    return pd.DataFrame({
        "record_id": [str(i) for i in range(n)],
        "split": np.array(["calib", "thresh", "eval", "eval", "eval"])[np.arange(n) % 5],
        "label": y, "oracle": ~y,  # a maximally wrong collected oracle
        "score_s": 1 / (1 + np.exp(-z)), "logit_s": z,
    })


def test_human_labels_mode_replaces_oracle(tmp_path):
    base = dict(name="t", scorers=["s"], selectors=["fixed_apriori"], baselines=["oracle_all", "cheap_only"],
                targets=[Target(precision=0.9, recall=0.9)], n_seeds=1, ledger_path=tmp_path / "none.sqlite")
    frames = {"f1": _frame(seed=1), "f2": _frame(seed=2)}

    res = run_grid(frames, ExperimentCfg(**base), log=lambda *_: None)
    oa = res[res.selector == "oracle_all"]
    assert (oa.precision == 0).all() and (oa.oracle_mode == "model").all()

    res = run_grid(frames, ExperimentCfg(**base, oracle_mode="human_labels"), log=lambda *_: None)
    oa = res[res.selector == "oracle_all"]
    assert (oa.precision == 1).all() and (oa.recall == 1).all() and oa.met.all()
    assert (res.oracle_mode == "human_labels").all()
    assert {"oracle_calls", "oracle_cost_basis"} <= set(res.columns)
    assert frames["f1"]["oracle"].sum() == (~frames["f1"]["label"]).sum()  # input frames untouched
