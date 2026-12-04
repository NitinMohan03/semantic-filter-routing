import pytest

from semroute.cache import ResponseCache, make_key
from semroute.config import ExperimentCfg, SplitCfg, load_config
from semroute.data.splits import split_task
from semroute.data.types import FilterTask, Query, Record, render_prompt
from semroute.ledger import Ledger, Pricing


# ---------- cache ----------

def test_key_is_order_independent_and_param_sensitive():
    a = make_key("m", "p", {"t": 0, "max": 1})
    b = make_key("m", "p", {"max": 1, "t": 0})
    c = make_key("m", "p", {"t": 1, "max": 1})
    assert a == b
    assert a != c


def test_cache_hit_miss_and_persistence(tmp_path):
    path = tmp_path / "c.sqlite"
    cache = ResponseCache(path)
    k = make_key("m", "hello")
    assert cache.get(k) is None
    cache.put(k, "m", {"answer": "yes", "p": 0.9}, latency_s=0.5)
    got = cache.get(k)
    assert got == {"response": {"answer": "yes", "p": 0.9}, "latency_s": 0.5}
    assert (cache.hits, cache.misses) == (1, 1)
    cache.close()

    reopened = ResponseCache(path)
    assert k in reopened and len(reopened) == 1
    reopened.close()


# ---------- ledger ----------

def test_ledger_costs_and_cache_hits_are_free(tmp_path):
    led = Ledger(tmp_path / "l.sqlite", {"strong": Pricing(input_per_m=3.0, output_per_m=15.0)})
    c1 = led.log("strong", "routed", input_tokens=1_000_000, output_tokens=0)
    c2 = led.log("strong", "routed", input_tokens=1_000_000, cache_hit=True)
    c3 = led.log("unpriced", "score", input_tokens=500)
    assert c1 == pytest.approx(3.0)
    assert c2 == 0.0 and c3 == 0.0
    assert led.total() == pytest.approx(3.0)
    s = led.summary().set_index(["model", "purpose"])
    assert s.loc[("strong", "routed"), "calls"] == 2
    assert s.loc[("strong", "routed"), "cache_hits"] == 1
    led.close()


def test_ledger_rejects_unknown_purpose(tmp_path):
    led = Ledger(tmp_path / "l.sqlite")
    with pytest.raises(ValueError):
        led.log("m", "typo")
    led.close()


# ---------- config ----------

def test_split_fractions_must_sum_to_one():
    with pytest.raises(ValueError):
        SplitCfg(calib=0.5, thresh=0.5, eval=0.5)


def test_pilot_config_loads():
    cfg = load_config("configs/kaggle_pilot.yaml")
    assert isinstance(cfg, ExperimentCfg)
    assert cfg.max_records_per_filter == 100
    assert cfg.jev.model_id in cfg.pricing_table()       # Jev priced under its pinned id (D-13)


# ---------- data ----------

def _task(n=100, pos_every=5, qid="q1"):
    recs = [Record(id=f"r{i:03d}", text=f"text {i}", label=(i % pos_every == 0)) for i in range(n)]
    return FilterTask(Query(id=qid, filter="mentions x"), recs)


def test_selectivity():
    assert _task().selectivity == pytest.approx(0.2)
    unlabeled = FilterTask(Query(id="q", filter="f"), [Record(id="a", text="t")])
    assert unlabeled.selectivity is None


def test_splits_are_disjoint_complete_and_stratified():
    task = _task()
    s = split_task(task, SplitCfg())
    ids = s.ids()
    assert not (ids["calib"] & ids["thresh"] or ids["calib"] & ids["eval"] or ids["thresh"] & ids["eval"])
    assert ids["calib"] | ids["thresh"] | ids["eval"] == {r.id for r in task.records}
    assert (len(s.calib), len(s.thresh), len(s.eval)) == (20, 20, 60)
    # stratified: each part keeps the 20% positive rate
    for part in (s.calib, s.thresh, s.eval):
        assert sum(r.label for r in part) / len(part) == pytest.approx(0.2)


def test_splits_are_deterministic_and_input_order_independent():
    task = _task()
    shuffled = FilterTask(task.query, list(reversed(task.records)))
    a = split_task(task, SplitCfg(seed=3)).ids()
    b = split_task(shuffled, SplitCfg(seed=3)).ids()
    c = split_task(task, SplitCfg(seed=4)).ids()
    assert a == b
    assert a != c


def test_prompt_contains_filter_and_text():
    p = render_prompt(Query(id="q", filter="is sarcastic"), Record(id="r", text="oh great"))
    assert "is sarcastic" in p and "oh great" in p
