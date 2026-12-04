"""Jev on the TypeSafe API (D-13), cheap-scorer dollars, the cost/runtime table and the
scorer check. Offline: the Jev client is an httpx MockTransport fed responses shaped like
the 2026-12-02 probe (docs/jev_api.md)."""

from __future__ import annotations

import json
import math

import httpx
import numpy as np
import pandas as pd
import pytest

from semroute.analysis import tables as T
from semroute.analysis.oracle_gate import scorer_check, scorer_quality
from semroute.cache import ResponseCache
from semroute.config import ExperimentCfg, JevCfg, JevField, PricingCfg
from semroute.data.types import Query, Record
from semroute.experiments.runner import cheap_cost
from semroute.ledger import Ledger
from semroute.scorers.jev import JevClient, make_jev_scorers


def _typesafe(noul: float, choice: str, conf: float, tokens: int = 383) -> dict:
    """A response in the shape the TypeSafe API returned on the probe."""
    p_yes = (1 + conf) / 2 if choice == "yes" else (1 - conf) / 2
    return {
        "model": "jev-1.14.0",
        "answers": {
            "match_choice": {"type": "choice", "choice": choice, "confidence": conf,
                             "probabilities": {"yes": round(p_yes, 2), "no": round(1 - p_yes, 2)}},
            "match_noul": {"type": "noul", "noul": noul},
        },
        "usage": {"input_tokens": tokens, "output_tokens": 51},
    }


def _client(responses: list[dict], cfg: JevCfg):
    state = {"n": 0, "bodies": []}

    def handler(request):
        body = json.loads(request.content)
        state["bodies"].append(body)
        r = responses[state["n"] % len(responses)]
        state["n"] += 1
        return httpx.Response(200, json=r)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return JevClient(cfg, client=http), state


def test_default_mapping_reads_noul_and_choice_from_one_call(tmp_path):
    cfg = JevCfg(base_url="http://jev.test", max_workers=1)
    client, state = _client([_typesafe(0.53, "yes", 0.04), _typesafe(0.25, "no", 0.74)], cfg)
    ledger = Ledger(tmp_path / "l.sqlite")
    sc = make_jev_scorers(cfg, cache=ResponseCache(tmp_path / "c.sqlite"), ledger=ledger, client=client)
    q = Query(id="q", filter="cond")
    recs = [Record(id="a", text="warm when charging"), Record(id="b", text="sure, I'd love to")]
    prob = sc["jev_prob"].score_records(q, recs)
    conf = sc["jev_conf"].score_records(q, recs)

    assert state["n"] == 2                                   # jev_conf reused the cached calls
    assert [r.score for r in prob] == pytest.approx([0.53, 0.25])
    assert [r.answer for r in prob] == [True, False]         # p_match: answer = P >= 0.5
    assert [r.score for r in conf] == pytest.approx([0.52, 0.13])   # margin -> P(match)
    assert [r.answer for r in conf] == [True, False]         # margin: the choice made
    body = state["bodies"][0]
    assert body["model"] == "jev-1.14.0" and "{prompt}" not in json.dumps(body)
    assert "cond" in body["state"] and "warm when charging" in body["state"]
    assert set(body["questions"]) == {"match_noul", "match_choice"}
    calls = ledger.frame()
    assert (calls.loc[~calls["cache_hit"].astype(bool), "input_tokens"] == 383).all()


def test_margin_matches_choice_probabilities():
    # on the probe, P(yes) of the choice question == (1 + confidence) / 2 for "yes"
    cfg = JevCfg(base_url="http://jev.test")
    for choice, c in [("yes", 0.04), ("yes", 0.98), ("no", 0.74), ("no", 1.0)]:
        raw = _typesafe(0.5, choice, c)
        s = make_jev_scorers(cfg, client=_client([raw], cfg)[0])["jev_conf"]
        p, z, ans = s._extract(raw)
        assert p == pytest.approx(raw["answers"]["match_choice"]["probabilities"]["yes"], abs=0.006)
        assert ans is (choice == "yes")
        assert math.isfinite(z)                              # exact 0/1 is clipped, not inf


def test_margin_needs_an_answer():
    cfg = JevCfg(base_url="http://jev.test", answer_path=None)
    s = make_jev_scorers(cfg, client=_client([{}], cfg)[0])["jev_conf"]
    with pytest.raises(ValueError, match="answer"):
        s._extract(_typesafe(0.5, "yes", 0.5))


def test_model_id_pins_the_request_model():
    assert JevCfg(model_id="jev-9.9.9").body["model"] == "jev-9.9.9"
    custom = JevCfg(body={"input": "{prompt}"}, prob=JevField(path="p"))
    assert "model" not in custom.body


# ---------------- cheap-scorer dollars ----------------

def _cfg(tmp_path, **kw) -> ExperimentCfg:
    return ExperimentCfg(name="t", ledger_path=str(tmp_path / "ledger.sqlite"), **kw)


def test_cheap_cost_jev_is_measured_from_ledger_tokens(tmp_path):
    cfg = _cfg(tmp_path, pricing={"jev-1.14.0": PricingCfg(input_per_m=0.042)})
    assert math.isnan(cheap_cost(cfg, "jev_prob")[0])        # no ledger rows yet
    led = Ledger(cfg.ledger_path)
    for t in (380, 420):
        led.log("jev-1.14.0", "score", input_tokens=t, output_tokens=51)
    led.log("jev-1.14.0", "score", input_tokens=10_000, cache_hit=True)   # ignored
    led.close()
    cpc, basis = cheap_cost(_cfg(tmp_path, pricing={"jev-1.14.0": PricingCfg(input_per_m=0.042)}),
                            "jev_conf")
    assert basis == "measured" and cpc == pytest.approx(400 * 0.042 / 1e6)


def test_cheap_cost_local_is_modeled_or_zero(tmp_path):
    cfg = _cfg(tmp_path)
    led = Ledger(cfg.ledger_path)
    led.log(cfg.cheap_model_id("cheap_raw"), "score", input_tokens=200)
    led.close()
    assert cheap_cost(cfg, "cheap_raw") == (0.0, "none")
    cfg2 = _cfg(tmp_path, cheap_reference_price=PricingCfg(input_per_m=0.10))
    cpc, basis = cheap_cost(cfg2, "cheap_raw_temp".removesuffix("_temp"))
    assert basis == "modeled" and cpc == pytest.approx(200 * 0.10 / 1e6)
    assert cheap_cost(cfg2, "synthetic_over") == (0.0, "none")


# ---------------- cost / runtime table ----------------

def _res() -> pd.DataFrame:
    rows = []
    for f in ("f1", "f2"):
        for sel, frac in (("oracle_all", 1.0), ("fixed_apriori", 0.3)):
            n_routed = int(100 * frac)
            rows.append({
                "filter": f, "scorer": "s", "selector": sel, "target_p": 0.9, "target_r": 0.9,
                "n": 0, "seed": 0, "n_eval": 100, "oracle_frac": frac, "oracle_calls": n_routed,
                "met": True, "met_vs_oracle": True, "f1": 0.9,
                "cheap_usd": 0.01, "oracle_usd": n_routed * 0.001, "total_usd": 0.01 + n_routed * 0.001,
                "cheap_cost_basis": "measured", "oracle_cost_basis": "modeled",
                "latency_cheap_s": 1.0, "latency_oracle_s": n_routed * 0.5,
                "latency_total_s": 1.0 + n_routed * 0.5,
            })
    return pd.DataFrame(rows)


def test_cost_table():
    t = T.cost_table(_res()).set_index("selector")
    assert t.loc["oracle_all", "total_usd"] == pytest.approx(0.11)
    assert t.loc["fixed_apriori", "usd_per_1k"] == pytest.approx(0.04 / 100 * 1000)
    assert t.loc["fixed_apriori", "runtime_rel"] == pytest.approx(16.0 / 50.0)
    assert t.loc["fixed_apriori", "cheap_cost_basis"] == "measured"
    assert T.cost_table(_res().drop(columns=["total_usd"])).empty    # old results: no table


# ---------------- scorer check ----------------

def test_scorer_check_flags_ties_and_weak_ranking():
    rng = np.random.default_rng(0)
    y = rng.random(400) < 0.3
    good = np.clip(np.where(y, 0.8, 0.2) + rng.normal(0, 0.1, 400), 0.01, 0.99)
    saturated = np.where(y ^ (rng.random(400) < 0.15), 1.0, 0.0)     # all exact 0/1
    df = pd.DataFrame({"label": y, "score_cheap_raw": good, "score_jev_prob": saturated})
    sq = scorer_quality({"f": df}, ["cheap_raw", "jev_prob"])
    row = sq.set_index("scorer").loc["jev_prob"]
    assert row["frac_extreme"] == 1.0 and row["n_unique"] == 2
    warns = scorer_check(sq)
    assert "cheap_raw" not in warns
    assert any("0/1" in w for w in warns["jev_prob"])
    assert any("AUC" in w for w in warns["jev_prob"])
