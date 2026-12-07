"""Offline tests for the Claude oracle: a fake client stands in for the SDK."""

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from semroute.cache import CacheMiss, OFFLINE_ENV, ResponseCache
from semroute.config import AnthropicOracleCfg, ExperimentCfg, PricingCfg
from semroute.data.types import Query, Record, render_prompt
from semroute.experiments.runner import _oracle_cpc, oracle_cost
from semroute.ledger import Ledger, Pricing
from semroute.oracle.anthropic import FALLBACK_BETA, MATCH_SCHEMA, AnthropicOracle
from semroute.oracle.base import MockOracle, make_oracle

SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"


def _resp(match=None, stop="end_turn", category=None, text=None, n_in=120, n_out=8):
    content = []
    if text is not None:
        content = [SimpleNamespace(type="text", text=text)]
    elif match is not None:
        content = [SimpleNamespace(type="thinking", thinking=""),
                   SimpleNamespace(type="text", text=json.dumps({"match": match}))]
    return SimpleNamespace(
        stop_reason=stop, model=SONNET, content=content,
        stop_details=SimpleNamespace(category=category) if stop == "refusal" else None,
        usage=SimpleNamespace(input_tokens=n_in, output_tokens=n_out))


class FakeClient:
    """Answers by looking for 'YES' in the prompt; records every request."""

    def __init__(self, override=None):
        self.calls = []
        self.lock = threading.Lock()
        self.override = override or {}
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create_beta))
        self.messages = SimpleNamespace(create=self._create)

    def _answer(self, kw):
        prompt = kw["messages"][0]["content"]
        for key, resp in self.override.items():
            if key in prompt:
                return resp
        return _resp(match="YES" in prompt)

    def _create_beta(self, **kw):
        with self.lock:
            self.calls.append(("beta", kw))
        return self._answer(kw)

    def _create(self, **kw):
        with self.lock:
            self.calls.append(("plain", kw))
        return self._answer(kw)


Q = Query(id="q", filter="The text contains the magic word.")  # must not itself contain "YES"


def _recs(*texts):
    return [Record(id=f"r{i}", text=t) for i, t in enumerate(texts)]


def test_sonnet_request_shape_and_answers():
    fake = FakeClient()
    cfg = AnthropicOracleCfg(model=SONNET, thinking="between_tools", max_workers=2)
    recs = _recs("this says YES", "this says no")
    res = AnthropicOracle(cfg, client=fake).judge_records(Q, recs)
    assert [r.answer for r in res] == [True, False]
    assert not any(r.refused for r in res)

    kind, kw = fake.calls[0]
    assert kind == "beta"
    assert kw["model"] == SONNET
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert kw["thinking"] == {"type": "between_tools"}
    assert kw["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": MATCH_SCHEMA}}
    assert "temperature" not in kw
    prompts = sorted(c[1]["messages"][0]["content"] for c in fake.calls)
    assert prompts == sorted(render_prompt(Q, r) for r in recs)


def test_haiku_uses_plain_endpoint_without_fallbacks():
    fake = FakeClient()
    cfg = AnthropicOracleCfg(model=HAIKU, thinking="disabled", fallbacks=False)
    AnthropicOracle(cfg, client=fake).judge_records(Q, _recs("YES"))
    kind, kw = fake.calls[0]
    assert kind == "plain" and "betas" not in kw and "fallbacks" not in kw
    assert kw["thinking"] == {"type": "disabled"} and kw["model"] == HAIKU


@pytest.mark.parametrize("kwargs", [
    dict(model=SONNET, thinking="disabled"),                    # Sonnet 5.5 rejects disabled
    dict(model=HAIKU, thinking="between_tools", fallbacks=False),  # Sonnet 5.5 only
    dict(model=HAIKU, thinking="disabled"),                     # Haiku has no server fallback
    dict(model=HAIKU, thinking="disabled", fallbacks=False, effort="max"),  # thinking off needs <= high
])
def test_invalid_settings_rejected(kwargs):
    with pytest.raises(ValueError):
        AnthropicOracleCfg(**kwargs)


def test_refusal_truncation_and_bad_json_are_flagged_not_guessed():
    fake = FakeClient(override={
        "REFUSE": _resp(stop="refusal", category="bio"),
        "TRUNC": _resp(stop="max_tokens"),
        "GARBLED": _resp(text="not json"),
    })
    orc = AnthropicOracle(AnthropicOracleCfg(), client=fake)
    res = {r.record_id: r for r in orc.judge_records(Q, _recs("REFUSE", "TRUNC", "GARBLED", "YES"))}
    for rid in ("r0", "r1", "r2"):
        assert res[rid].refused and res[rid].answer is False
    assert res["r0"].detail["refusal_category"] == "bio"
    assert "parse_error" in res["r2"].detail
    assert not res["r3"].refused and res["r3"].answer is True


def test_cache_ledger_and_cache_key(tmp_path):
    fake = FakeClient()
    cache = ResponseCache(tmp_path / "c.sqlite")
    led = Ledger(tmp_path / "l.sqlite", {SONNET: Pricing(input_per_m=2.0, output_per_m=10.0)})
    orc = AnthropicOracle(AnthropicOracleCfg(), cache=cache, ledger=led, client=fake)
    recs = _recs("YES", "no", "YES again")
    a = orc.judge_records(Q, recs)
    b = orc.judge_records(Q, recs)
    assert len(fake.calls) == 3
    assert [x.answer for x in a] == [x.answer for x in b] and all(x.cached for x in b)
    df = led.frame()
    assert set(df["purpose"]) == {"oracle_collect"}
    assert df["cache_hit"].sum() == 3
    # 3 fresh calls x (120 in * $2/M + 8 out * $10/M)
    assert led.total() == pytest.approx(3 * (120 * 2 + 8 * 10) / 1e6)

    # a different request setting must not reuse the old cached answer
    for cfg in (AnthropicOracleCfg(effort="medium"), AnthropicOracleCfg(thinking="between_tools")):
        n = len(fake.calls)
        AnthropicOracle(cfg, cache=cache, client=fake).judge_records(Q, recs[:1])
        assert len(fake.calls) == n + 1


def test_offline_mode_raises_on_cache_miss(tmp_path, monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV, "1")
    fake = FakeClient()
    orc = AnthropicOracle(AnthropicOracleCfg(), cache=ResponseCache(tmp_path / "c.sqlite"), client=fake)
    with pytest.raises(CacheMiss):
        orc.judge_records(Q, _recs("YES"))
    assert fake.calls == []


def test_make_oracle_and_model_id():
    cfg = ExperimentCfg(name="t", strong_provider="anthropic",
                        anthropic=AnthropicOracleCfg(model=HAIKU, thinking="disabled", fallbacks=False))
    orc = make_oracle(cfg)
    assert isinstance(orc, AnthropicOracle) and orc.model_id == cfg.oracle_model_id() == HAIKU
    assert isinstance(make_oracle(ExperimentCfg(name="t")), MockOracle)


def test_oracle_cost_is_measured_from_ledger(tmp_path):
    led_path = tmp_path / "l.sqlite"
    led = Ledger(led_path, {SONNET: Pricing(input_per_m=2.0, output_per_m=10.0)})
    for n_in in (100, 300):
        led.log(SONNET, "oracle_collect", input_tokens=n_in, output_tokens=10)
    led.log(SONNET, "oracle_collect", input_tokens=10_000, cache_hit=True)  # ignored
    led.close()

    _oracle_cpc.cache_clear()
    cfg = ExperimentCfg(name="t", strong_provider="anthropic", ledger_path=led_path)
    cost, basis = oracle_cost(cfg)
    assert basis == "measured" and cost == pytest.approx((200 * 2 + 10 * 10) / 1e6)

    _oracle_cpc.cache_clear()
    cfg2 = ExperimentCfg(name="t", strong_provider="anthropic", ledger_path=led_path,
                         pricing={SONNET: PricingCfg(per_call=0.01)})
    assert oracle_cost(cfg2) == (0.01, "config")

    _oracle_cpc.cache_clear()
    cfg3 = ExperimentCfg(name="t", strong_provider="anthropic", ledger_path=tmp_path / "none.sqlite")
    assert np.isnan(oracle_cost(cfg3)[0])
