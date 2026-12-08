"""Every config in configs/ loads, and the real-model configs pin model revisions (T4.0b)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from semroute.config import load_config

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))
SHA = re.compile(r"^[0-9a-f]{40}$")
REAL = ["kaggle_pilot.yaml", "kaggle_full.yaml", "kaggle_emotions.yaml", "full16.yaml"]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_loads(path):
    load_config(path)


@pytest.mark.parametrize("name", REAL)
def test_real_model_revisions_pinned(name):
    cfg = load_config(Path(CONFIGS[0]).parent / name)
    assert SHA.match(cfg.local.revision), f"{name}: local.revision not a commit sha"
    if cfg.strong_provider == "local":
        assert SHA.match(cfg.strong_local.revision), f"{name}: strong_local.revision not a commit sha"


@pytest.mark.parametrize("name", REAL)
def test_real_configs_pin_jev(name):
    cfg = load_config(Path(CONFIGS[0]).parent / name)
    if not any(s.startswith("jev_") for s in cfg.base_scorers):
        pytest.skip("no Jev scorer")
    assert "latest" not in cfg.jev.model_id
    assert cfg.jev.body["model"] == cfg.jev.model_id
    assert cfg.jev.model_id in cfg.pricing, "Jev needs a price for cheap_usd"


def test_pilot_and_full_use_identical_models():
    d = Path(CONFIGS[0]).parent
    p, f = load_config(d / "kaggle_pilot.yaml"), load_config(d / "kaggle_full.yaml")
    assert p.local.model == f.local.model and p.local.revision == f.local.revision
    assert p.jev.model_id == f.jev.model_id and p.jev.body == f.jev.body
    # the full run's strong LLM is the piloted Claude Haiku with the same settings (D-20)
    h = load_config(d / "claude_pilot_haiku.yaml")
    assert f.strong_provider == h.strong_provider == "anthropic"
    assert f.anthropic == h.anthropic and f.oracle_model_id() == h.oracle_model_id()
    assert f.oracle_model_id() in f.pricing, "the paid oracle needs a price for oracle_usd"
    assert f.oracle_reference_price is None, "a reference price would turn measured $ into modeled"


@pytest.mark.parametrize("name", ["kaggle_emotions.yaml", "full16.yaml"])
def test_emotion_configs_match_full_run(name):
    """Same models, settings and grid as kaggle_full (T5.5, D-21): only name and filters differ,
    so the 12 SemBench filters in full16 reuse the kaggle_full answers from the cache."""
    from semroute.data.sembench import CORE_FILTERS, EMOTION_FILTERS
    d = Path(CONFIGS[0]).parent
    f, e = load_config(d / "kaggle_full.yaml"), load_config(d / name)
    drop = {"name", "filters"}
    assert e.model_dump(exclude=drop) == f.model_dump(exclude=drop)
    want = EMOTION_FILTERS if name == "kaggle_emotions.yaml" else CORE_FILTERS + EMOTION_FILTERS
    assert e.filters == want
