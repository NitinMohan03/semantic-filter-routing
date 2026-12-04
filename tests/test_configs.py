"""Every config in configs/ loads, and the real-model configs pin model revisions (T4.0b)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from semroute.config import load_config

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))
SHA = re.compile(r"^[0-9a-f]{40}$")
REAL = ["kaggle_pilot.yaml", "kaggle_full.yaml"]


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
    assert p.oracle_model_id() == f.oracle_model_id()
    assert p.strong_local.quantization == f.strong_local.quantization
    assert p.jev.model_id == f.jev.model_id and p.jev.body == f.jev.body
