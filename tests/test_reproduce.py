"""T6.1/T6.2: offline guard (no model calls on cache misses) and the result comparison."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from semroute.cache import OFFLINE_ENV, CacheMiss, ResponseCache
from semroute.data.types import Query, Record
from semroute.scorers.base import Scorer, Usage

ROOT = Path(__file__).resolve().parents[1]


def _load_reproduce():
    spec = importlib.util.spec_from_file_location("reproduce", ROOT / "scripts" / "reproduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CountingScorer(Scorer):
    name = "count"

    def __init__(self, **kw):
        super().__init__("fake-model", **kw)
        self.calls = 0

    def _call(self, prompt):
        self.calls += 1
        return {"p": 0.7}, Usage(3, 1)

    def _extract(self, raw):
        return raw["p"], None, raw["p"] >= 0.5


Q = Query(id="q", filter="is it good")
RECS = [Record(id=f"r{i}", text=f"text {i}", label=True) for i in range(3)]


def test_offline_mode_blocks_cache_misses(tmp_path, monkeypatch):
    cache = ResponseCache(tmp_path / "c.sqlite")
    s = CountingScorer(cache=cache)
    s.score_records(Q, RECS[:2])                       # online: fills the cache
    assert s.calls == 2

    monkeypatch.setenv(OFFLINE_ENV, "1")
    out = s.score_records(Q, RECS[:2])                 # all cached: fine offline
    assert s.calls == 2 and all(r.cached for r in out)
    with pytest.raises(CacheMiss, match="1 uncached prompts for fake-model"):
        s.score_records(Q, RECS)                       # r2 missing: refuses to call
    assert s.calls == 2

    monkeypatch.setenv(OFFLINE_ENV, "0")               # "0" means off
    s.score_records(Q, RECS)
    assert s.calls == 3


def test_steps_order_and_flags():
    rp = _load_reproduce()
    cmds = rp.steps(Path("configs/x.yaml"))
    assert [c[0] for c in cmds] == ["collect_scores.py", "calibrate.py", "run_experiment.py",
                                    "run_experiment.py", "make_report_figs.py", "make_m5_report.py",
                                    "make_report_figs.py", "make_m5_report.py"]
    assert "--offline" in cmds[0] and cmds[3][-2:] == ["--oracle-mode", "human_labels"]
    assert "--oracle-mode" not in cmds[4] and "--oracle-mode" not in cmds[5]
    assert all(c[2:4] == ["--oracle-mode", "human_labels"] for c in cmds[6:])
    assert rp.steps(Path("x"), skip_collect=True)[0][0] == "calibrate.py"
    assert "--offline" not in rp.steps(Path("x"), allow_calls=True)[0]


def test_compare_dirs(tmp_path):
    rp = _load_reproduce()
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        (d / "report").mkdir(parents=True)
    df = pd.DataFrame({"x": [1.0, 2.0], "s": ["u", "v"]})
    df.to_csv(a / "report" / "t.csv", index=False)
    df.to_parquet(a / "r.parquet", index=False)
    df.to_csv(b / "report" / "t.csv", index=False)
    df.to_parquet(b / "r.parquet", index=False)
    (a / "fig.png").write_bytes(b"x")                       # figures are ignored
    assert rp.compare_dirs(a, b) == []

    df.assign(x=[1.0, 2.0 + 1e-6]).to_parquet(b / "r.parquet", index=False)
    (b / "report" / "t.csv").unlink()
    probs = rp.compare_dirs(a, b)
    assert any("differs: r.parquet" in p for p in probs)
    assert any("missing after rerun: report/t.csv" in p for p in probs)
    assert rp.compare_dirs(tmp_path / "empty", b)[0].startswith("no CSV")
