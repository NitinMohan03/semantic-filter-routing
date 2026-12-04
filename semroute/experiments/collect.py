"""Score every record once with every base scorer and the oracle ("score once, route offline").

Output: one parquet per filter at  <data_dir>/scores/<cfg.name>/<filter_id>.parquet
with columns
    record_id, split ("calib" | "thresh" | "eval"), label, oracle,
    score_<s>, logit_<s>, answer_<s>, latency_<s>   for each base scorer s.
Calibrated columns are added later by calibration/run.py.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from semroute.config import ExperimentCfg
from semroute.data.splits import split_task
from semroute.data.types import FilterTask
from semroute.oracle.base import StrongLLM
from semroute.scorers.base import Scorer


def scores_dir(cfg: ExperimentCfg) -> Path:
    return Path(cfg.data_dir) / "scores" / cfg.name


def collect_task(task: FilterTask, cfg: ExperimentCfg, scorers: dict[str, Scorer],
                 oracle: StrongLLM | None, run_id: str | None = None) -> pd.DataFrame:
    splits = split_task(task, cfg.split)
    split_of = {rid: name for name, ids in splits.ids().items() for rid in ids}
    records = sorted(task.records, key=lambda r: r.id)

    df = pd.DataFrame({
        "record_id": [r.id for r in records],
        "split": [split_of[r.id] for r in records],
        "label": [r.label for r in records],
    })
    for name, scorer in scorers.items():
        res = scorer.score_records(task.query, records, run_id=run_id)
        df[f"score_{name}"] = [x.score for x in res]
        df[f"logit_{name}"] = [x.logit for x in res]
        df[f"answer_{name}"] = [x.answer for x in res]
        df[f"latency_{name}"] = [x.latency_s for x in res]
    if oracle is not None:
        o = oracle.judge_records(task.query, records)
        df["oracle"] = [x.answer for x in o]
        df["oracle_refused"] = [x.refused for x in o]
        df["latency_oracle"] = [x.latency_s for x in o]
        if any("log_odds" in x.detail for x in o):  # local oracle: keep its confidence too
            df["oracle_logit"] = [x.detail.get("log_odds", float("nan")) for x in o]
    df.attrs["query_id"] = task.query.id
    return df


def collect(tasks: list[FilterTask], cfg: ExperimentCfg, scorers: dict[str, Scorer],
            oracle: StrongLLM | None, run_id: str | None = None,
            log=print) -> dict[str, pd.DataFrame]:
    out_dir = scores_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    for task in tasks:
        df = collect_task(task, cfg, scorers, oracle, run_id)
        df.to_parquet(out_dir / f"{task.query.id}.parquet", index=False)
        frames[task.query.id] = df
        refused = int(df["oracle_refused"].sum()) if "oracle_refused" in df else 0
        note = f"  ({refused} oracle refusals/unanswered -> oracle=False)" if refused else ""
        log(f"  {task.query.id:<22} n={len(df):>5}  -> {out_dir / (task.query.id + '.parquet')}{note}")
    return frames


def load_scores(cfg: ExperimentCfg, filter_ids: list[str] | None = None) -> dict[str, pd.DataFrame]:
    d = scores_dir(cfg)
    paths = sorted(d.glob("*.parquet"))
    if filter_ids:
        paths = [d / f"{f}.parquet" for f in filter_ids]
    if not paths:
        raise FileNotFoundError(f"no score tables in {d}; run scripts/collect_scores.py first")
    return {p.stem: pd.read_parquet(p) for p in paths}
