"""Score every record once with every base scorer + the oracle (M2).

    python scripts/collect_scores.py configs/kaggle_pilot.yaml
    python scripts/collect_scores.py configs/dryrun.yaml          # synthetic, no models needed
    python scripts/collect_scores.py configs/main.yaml --offline  # cache only: no model or API calls

All model responses go through the cache, so rerunning is free.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semroute.cache import OFFLINE_ENV, ResponseCache, offline_mode  # noqa: E402
from semroute.config import load_config  # noqa: E402
from semroute.data.sembench import load_tasks, verify  # noqa: E402
from semroute.env import load_dotenv  # noqa: E402
from semroute.experiments.collect import collect  # noqa: E402
from semroute.ledger import Ledger  # noqa: E402
from semroute.oracle.base import make_oracle  # noqa: E402
from semroute.scorers.factory import build_base_scorers  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--offline", action="store_true",
                    help="cached responses only; any cache miss raises CacheMiss (no model calls)")
    ap.add_argument("--no-oracle", action="store_true")
    args = ap.parse_args()

    load_dotenv()  # API keys from .env, if present (never overrides the environment)
    if args.offline:  # every scorer and the oracle raise CacheMiss instead of calling a model
        os.environ[OFFLINE_ENV] = "1"
    offline = args.offline or offline_mode()
    cfg = load_config(args.config)
    verify()
    cache = ResponseCache(cfg.cache_path)
    ledger = Ledger(cfg.ledger_path, cfg.pricing_table())
    run_id = f"collect-{cfg.name}-{uuid.uuid4().hex[:8]}"

    tasks = load_tasks(cfg.filters or None, max_records=cfg.max_records_per_filter, seed=cfg.split.seed)
    scorers = build_base_scorers(cfg, cache=cache, ledger=ledger, offline=offline)
    oracle = None if args.no_oracle else make_oracle(cfg, cache=cache, ledger=ledger)
    print(f"[{cfg.name}] {len(tasks)} filters, scorers={list(scorers)}, "
          f"oracle={oracle.model_id if oracle else None}, run_id={run_id}")

    hits0, miss0 = cache.hits, cache.misses
    t0 = time.perf_counter()
    collect(tasks, cfg, scorers, oracle, run_id=run_id)
    dt = time.perf_counter() - t0

    print(f"\ndone in {dt:.1f}s; cache hits={cache.hits - hits0} misses={cache.misses - miss0}")
    df = ledger.frame()
    run = df[df["run_id"] == run_id]
    if not run.empty:
        s = run.groupby("model").agg(calls=("model", "size"), cache_hits=("cache_hit", "sum"),
                                     cost_usd=("cost_usd", "sum"), latency_s=("latency_s", "sum"))
        fresh = (s["calls"] - s["cache_hits"]).clip(lower=1)
        s["usd_per_1k_fresh_calls"] = 1000 * s["cost_usd"] / fresh
        s["sec_per_fresh_call"] = s["latency_s"] / fresh
        print(s.round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
