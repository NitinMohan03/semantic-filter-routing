"""Run the routing grid offline on collected (and calibrated) score tables.

    python scripts/collect_scores.py configs/dryrun.yaml
    python scripts/calibrate.py      configs/dryrun.yaml
    python scripts/run_experiment.py configs/dryrun.yaml

    python scripts/run_experiment.py configs/kaggle_pilot.yaml --oracle-mode human_labels

Writes results/<name>/routing_results.parquet and routing_summary.csv
(results/<name>_labeloracle/ for the perfect-oracle ablation).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from semroute.config import load_config  # noqa: E402
from semroute.experiments.collect import load_scores  # noqa: E402
from semroute.experiments.runner import run_grid, summarize_results, write_results  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--oracle-mode", choices=["model", "human_labels"],
                    help="override the config; human_labels = perfect-oracle ablation, "
                         "written to results/<name>_labeloracle/")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.oracle_mode and args.oracle_mode != cfg.oracle_mode:
        cfg = cfg.model_copy(update={"oracle_mode": args.oracle_mode})
    frames = load_scores(cfg, cfg.filters or None)
    print(f"[{cfg.name}, oracle_mode={cfg.oracle_mode}] {len(frames)} filters x {len(cfg.scorers)} scorers x {len(cfg.targets)} targets, "
          f"selectors={cfg.selectors}, baselines={cfg.baselines}, seeds={cfg.n_seeds}")
    res = run_grid(frames, cfg)
    out = write_results(res, cfg)

    s = summarize_results(res)
    cols = ["scorer", "selector", "target_p", "target_r", "n", "saved_frac", "met_rate",
            "met_rate_vs_oracle", "f1", "threshold_labels", "calib_labels"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(s[cols].sort_values(["target_p", "target_r", "selector", "scorer"]).to_string(index=False))
    print(f"\n{len(res)} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
