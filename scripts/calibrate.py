"""Fit calibrators on the calib split, report ECE/Brier on eval, draw reliability plots (M2).

    python scripts/calibrate.py configs/kaggle_pilot.yaml

Reads   <data_dir>/scores/<name>/*.parquet   (from collect_scores.py)
Writes  the same parquets with score_<base>_<method> columns added, and
        <results_dir>/<name>/calibration_summary.csv, calibration_fits.csv,
        reliability/*.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semroute.calibration.run import headline_table, run_calibration  # noqa: E402
from semroute.config import load_config  # noqa: E402
from semroute.experiments.collect import load_scores, scores_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    frames = load_scores(cfg, cfg.filters or None)
    out = Path(cfg.results_dir) / cfg.name
    new_frames, metrics, fits = run_calibration(frames, cfg, out, plots=not args.no_plots)
    for fid, df in new_frames.items():
        df.to_parquet(scores_dir(cfg) / f"{fid}.parquet", index=False)

    print(f"[{cfg.name}] calibrated {len(new_frames)} filters -> {out}")
    if not fits.empty:
        print("\nfitted parameters (first rows):")
        print(fits.head(12).round(3).to_string(index=False))
    print("\neval-split calibration vs human labels:")
    print(headline_table(metrics).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
