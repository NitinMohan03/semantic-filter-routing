"""One command from cached scores to every table and figure (T6.1), with an optional
reproducibility check (T6.2).

    python scripts/reproduce.py configs/dryrun.yaml
    python scripts/reproduce.py configs/kaggle_full.yaml --verify
    python scripts/reproduce.py configs/kaggle_full.yaml --skip-collect   # score tables only, no cache

Steps (each is the normal script, run with this interpreter from the repo root):
  1. collect_scores.py --offline   rebuild score tables from the response cache; any
                                   cache miss stops the run (CacheMiss), so no model
                                   is ever called. --allow-calls lifts this.
  2. calibrate.py                  fit temp/platt/iso on calib, add score_/logit_ columns
  3. run_experiment.py             routing grid with the real oracle
  4. run_experiment.py --oracle-mode human_labels   perfect-oracle ablation
  5. make_report_figs.py           M4 tables and figures (real oracle, + ablation)
  6. make_m5_report.py             M5 tables (real oracle)
  7. make_report_figs.py / make_m5_report.py --oracle-mode human_labels
                                   the same reports with human labels as the oracle

--verify snapshots results/<name>/ and results/<name>_labeloracle/, deletes them, reruns,
and compares every CSV and parquet (numeric tolerance 1e-9; figures are skipped).
Exit code 1 if anything differs or is missing.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402

from semroute.cache import OFFLINE_ENV  # noqa: E402
from semroute.config import load_config  # noqa: E402


def steps(cfg: Path, skip_collect: bool = False, allow_calls: bool = False,
          no_plots: bool = False) -> list[list[str]]:
    c = str(cfg)
    out = []
    if not skip_collect:
        out.append(["collect_scores.py", c] + ([] if allow_calls else ["--offline"]))
    out.append(["calibrate.py", c] + (["--no-plots"] if no_plots else []))
    out.append(["run_experiment.py", c])
    out.append(["run_experiment.py", c, "--oracle-mode", "human_labels"])
    out.append(["make_report_figs.py", c] + (["--no-plots"] if no_plots else []))
    out.append(["make_m5_report.py", c])
    out.append(["make_report_figs.py", c, "--oracle-mode", "human_labels"]
               + (["--no-plots"] if no_plots else []))
    out.append(["make_m5_report.py", c, "--oracle-mode", "human_labels"])
    return out


def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def compare_dirs(before: Path, after: Path, rtol: float = 1e-9) -> list[str]:
    """Differences between two result trees (CSV and parquet only). Empty list = identical."""
    problems = []
    files = sorted(p.relative_to(before) for p in before.rglob("*")
                   if p.suffix in (".csv", ".parquet"))
    if not files:
        return [f"no CSV/parquet files under {before}"]
    for rel in files:
        a, b = before / rel, after / rel
        if not b.exists():
            problems.append(f"missing after rerun: {rel.as_posix()}")
            continue
        da, db = _read(a), _read(b)
        try:
            pd.testing.assert_frame_equal(da, db, check_exact=False, rtol=rtol, atol=1e-12,
                                          check_dtype=False)
        except AssertionError as e:
            problems.append(f"differs: {rel.as_posix()}: {str(e).splitlines()[0]}")
    return problems


def run_steps(cmds: list[list[str]], env: dict[str, str]) -> None:
    for cmd in cmds:
        argv = [sys.executable, str(ROOT / "scripts" / cmd[0]), *cmd[1:]]
        print(f"\n=== {' '.join(cmd)}", flush=True)
        subprocess.run(argv, cwd=ROOT, env=env, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--skip-collect", action="store_true",
                    help="use the score tables already in <data_dir>/scores/<name>/")
    ap.add_argument("--allow-calls", action="store_true",
                    help="let collect_scores.py call models on cache misses (costs GPU time/$)")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="delete results, rerun, and compare against the previous tables")
    args = ap.parse_args()

    cfg = load_config(args.config)
    res_dirs = [ROOT / cfg.results_dir / cfg.name, ROOT / cfg.results_dir / f"{cfg.name}_labeloracle"]
    env = dict(os.environ)
    if not args.allow_calls:
        env[OFFLINE_ENV] = "1"   # belt and braces: every script refuses model calls

    snap = None
    if args.verify:
        if not any(d.exists() for d in res_dirs):
            print(f"--verify needs existing results in {res_dirs[0]}; run once without it first")
            return 1
        snap = Path(tempfile.mkdtemp(prefix="semroute-verify-"))
        for d in res_dirs:
            if d.exists():
                shutil.copytree(d, snap / d.name)
                shutil.rmtree(d)
        print(f"snapshot of previous results -> {snap}; results deleted")

    try:
        run_steps(steps(args.config, args.skip_collect, args.allow_calls, args.no_plots), env)
    except subprocess.CalledProcessError as e:
        print(f"\nstep failed (exit {e.returncode}): {' '.join(map(str, e.cmd[1:]))}")
        if snap is not None:
            print(f"previous results kept in {snap}")
        return 1

    if snap is not None:
        problems = []
        for d in res_dirs:
            if (snap / d.name).exists():
                problems += compare_dirs(snap / d.name, d)
        n = sum(1 for p in snap.rglob("*") if p.suffix in (".csv", ".parquet"))
        if problems:
            print(f"\nREPRODUCIBILITY CHECK FAILED ({len(problems)} of {n} files):")
            print("\n".join(f"  {p}" for p in problems))
            print(f"previous results kept in {snap}")
            return 1
        print(f"\nreproducibility check passed: {n} CSV/parquet files identical")
        shutil.rmtree(snap, ignore_errors=True)
    print(f"\nall outputs in {res_dirs[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
