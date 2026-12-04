"""Pilot gate for the strong LLM: is the oracle clearly better than the cheap model?

    python scripts/oracle_report.py configs/kaggle_pilot.yaml --project configs/kaggle_full.yaml

Per filter, from the collected score tables (all splits, vs human labels):
  n_pos / n_neg            filters with fewer than --min-pos of either are shown but not gated
  bal_acc_*                balanced accuracy, what the gate uses (cheap: score >= 0.5)
  f1_* / acc_*             F1 and accuracy, for reference only: both reward constant answers
                           on skewed filters
  err_corr                 correlation of the two models' error indicators; high values
                           mean shared blind spots, which would flatter routing
  both_wrong               share of records both models get wrong (routing cannot fix these)
  s_per_prompt_*           mean forward-pass seconds per prompt (hardware-dependent)

Gate rule and defaults: decision D-11 in docs/PLAN.md (semroute/analysis/oracle_gate.py).
If it FAILs, switch strong_local to the alternate oracle and log a decision.
Then, when the config has other base scorers (Jev): AUC, balanced accuracy, share of scores
at exactly 0/1 (ties), distinct values and yes-bias per scorer, with SCORER OK/WARN lines
against the cheap model (decision D-13).
--project <cfg> estimates the hours that config's collection needs at this latency.
--strict exits with code 1 unless the verdict is PASS.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from semroute.analysis.oracle_gate import (gate, oracle_quality, project_hours,  # noqa: E402
                                           scorer_check, scorer_quality)
from semroute.config import load_config  # noqa: E402
from semroute.experiments.collect import load_scores  # noqa: E402

# kept for callers of the old helper
report = oracle_quality

COLS = ["filter", "n", "n_pos", "n_neg", "bal_acc_oracle", "bal_acc_cheap", "bal_acc_gap",
        "f1_oracle", "f1_cheap", "acc_oracle", "acc_cheap", "err_corr", "both_wrong", "oracle_refused",
        "s_per_prompt_oracle", "s_per_prompt_cheap"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--cheap", default="cheap_raw")
    ap.add_argument("--min-pos", type=int, default=10)
    ap.add_argument("--min-bal-acc", type=float, default=0.85)
    ap.add_argument("--min-gap", type=float, default=0.05)
    ap.add_argument("--max-both-wrong", type=float, default=0.05)
    ap.add_argument("--project", type=Path, help="config whose collection time to estimate")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    frames = load_scores(cfg, cfg.filters or None)
    q = oracle_quality(frames, args.cheap)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(q[COLS].round(3).to_string(index=False))

    g = gate(q, args.min_pos, args.min_bal_acc, args.min_gap, args.max_both_wrong)
    print("\nper scenario (filters with enough positives):")
    print(g.per_scenario.round(3).to_string(index=False))
    print(f"\nGATE: {g.verdict}  (min_pos={args.min_pos}, min_bal_acc={args.min_bal_acc}, "
          f"min_gap={args.min_gap}, max_both_wrong={args.max_both_wrong})")
    for r in g.reasons:
        print(f"  - {r}")

    # cheap-scorer check (D-13): can the router use each base scorer's scores?
    bases = [b for b in cfg.base_scorers if any(f"score_{b}" in d for d in frames.values())]
    if len(bases) > 1 or (bases and bases[0] != args.cheap):
        sq = scorer_quality(frames, bases)
        print("\nbase scorers vs human labels (all splits):")
        print(sq.round(3).to_string(index=False))
        for s, warns in scorer_check(sq, ref=args.cheap).items():
            print(f"SCORER {s}: {'OK' if not warns else 'WARN'}")
            for w in warns:
                print(f"  - {w}")

    if args.project:
        from semroute.data.sembench import load_tasks

        pcfg = load_config(args.project)
        tasks = load_tasks(pcfg.filters or None, max_records=pcfg.max_records_per_filter,
                           seed=pcfg.split.seed)
        n = sum(len(t.records) for t in tasks)
        print(f"\nprojected collection time for {pcfg.name}: {n} (filter, record) pairs x "
              f"both models ~ {project_hours(q, n):.1f} h of forward passes "
              f"(lower bound; excludes download and loading)")
    return 0 if (g.verdict == "PASS" or not args.strict) else 1


if __name__ == "__main__":
    raise SystemExit(main())
