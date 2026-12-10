"""Regenerate the M4 tables and figures (Q1, Q2, label efficiency, frontier, ablation)
from results already on disk. Makes no model calls.

    python scripts/run_experiment.py   configs/dryrun.yaml
    python scripts/run_experiment.py   configs/dryrun.yaml --oracle-mode human_labels   # optional, for T4.7
    python scripts/make_report_figs.py configs/dryrun.yaml
    python scripts/make_report_figs.py configs/dryrun.yaml --oracle-mode human_labels

Reads   results/<name>/routing_results.parquet
        results/<name>_labeloracle/routing_results.parquet   (if present -> ablation table)
        <data_dir>/scores/<name>/*.parquet                    (for the reference frontier)
Writes  results/<name>/report/{q1,q1_paired,q2,label_efficiency,calls_at_target,ablation,
        cost,frontier}.csv, tables.md, frontier_P<p>_R<r>.png, label_efficiency_P<p>_R<r>.png
        (--no-plots skips only the PNGs)
With --oracle-mode human_labels it reads results/<name>_labeloracle/ and writes its
report/ there (no ablation table).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from semroute.analysis import tables as T  # noqa: E402
from semroute.config import load_config  # noqa: E402
from semroute.experiments.collect import load_scores  # noqa: E402

# columns shown in tables.md (the CSVs keep everything)
Q1_COLS = ["scorer", "selector", "target_p", "target_r", "n", "saved_frac", "saved_frac_lo",
           "saved_frac_hi", "calls_rel", "met_rate", "met_rate_lo", "met_rate_hi", "f1"]
Q2_COLS = ["scorer", "selector", "target_p", "target_r", "met_rate", "met_rate_lo", "met_rate_hi",
           "met_rate_vs_oracle", "saved_frac", "f1"]
LE_COLS = ["scorer", "selector", "target_p", "target_r", "n", "calls_rel", "calls_rel_lo",
           "calls_rel_hi", "saved_frac", "met_rate", "met_rate_lo", "met_rate_hi"]
COST_COLS = ["scorer", "selector", "target_p", "target_r", "n", "cheap_usd", "oracle_usd",
             "total_usd", "usd_per_1k", "latency_total_s", "runtime_rel", "cheap_cost_basis",
             "oracle_cost_basis"]
CAT_COLS = ["scorer", "target_p", "target_r", "selector", "n", "calls_rel", "calls_rel_lo",
            "calls_rel_hi", "calls_saved", "met_rate", "met_rate_lo", "f1", "n_ok", "n_cands"]
PAIRED_COLS = ["scorer", "ref", "selector", "target_p", "target_r", "n", "d_saved_frac",
               "d_saved_lo", "d_saved_hi", "d_met_rate", "d_met_lo", "d_met_hi"]


def _tag(p: float, r: float) -> str:
    return f"P{p:g}_R{r:g}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--ref-scorer", help="reference for the paired Q1 table "
                                         "(default: cheap_raw if present, else the first scorer)")
    ap.add_argument("--n", type=int, help="label budget for Q1 (default: largest n)")
    ap.add_argument("--oracle-mode", choices=["model", "human_labels"],
                    help="override the config; human_labels reads and writes "
                         "results/<name>_labeloracle/ (the main results, D-20)")
    ap.add_argument("--min-met", type=float, default=0.9,
                    help="met rate a setup needs to count in calls_at_target")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-frontier", action="store_true",
                    help="skip the reference frontier (needs the score tables)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.oracle_mode and args.oracle_mode != cfg.oracle_mode:
        cfg = cfg.model_copy(update={"oracle_mode": args.oracle_mode})
    label_oracle = cfg.oracle_mode == "human_labels"
    res_dir = Path(cfg.results_dir) / (cfg.name + ("_labeloracle" if label_oracle else ""))
    path = res_dir / "routing_results.parquet"
    if not path.exists():
        print(f"missing {path}; run scripts/run_experiment.py {args.config} first")
        return 1
    res = pd.read_parquet(path)
    out = res_dir / "report"
    out.mkdir(parents=True, exist_ok=True)

    scorers = [s for s in cfg.scorers if s in set(res["scorer"])]
    ref = args.ref_scorer or ("cheap_raw" if "cheap_raw" in scorers else scorers[0])

    q1 = T.q1_table(res, args.n)
    q1p = T.q1_paired(res, ref, args.n)
    q2 = T.q2_table(res)
    le = T.label_efficiency(res)
    cat = T.calls_at_target(res, args.min_met)
    tables = {"q1": q1, "q1_paired": q1p, "q2": q2, "label_efficiency": le,
              "calls_at_target": cat}
    cost = T.cost_table(res, args.n)
    if not cost.empty:
        tables["cost"] = cost

    abl_path = Path(cfg.results_dir) / f"{cfg.name}_labeloracle" / "routing_results.parquet"
    if not label_oracle and abl_path.exists():
        tables["ablation"] = T.ablation_table(res, pd.read_parquet(abl_path), args.n)

    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)

    oracle_note = ("Oracle: **human labels** (perfect strong LLM, D-20). " if label_oracle
                   else "Oracle: the collected strong-LLM answers. ")
    md = [f"# Report tables: `{res_dir.name}`\n",
          oracle_note +
          f"Generated by `scripts/make_report_figs.py` from `{path.as_posix()}`. "
          "Means use a t-interval over filters (seeds averaged within each filter); "
          "met rates use Clopper-Pearson. `calls_rel` = all strong-LLM calls "
          "(routed + threshold labels + calib labels) / oracle-all on eval.\n",
          f"## Q1: strong-LLM calls needed to meet the target (met rate >= {args.min_met:g})\n",
          "Cheapest setup per scorer and target over every selector, label budget, "
          "cheap_only and oracle_all. `calls_rel` 1.0 = oracle-all; `none` = no setup met "
          "the target. Picked on the reported results: a summary, not a tuned method.\n",
          T.to_markdown(cat[CAT_COLS]),
          "\n## Q1: strong-LLM calls skipped\n", T.to_markdown(q1[Q1_COLS]),
          f"\n## Q1 paired: difference vs `{ref}` (same filter, target, n, seed)\n",
          T.to_markdown(q1p[PAIRED_COLS] if not q1p.empty else q1p),
          "\n## Q2: fixed thresholds without per-query tuning\n", T.to_markdown(q2[Q2_COLS]),
          "\n## Label efficiency (sample / adaptive vs n)\n", T.to_markdown(le[LE_COLS])]
    if "ablation" in tables:
        md += ["\n## Perfect-oracle ablation (real oracle vs human labels as oracle)\n",
               T.to_markdown(tables["ablation"])]
    if "cost" in tables:
        md += ["\n## Dollars and runtime per query (cheap scorer + strong LLM)\n",
               T.to_markdown(cost[[c for c in COST_COLS if c in cost]])]
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")

    # the frontier is a table too: write it whether or not figures are drawn
    frontier = None
    if not args.no_frontier:
        frames = load_scores(cfg, cfg.filters or None)
        if cfg.oracle_mode == "human_labels":
            frames = {f: d.assign(oracle=d["label"].astype(bool)) for f, d in frames.items()}
        frontier = T.frontier_table(frames, scorers)
        frontier.to_csv(out / "frontier.csv", index=False)

    figs = []
    if not args.no_plots:
        from semroute.analysis import plots

        targets = res[["target_p", "target_r"]].drop_duplicates().itertuples(index=False)
        for p, r in targets:
            tag = _tag(p, r)
            if frontier is not None:
                pts = T.operating_points(res, (p, r))
                figs.append(plots.frontier_plot(
                    frontier, pts, f"{res_dir.name}: cost vs quality, target P={p:g} R={r:g}",
                    out / f"frontier_{tag}.png"))
            if not le.empty:
                figs.append(plots.label_efficiency_plot(
                    le, (p, r), f"{res_dir.name}: label efficiency, target P={p:g} R={r:g}",
                    out / f"label_efficiency_{tag}.png"))

    with pd.option_context("display.width", 200, "display.max_rows", 60):
        print(q1[["scorer", "selector", "target_p", "target_r", "n", "saved_frac",
                  "met_rate"]].round(3).to_string(index=False))
    print(f"\n{len(tables)} tables + {len(figs)} figures -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
