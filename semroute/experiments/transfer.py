"""Q3 category transfer (T5.2): fit global thresholds on one category's filters, test on
another category's filters.

For every scorer x target x (source category, test filter):
  * thresholds = `select_fixed_global` on the *thresh* splits of the source-category filters,
    always excluding the test filter itself (so source == test category is leave-one-out
    within the category, and source "all" reproduces the runner's `fixed_global`);
  * metrics = routing the test filter's *eval* split, as in `runner.run_grid`.

Rows have the same columns as routing_results.parquet, with selector "transfer" plus
`source` and `test_category`. Categories come from `semroute.data.sembench.FILTERS`
(factual = medical, subjective = movie). Caveat: category is confounded with dataset.
"""

from __future__ import annotations

import pandas as pd

from semroute.config import ExperimentCfg
from semroute.routing.router import route
from semroute.routing.selectors import select_fixed_global


def filter_category(fid: str) -> str:
    from semroute.data.sembench import FILTERS

    return FILTERS[fid].category if fid in FILTERS else "unknown"


def run_transfer(frames: dict[str, pd.DataFrame], cfg: ExperimentCfg,
                 sources: list[str] | None = None) -> pd.DataFrame:
    from semroute.experiments.runner import _logit_grid, _row, _z, base_of

    if cfg.oracle_mode == "human_labels":
        frames = {f: d.assign(oracle=d["label"].astype(bool)) for f, d in frames.items()}
    cat = {fid: filter_category(fid) for fid in frames}
    if sources is None:
        sources = sorted(set(cat.values())) + ["all"]
    grid = _logit_grid(cfg.global_grid_step)

    rows = []
    for scorer in cfg.scorers:
        thresh = {}
        for fid, df in frames.items():
            th = df[df["split"] == "thresh"]
            thresh[fid] = (_z(th, scorer), th["oracle"].astype(bool).to_numpy())
        for target in cfg.targets:
            for src in sources:
                for fid, df in frames.items():
                    train = [thresh[g] for g in frames
                             if g != fid and (src == "all" or cat[g] == src)]
                    if not train:
                        continue
                    sel = select_fixed_global(train, target.precision, target.recall, grid=grid)
                    ev = df[df["split"] == "eval"]
                    s_ev = _z(ev, scorer)
                    n_calib = int((df["split"] == "calib").sum()) if scorer != base_of(scorer) else 0
                    r = _row(fid, scorer, "transfer", target, 0, 0,
                             route(s_ev, ev["oracle"].astype(bool).to_numpy(), sel.thresholds),
                             ev, s_ev, sel, n_calib, cfg)
                    r.update(source=src, test_category=cat[fid], train_filters=len(train))
                    rows.append(r)
    return pd.DataFrame(rows)
