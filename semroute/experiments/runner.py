"""Routing experiment grid (M3/M4): scorer x selector x target x sample size x seed x filter.

Runs fully offline on the score tables from collect_scores.py / calibrate.py:
thresholds are picked on each filter's *thresh* split and evaluated on its *eval*
split. Each result row records quality (vs human labels and vs the oracle), the
share of eval records routed to the strong LLM, and every label spent
(oracle_calls = their sum; oracle_usd prices them, see `oracle_cost`):

  n_routed            oracle calls on the eval split (the routed records)
  n_threshold_labels  oracle labels used to pick thresholds (sample / adaptive)
  n_calib_labels      labelled calib-split records used to fit a calibrator
                      (only for calibrated scorers, e.g. cheap_raw_temp)

Dollars and runtime (proposal 4.6): cheap_usd = cheap_calls x `cheap_cost` (eval records
plus the labelled records, all scored by the cheap scorer); total_usd = cheap_usd +
oracle_usd; latency_total_s = summed per-record latency of the cheap scorer on eval plus
the oracle on the routed records (a sequential estimate; label-time latency excluded).

Routing runs on the stored log-odds (logit_<scorer>), not on probabilities:
probabilities saturate to exactly 0.0/1.0 in float64 for |logit| > ~37, which ties
records and destroys the ranking that sample/adaptive selection relies on. Probability
thresholds (fixed_apriori, the fixed_global grid, the cheap-only cut) are mapped to
log-odds; reported lo/hi are converted back to probabilities.
"""

from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from semroute.config import ExperimentCfg, Target
from semroute.eval.metrics import meets, prf
from semroute.ledger import Pricing
from semroute.routing.baselines import cheap_only, oracle_all, random_routing
from semroute.routing.router import Routed, Thresholds, route
from semroute.routing.search import fixed_grid
from semroute.routing.selectors import (Selection, select_adaptive, select_fixed_apriori,
                                        select_fixed_global, select_sample)
from semroute.scorers.base import sigmoid, to_logit

CALIB_SUFFIXES = ("_temp", "_platt", "_iso")


def _logit_value(p: float) -> float:
    return p if np.isinf(p) else float(to_logit(p))


def _to_logit_thresholds(th: Thresholds) -> Thresholds:
    return Thresholds(_logit_value(th.lo), _logit_value(th.hi))


def _logit_grid(step: float) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = fixed_grid(step)
    f = np.vectorize(_logit_value)
    return f(lo), f(hi)


def _z(df: pd.DataFrame, scorer: str) -> np.ndarray:
    col = f"logit_{scorer}"
    return df[col].to_numpy(dtype=float) if col in df else to_logit(df[f"score_{scorer}"].to_numpy())


def base_of(scorer: str) -> str:
    for suf in CALIB_SUFFIXES:
        if scorer.endswith(suf):
            return scorer[: -len(suf)]
    return scorer


def _rng(*parts) -> np.random.Generator:
    import hashlib

    h = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def oracle_cost(cfg: ExperimentCfg) -> tuple[float, str]:
    """(USD per strong-LLM call, basis), used to price routed and label calls offline.

    Order:
      1. an explicit `pricing[<oracle model>].per_call` in the config      -> "config"
      2. mock oracle                                                       -> 0, "none"
      3. `oracle_reference_price` x mean tokens of the real (non-cached)
         oracle calls in the ledger; for a $0 local oracle                 -> "modeled"
      4. mean cost of those ledger calls (a paid API oracle)               -> "measured"
      5. otherwise NaN                                                     -> "none"
    """
    model = cfg.oracle_model_id()
    per_call = cfg.pricing[model].per_call if model in cfg.pricing else 0.0
    ref = cfg.oracle_reference_price
    ref_t = (ref.input_per_m, ref.output_per_m, ref.per_call) if ref else None
    return _oracle_cpc(model, str(cfg.ledger_path), per_call, ref_t)


def oracle_cost_per_call(cfg: ExperimentCfg) -> float:
    return oracle_cost(cfg)[0]


@lru_cache(maxsize=16)
def _oracle_cpc(model: str, ledger_path: str, per_call: float,
                ref: tuple[float, float, float] | None = None) -> tuple[float, str]:
    if per_call > 0:
        return per_call, "config"
    if model.startswith("mock"):
        return 0.0, "none"
    path = Path(ledger_path)
    if not path.exists():
        return float("nan"), "none"
    import sqlite3

    with sqlite3.connect(path) as con:
        row = con.execute(
            "SELECT AVG(cost_usd), AVG(input_tokens), AVG(output_tokens), COUNT(*) FROM calls "
            "WHERE model = ? AND purpose = 'oracle_collect' AND cache_hit = 0", (model,)).fetchone()
    if not row or not row[3]:
        return float("nan"), "none"
    avg_cost, avg_in, avg_out, _ = row
    if ref is not None:
        return Pricing(*ref).cost(avg_in or 0, avg_out or 0), "modeled"
    return float(avg_cost), "measured"


def cheap_cost(cfg: ExperimentCfg, base: str) -> tuple[float, str]:
    """(USD per cheap-scorer call, basis) for base scorer `base`.

    Order:
      1. synthetic scorers                                                 -> 0, "none"
      2. an explicit `pricing[<model>].per_call`                           -> "config"
      3. a token price for the model (`pricing[<model>]`, e.g. Jev) x the mean
         tokens of its real (non-cached) scoring calls in the ledger       -> "measured"
      4. `cheap_reference_price` x those mean tokens; for the $0 local
         cheap model                                                       -> "modeled"
      5. a local model without a reference price                           -> 0, "none"
      6. a priced model with no ledger rows                                -> NaN, "none"
    """
    if base.startswith("synthetic_"):
        return 0.0, "none"
    model = cfg.cheap_model_id(base)
    price = cfg.pricing.get(model)
    if price is not None and price.per_call > 0:
        return price.per_call, "config"
    if price is not None:
        tok, basis = (price.input_per_m, price.output_per_m, 0.0), "measured"
    elif cfg.cheap_reference_price is not None and not base.startswith("jev_"):
        r = cfg.cheap_reference_price
        tok, basis = (r.input_per_m, r.output_per_m, r.per_call), "modeled"
        if r.per_call > 0:
            return r.per_call, basis
    elif base.startswith("jev_"):
        return float("nan"), "none"
    else:
        return 0.0, "none"
    path = Path(cfg.ledger_path)
    if not path.exists():
        return float("nan"), "none"
    # the ledger's mtime is part of the cache key, so new calls are never priced from stale rows
    cpc = _mean_tokens_cost(model, str(path), path.stat().st_mtime_ns, "score", tok)
    return (cpc, basis) if cpc == cpc else (float("nan"), "none")


@lru_cache(maxsize=32)
def _mean_tokens_cost(model: str, ledger_path: str, _mtime: int, purpose: str,
                      price: tuple[float, float, float]) -> float:
    """Pricing(*price) at the mean tokens of the model's real calls; NaN without rows."""
    path = Path(ledger_path)
    import sqlite3

    with sqlite3.connect(path) as con:
        row = con.execute(
            "SELECT AVG(input_tokens), AVG(output_tokens), COUNT(*) FROM calls "
            "WHERE model = ? AND purpose = ? AND cache_hit = 0", (model, purpose)).fetchone()
    if not row or not row[2]:
        return float("nan")
    return Pricing(*price).cost(row[0] or 0, row[1] or 0)


def _row(fid, scorer, selector, target: Target, n, seed, routed: Routed, ev: pd.DataFrame,
         scores_ev: np.ndarray, sel: Selection | None, n_calib: int, cfg: ExperimentCfg) -> dict:
    label = ev["label"].astype(bool).to_numpy()
    orc = ev["oracle"].astype(bool).to_numpy()
    m_lab, m_orc = prf(routed.pred, label), prf(routed.pred, orc)
    n_thr = sel.n_labels if sel else 0

    base = base_of(scorer)
    lat_cheap = ev[f"latency_{base}"].fillna(0).sum() if f"latency_{base}" in ev else np.nan
    lat_orc = ev.loc[routed.to_oracle, "latency_oracle"].fillna(0).sum() if "latency_oracle" in ev else np.nan

    orc_cpc, cost_basis = oracle_cost(cfg)
    cheap_cpc, cheap_basis = cheap_cost(cfg, base)
    oracle_calls = routed.n_oracle + n_thr + n_calib
    # the cheap scorer runs on every eval record plus the labelled threshold/calib records
    cheap_calls = len(ev) + n_thr + n_calib
    return {
        "filter": fid, "scorer": scorer, "selector": selector,
        "target_p": target.precision, "target_r": target.recall, "n": n, "seed": seed,
        "n_eval": len(ev), "pos_rate": float(label.mean()),
        "lo": float(sigmoid(sel.thresholds.lo)) if sel else np.nan,
        "hi": float(sigmoid(sel.thresholds.hi)) if sel else np.nan,
        "oracle_frac": routed.oracle_frac, "n_routed": routed.n_oracle,
        "n_threshold_labels": n_thr, "n_calib_labels": n_calib,
        "precision": m_lab["precision"], "recall": m_lab["recall"], "f1": m_lab["f1"],
        "met": meets(m_lab, target.precision, target.recall),
        "precision_vs_oracle": m_orc["precision"], "recall_vs_oracle": m_orc["recall"],
        "f1_vs_oracle": m_orc["f1"],
        "met_vs_oracle": meets(m_orc, target.precision, target.recall),
        "oracle_mode": cfg.oracle_mode,
        "oracle_calls": oracle_calls,
        "oracle_usd": oracle_calls * orc_cpc, "oracle_cost_basis": cost_basis,
        "cheap_calls": cheap_calls,
        "cheap_usd": cheap_calls * cheap_cpc, "cheap_cost_basis": cheap_basis,
        "total_usd": oracle_calls * orc_cpc + cheap_calls * cheap_cpc,
        "latency_cheap_s": lat_cheap, "latency_oracle_s": lat_orc,
        # oracle_all has no cheap scorer (NaN cheap latency): its total is the oracle time
        "latency_total_s": (float(np.nansum([lat_cheap, lat_orc]))
                            if not (np.isnan(lat_cheap) and np.isnan(lat_orc)) else np.nan),
    }


def run_grid(frames: dict[str, pd.DataFrame], cfg: ExperimentCfg, log=print) -> pd.DataFrame:
    rows: list[dict] = []
    seeds = range(cfg.n_seeds)
    t0 = time.perf_counter()

    for fid, df in frames.items():
        if "oracle" not in df:
            raise ValueError(f"{fid}: score table has no oracle column; rerun collect_scores.py")
    if cfg.oracle_mode == "human_labels":
        # perfect-oracle ablation: same cached scores, oracle answers := human labels
        frames = {fid: df.assign(oracle=df["label"].astype(bool)) for fid, df in frames.items()}

    for fid, df in frames.items():
        th_df = df[df["split"] == "thresh"]
        ev = df[df["split"] == "eval"]
        n_calib_split = int((df["split"] == "calib").sum())
        orc_th = th_df["oracle"].astype(bool).to_numpy()
        orc_ev = ev["oracle"].astype(bool).to_numpy()

        # ---- baselines independent of scorer ----
        dummy = np.zeros(len(ev))
        for target in cfg.targets:
            if "oracle_all" in cfg.baselines:
                rows.append(_row(fid, "-", "oracle_all", target, 0, 0, oracle_all(dummy, orc_ev),
                                 ev, dummy, None, 0, cfg))

        for scorer in cfg.scorers:
            col = f"score_{scorer}"
            if col not in df:
                raise ValueError(f"{fid}: no column {col}; run collect_scores.py / calibrate.py")
            # all routing below is on log-odds (see module docstring)
            s_th, s_ev = _z(th_df, scorer), _z(ev, scorer)
            cut = _logit_value(cfg.cheap_cut)
            n_calib = n_calib_split if scorer != base_of(scorer) else 0

            for target in cfg.targets:
                P, R = target.precision, target.recall

                if "cheap_only" in cfg.baselines:
                    rows.append(_row(fid, scorer, "cheap_only", target, 0, 0,
                                     cheap_only(s_ev, orc_ev, cut), ev, s_ev, None, n_calib, cfg))

                if "fixed_apriori" in cfg.selectors:
                    p_sel = select_fixed_apriori(P, R)
                    sel = Selection(_to_logit_thresholds(p_sel.thresholds), p_sel.n_labels, p_sel.info)
                    rows.append(_row(fid, scorer, "fixed_apriori", target, 0, 0,
                                     route(s_ev, orc_ev, sel.thresholds), ev, s_ev, sel, n_calib, cfg))

                if "fixed_global" in cfg.selectors:
                    train = [(_z(f[f["split"] == "thresh"], scorer),
                              f[f["split"] == "thresh"]["oracle"].astype(bool).to_numpy())
                             for g, f in frames.items() if g != fid]
                    sel = select_fixed_global(train, P, R, grid=_logit_grid(cfg.global_grid_step))
                    rows.append(_row(fid, scorer, "fixed_global", target, 0, 0,
                                     route(s_ev, orc_ev, sel.thresholds), ev, s_ev, sel, n_calib, cfg))

                for n in cfg.sample_sizes:
                    for seed in seeds:
                        for name in ("sample", "adaptive"):
                            if name not in cfg.selectors:
                                continue
                            # common random numbers: every scorer gets the same labelled
                            # sample for a given (filter, n, seed), so scorer comparisons
                            # are paired rather than confounded with sampling noise
                            rng = _rng(name, fid, n, seed)
                            if name == "sample":
                                sel = select_sample(s_th, orc_th, n, P, R, rng)
                            else:
                                sel = select_adaptive(s_th, orc_th, n, P, R, cfg.delta, rng,
                                                      cfg.adaptive_batch, cfg.adaptive_min_gain)
                            routed = route(s_ev, orc_ev, sel.thresholds)
                            rows.append(_row(fid, scorer, name, target, n, seed, routed, ev, s_ev,
                                             sel, n_calib, cfg))
                            if "random" in cfg.baselines:
                                rr = random_routing(s_ev, orc_ev, routed.oracle_frac,
                                                    _rng("random", name, fid, scorer, P, R, n, seed),
                                                    cut)
                                rows.append(_row(fid, scorer, f"random@{name}", target, n, seed, rr, ev,
                                                 s_ev, None, n_calib, cfg))
        log(f"  {fid:<22} done ({time.perf_counter() - t0:.1f}s)")
    return pd.DataFrame(rows)


def summarize_results(res: pd.DataFrame) -> pd.DataFrame:
    """Mean over filters and seeds per (scorer, selector, target, n)."""
    keys = ["scorer", "selector", "target_p", "target_r", "n"]
    agg = res.groupby(keys).agg(
        rows=("filter", "size"),
        oracle_frac=("oracle_frac", "mean"),
        met_rate=("met", "mean"),
        met_rate_vs_oracle=("met_vs_oracle", "mean"),
        precision=("precision", "mean"),
        recall=("recall", "mean"),
        f1=("f1", "mean"),
        threshold_labels=("n_threshold_labels", "mean"),
        calib_labels=("n_calib_labels", "mean"),
    ).reset_index()
    agg["saved_frac"] = 1.0 - agg["oracle_frac"]
    return agg.round(4)


def write_results(res: pd.DataFrame, cfg: ExperimentCfg) -> Path:
    suffix = "_labeloracle" if cfg.oracle_mode == "human_labels" else ""
    out = Path(cfg.results_dir) / f"{cfg.name}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out / "routing_results.parquet", index=False)
    summarize_results(res).to_csv(out / "routing_summary.csv", index=False)
    return out
