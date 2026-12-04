"""Fit calibrators on the calib split and measure calibration on the eval split (M2).

For every filter and every base scorer in `cfg.calibration.bases`, fit each
method on that filter's calib split, then add  score_<base>_<method>  for *all*
rows (so thresh/eval can use it). This is per-query calibration: it spends
labelled calib-split records on every new filter, which is the tuning cost the
proposal expects Jev to avoid (charged as "calibration_label" in M4).

Metrics are reported on the eval split only, and against both human labels
and the oracle (agreement with the strong LLM is not the same as correctness).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from semroute.calibration.fit import make_calibrator
from semroute.calibration.metrics import reliability_table, summarize
from semroute.config import ExperimentCfg
from semroute.scorers.base import sigmoid, to_logit


def score_columns(df: pd.DataFrame) -> list[str]:
    return [c.removeprefix("score_") for c in df.columns if c.startswith("score_")]


def calibrate_frame(df: pd.DataFrame, cfg: ExperimentCfg) -> tuple[pd.DataFrame, list[dict]]:
    df = df.copy()
    calib = df["split"] == "calib"
    fitted = []
    for base in cfg.calibration.bases:
        col = f"score_{base}"
        if col not in df:
            continue
        # fit and transform on stored log-odds when available (no float saturation)
        zcol = f"logit_{base}"
        z_all = df[zcol].to_numpy() if zcol in df else to_logit(df[col].to_numpy())
        y = df.loc[calib, "label"].astype(float).to_numpy()
        for method in cfg.calibration.methods:
            cal = make_calibrator(method).fit_logit(z_all[calib.to_numpy()], y)
            name = f"{base}_{method}"
            z_new = cal.transform_logit(z_all)
            df[f"logit_{name}"] = z_new
            df[f"score_{name}"] = sigmoid(z_new)
            fitted.append({"scorer": name, "base": base, "method": method,
                           "n_calib": int(calib.sum()), **cal.params()})
    return df, fitted


def calibration_metrics(df: pd.DataFrame, filter_id: str, n_bins: int) -> list[dict]:
    ev = df[df["split"] == "eval"]
    rows = []
    for name in score_columns(df):
        s = ev[f"score_{name}"].to_numpy()
        for target in ("label", "oracle"):
            if target not in ev or ev[target].isna().any():
                continue
            rows.append({"filter": filter_id, "scorer": name, "vs": target,
                         **summarize(s, ev[target].astype(float).to_numpy(), n_bins)})
    return rows


def run_calibration(frames: dict[str, pd.DataFrame], cfg: ExperimentCfg, out_dir: Path,
                    plots: bool = True) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = cfg.calibration.ece_bins
    new_frames, metric_rows, fit_rows = {}, [], []
    for fid, df in frames.items():
        cdf, fitted = calibrate_frame(df, cfg)
        new_frames[fid] = cdf
        fit_rows += [{"filter": fid, **f} for f in fitted]
        metric_rows += calibration_metrics(cdf, fid, nb)

    metrics = pd.DataFrame(metric_rows)
    fits = pd.DataFrame(fit_rows)

    # pooled across filters (eval split, vs human labels)
    pooled = []
    all_eval = pd.concat([f[f["split"] == "eval"] for f in new_frames.values()], ignore_index=True)
    names = score_columns(all_eval)
    for name in names:
        pooled.append({"filter": "ALL", "scorer": name, "vs": "label",
                       **summarize(all_eval[f"score_{name}"], all_eval["label"].astype(float), nb)})
    metrics = pd.concat([metrics, pd.DataFrame(pooled)], ignore_index=True)

    metrics.to_csv(out_dir / "calibration_summary.csv", index=False)
    fits.to_csv(out_dir / "calibration_fits.csv", index=False)

    if plots:
        from semroute.analysis.plots import reliability_grid

        y = all_eval["label"].astype(float).to_numpy()
        reliability_grid({n: reliability_table(all_eval[f"score_{n}"], y, nb) for n in names},
                         f"{cfg.name}: all filters (eval split)", out_dir / "reliability" / "ALL.png")
        for fid, df in new_frames.items():
            ev = df[df["split"] == "eval"]
            yv = ev["label"].astype(float).to_numpy()
            reliability_grid({n: reliability_table(ev[f"score_{n}"], yv, nb) for n in names},
                             f"{cfg.name}: {fid} (eval split)", out_dir / "reliability" / f"{fid}.png")
    return new_frames, metrics, fits


def headline_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Pooled + mean-over-filters ECE/Brier per scorer, vs human labels."""
    m = metrics[metrics["vs"] == "label"]
    pooled = m[m["filter"] == "ALL"].set_index("scorer")[["ece", "brier", "acc@0.5"]]
    per = m[m["filter"] != "ALL"].groupby("scorer")[["ece", "brier"]].mean()
    per.columns = ["ece_mean_over_filters", "brier_mean_over_filters"]
    return pooled.join(per).sort_values("ece").round(4)


__all__ = ["run_calibration", "headline_table", "calibrate_frame", "score_columns"]
