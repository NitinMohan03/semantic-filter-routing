"""M4 report tables (Q1, Q2, label efficiency, perfect-oracle ablation) and the
cost-vs-quality reference frontier.

Inputs are the per-row results of `runner.run_grid` (routing_results.parquet), one row
per (filter, scorer, selector, target, n, seed). All functions are pure pandas/numpy.

Intervals:
  * means (saved_frac, f1, ...) use a t-interval over *filters*: seeds are averaged within
    a filter first, so the filter is the unit and seed-to-seed correlation inside a filter
    does not shrink the interval. With one filter the interval is NaN.
  * rates (met_rate) use a two-sided Clopper-Pearson interval over all rows. For the
    fixed selectors there is one row per filter, so this is exact; for sample/adaptive the
    rows within a filter share the eval split, so read it as approximate.
  * paired differences (Q1 "vs reference scorer") use the per-filter mean difference.
    Common random numbers (runner._rng) make every scorer see the same labelled samples,
    so the difference is paired by (filter, n, seed).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta, t as student_t

SELECTORS = ("fixed_apriori", "fixed_global", "sample", "adaptive")
FIXED = ("fixed_apriori", "fixed_global")
LABELLED = ("sample", "adaptive")
BASELINES = ("oracle_all", "cheap_only")
TARGET = ["target_p", "target_r"]


# --------------------------------------------------------------------------- intervals
def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided exact binomial interval for k successes in n trials."""
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def t_interval(x, alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean, lo, hi) of a t-interval; NaN bounds with fewer than 2 values."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(x.mean())
    if len(x) < 2:
        return m, float("nan"), float("nan")
    half = float(student_t.ppf(1 - alpha / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - half, m + half


def _with_saved(res: pd.DataFrame) -> pd.DataFrame:
    res = res.copy()
    res["saved_frac"] = 1.0 - res["oracle_frac"]
    # total strong-LLM cost relative to oracle-all on the eval split; includes the
    # threshold labels and (for calibrated scorers) the calib labels
    res["calls_rel"] = res["oracle_calls"] / res["n_eval"]
    return res


def _summarize(res: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per group: filter-clustered t-intervals for means, Clopper-Pearson for met rates."""
    res = _with_saved(res)
    per_filter = res.groupby(keys + ["filter"], dropna=False).agg(
        saved_frac=("saved_frac", "mean"), calls_rel=("calls_rel", "mean"),
        f1=("f1", "mean"), oracle_calls=("oracle_calls", "mean")).reset_index()

    pf_groups = dict(iter(per_filter.groupby(keys, dropna=False)))
    out = []
    for key, g in res.groupby(keys, dropna=False):
        pf = pf_groups[key]
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        row["filters"] = g["filter"].nunique()
        row["rows"] = len(g)
        for col in ("saved_frac", "calls_rel", "f1"):
            m, lo, hi = t_interval(pf[col])
            # few filters -> wide t-intervals; clip to the metric's range
            lo, hi = max(lo, 0.0), (min(hi, 1.0) if col != "calls_rel" else hi)
            row[col], row[f"{col}_lo"], row[f"{col}_hi"] = m, lo, hi
        row["oracle_calls"] = float(pf["oracle_calls"].mean())
        for met in ("met", "met_vs_oracle"):
            k, n = int(g[met].sum()), len(g)
            lo, hi = clopper_pearson(k, n)
            name = "met_rate" if met == "met" else "met_rate_vs_oracle"
            row[name], row[f"{name}_lo"], row[f"{name}_hi"] = k / n, lo, hi
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- tables
def q1_table(res: pd.DataFrame, n: int | None = None) -> pd.DataFrame:
    """Q1: strong-LLM calls skipped (saved_frac) per scorer x selector x target.

    For sample/adaptive one label budget is reported: `n`, or the largest in the results.
    Baselines (oracle_all, cheap_only) are included for scale.
    """
    keep = res["selector"].isin(SELECTORS + BASELINES)
    r = res[keep]
    if n is None:
        ns = r.loc[r["selector"].isin(LABELLED), "n"]
        n = int(ns.max()) if len(ns) else 0
    r = r[~r["selector"].isin(LABELLED) | (r["n"] == n)]
    t = _summarize(r, ["scorer", "selector"] + TARGET + ["n"])
    return _order(t)


def q1_paired(res: pd.DataFrame, ref_scorer: str, n: int | None = None) -> pd.DataFrame:
    """Q1 paired: saved_frac(scorer) - saved_frac(ref_scorer), same filter/target/n/seed.

    Only rows where the routed answer meets the same target are comparable on cost, so
    the met-rate difference is reported next to it.
    """
    r = res[res["selector"].isin(SELECTORS)]
    if n is None:
        ns = r.loc[r["selector"].isin(LABELLED), "n"]
        n = int(ns.max()) if len(ns) else 0
    r = _with_saved(r[~r["selector"].isin(LABELLED) | (r["n"] == n)])
    keys = ["filter", "selector"] + TARGET + ["n", "seed"]
    ref = (r[r["scorer"] == ref_scorer].set_index(keys)[["saved_frac", "met"]]
           .rename(columns={"saved_frac": "saved_frac_ref", "met": "met_ref"}))
    if ref.empty:
        raise ValueError(f"reference scorer {ref_scorer!r} not in results")
    out = []
    for scorer, g in r[r["scorer"] != ref_scorer].groupby("scorer"):
        j = g.set_index(keys)[["saved_frac", "met"]].join(ref, how="inner")
        j["d_saved"] = j["saved_frac"] - j["saved_frac_ref"]
        j["d_met"] = j["met"].astype(float) - j["met_ref"].astype(float)
        j = j.reset_index()
        for key, h in j.groupby(["selector"] + TARGET + ["n"]):
            pf = h.groupby("filter")[["d_saved", "d_met"]].mean()
            m, lo, hi = t_interval(pf["d_saved"])
            dm, dlo, dhi = t_interval(pf["d_met"])
            out.append({"scorer": scorer, "ref": ref_scorer,
                        **dict(zip(["selector"] + TARGET + ["n"], key)),
                        "filters": len(pf), "d_saved_frac": m, "d_saved_lo": lo, "d_saved_hi": hi,
                        "d_met_rate": dm, "d_met_lo": dlo, "d_met_hi": dhi})
    return _order(pd.DataFrame(out))


def q2_table(res: pd.DataFrame) -> pd.DataFrame:
    """Q2: does a fixed (untuned) threshold meet the target? fixed_apriori and fixed_global."""
    r = res[res["selector"].isin(FIXED)]
    t = _summarize(r, ["scorer", "selector"] + TARGET)
    return _order(t)


def label_efficiency(res: pd.DataFrame) -> pd.DataFrame:
    """T4.3: sample/adaptive against the label budget n (total calls include the labels)."""
    r = res[res["selector"].isin(LABELLED)]
    t = _summarize(r, ["scorer", "selector"] + TARGET + ["n"])
    return _order(t)


def ablation_table(res_model: pd.DataFrame, res_labels: pd.DataFrame,
                   n: int | None = None) -> pd.DataFrame:
    """T4.7: Q1 rows with the real oracle next to the perfect-oracle (human-label) rows."""
    a, b = q1_table(res_model, n), q1_table(res_labels, n)
    keys = ["scorer", "selector"] + TARGET + ["n"]
    cols = ["saved_frac", "met_rate", "f1"]
    j = a[keys + cols].merge(b[keys + cols], on=keys, how="outer",
                             suffixes=("_oracle", "_perfect"))
    j["met_gap"] = j["met_rate_perfect"] - j["met_rate_oracle"]
    return _order(j)


def cost_table(res: pd.DataFrame, n: int | None = None) -> pd.DataFrame:
    """Dollars and runtime per scorer x selector x target (proposal 4.6), per query.

    Means over filters (seeds averaged within a filter) with t-intervals:
      cheap_usd, oracle_usd, total_usd   per query (one filter run on its eval split)
      usd_per_1k                         total_usd per 1,000 eval records
      latency_total_s                    cheap scorer on eval + oracle on routed records
      runtime_rel                        latency_total_s / the oracle-all run's oracle time
    `*_cost_basis` says where each price came from (measured / modeled / config / none).
    Same label budget rule as `q1_table`.
    """
    need = {"cheap_usd", "oracle_usd", "total_usd", "latency_total_s"}
    if not need <= set(res.columns):
        return pd.DataFrame()
    keep = res["selector"].isin(SELECTORS + BASELINES)
    r = res[keep].copy()
    if n is None:
        ns = r.loc[r["selector"].isin(LABELLED), "n"]
        n = int(ns.max()) if len(ns) else 0
    r = r[~r["selector"].isin(LABELLED) | (r["n"] == n)]
    r["usd_per_1k"] = r["total_usd"] / r["n_eval"] * 1000
    ref = res[res["selector"] == "oracle_all"].groupby("filter")["latency_oracle_s"].mean()
    r["runtime_rel"] = r["latency_total_s"] / r["filter"].map(ref)
    keys = ["scorer", "selector"] + TARGET + ["n"]
    cols = ["cheap_usd", "oracle_usd", "total_usd", "usd_per_1k", "latency_total_s", "runtime_rel"]
    pf = r.groupby(keys + ["filter"], dropna=False)[cols].mean().reset_index()
    out = []
    for key, g in pf.groupby(keys, dropna=False):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row["filters"] = g["filter"].nunique()
        for c in cols:
            m, lo, hi = t_interval(g[c])
            row[c], row[f"{c}_lo"], row[f"{c}_hi"] = m, lo, hi
        out.append(row)
    t = pd.DataFrame(out)
    for b in ("cheap_cost_basis", "oracle_cost_basis"):
        if b in r:
            basis = r.groupby(keys, dropna=False)[b].agg(lambda x: "/".join(sorted(set(map(str, x)))))
            t = t.merge(basis.reset_index(), on=keys, how="left")
    return _order(t)


def calls_at_target(res: pd.DataFrame, min_met: float = 0.9) -> pd.DataFrame:
    """Q1 as "calls needed": per scorer x target, the cheapest setup that meets the target.

    Candidates are every selector at every label budget, cheap_only, and oracle_all (shared
    by all scorers). A candidate counts if its met rate (over filters x seeds) is at least
    `min_met`; the one with the fewest strong-LLM calls (`calls_rel`, labels included) wins.
    `selector` is "none" when no candidate meets the target (possible when the oracle
    itself misses it). `n_ok` / `n_cands` show how many setups met it.
    The pick is made on the same eval results it reports, so read it as a summary of the
    grid, not as a tuned method.
    """
    keys = ["scorer", "selector"] + TARGET + ["n"]
    r = res[res["selector"].isin(SELECTORS + BASELINES)]
    t = _summarize(r, keys)
    base = t[t["selector"] == "oracle_all"]
    cols = ["selector", "n", "calls_rel", "calls_rel_lo", "calls_rel_hi", "met_rate",
            "met_rate_lo", "met_rate_hi", "f1"]
    out = []
    for (scorer, p, rr), g in t[t["selector"] != "oracle_all"].groupby(["scorer"] + TARGET):
        g = pd.concat([g, base[(base["target_p"] == p) & (base["target_r"] == rr)]])
        ok = g[g["met_rate"] >= min_met]
        row = {"scorer": scorer, "target_p": p, "target_r": rr,
               "n_ok": len(ok), "n_cands": len(g)}
        if ok.empty:
            row.update({c: np.nan for c in cols}, selector="none")
        else:
            best = ok.loc[ok["calls_rel"].idxmin()]
            row.update({c: best[c] for c in cols})
        row["calls_saved"] = 1.0 - row["calls_rel"]
        out.append(row)
    first = ["scorer", "target_p", "target_r", "selector", "n", "calls_rel", "calls_saved"]
    t = pd.DataFrame(out)
    t = t[first + [c for c in t.columns if c not in first]]
    return t.sort_values(TARGET + ["calls_rel", "scorer"], na_position="last").reset_index(drop=True)


# --------------------------------------------------------------------------- M5 (Q3, Q4)
def filter_buckets(fid: str) -> dict[str, str]:
    """Category, selectivity and vagueness bucket of a filter, from its SemBench spec tags."""
    from semroute.data.sembench import FILTERS

    spec = FILTERS.get(fid)
    if spec is None:
        return {"category": "unknown", "selectivity": "unknown", "vagueness": "unknown"}
    return {"category": spec.category,
            "selectivity": "rare" if "rare" in spec.tags else "common",
            "vagueness": "vague" if "vague" in spec.tags else "crisp"}


def add_buckets(res: pd.DataFrame) -> pd.DataFrame:
    b = pd.DataFrame([{"filter": f, **filter_buckets(f)} for f in res["filter"].unique()])
    return res.merge(b, on="filter", how="left")


def lofo_table(res: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """T5.1 (Q3): `fixed_global` is leave-one-filter-out, so each row is a held-out filter.

    Returns (per held-out filter, summary per scorer x target x category incl. "all").
    """
    r = add_buckets(res[res["selector"] == "fixed_global"])
    r = _with_saved(r)
    per = r[["scorer", "filter", "category"] + TARGET + ["lo", "hi", "saved_frac", "f1", "met",
                                                       "met_vs_oracle"]]
    per = per.sort_values(TARGET + ["scorer", "category", "filter"]).reset_index(drop=True)
    summ = pd.concat([_summarize(r, ["scorer", "category"] + TARGET),
                      _summarize(r.assign(category="all"), ["scorer", "category"] + TARGET)])
    return per, summ.sort_values(TARGET + ["scorer", "category"]).reset_index(drop=True)


def transfer_matrix(tr: pd.DataFrame) -> pd.DataFrame:
    """T5.2: summary of `run_transfer` rows per scorer x target x source x test category."""
    if tr.empty:
        return tr
    t = _summarize(tr, ["scorer"] + TARGET + ["source", "test_category"])
    return t.sort_values(TARGET + ["scorer", "test_category", "source"]).reset_index(drop=True)


def failure_buckets(res: pd.DataFrame, n: int | None = None) -> pd.DataFrame:
    """T5.3 (Q4): met rate and savings per selectivity bucket (rare vs common) and
    vagueness bucket (vague vs crisp), per scorer x selector x target.
    sample/adaptive use one label budget (`n`, default the largest)."""
    r = res[res["selector"].isin(SELECTORS)]
    if n is None:
        ns = r.loc[r["selector"].isin(LABELLED), "n"]
        n = int(ns.max()) if len(ns) else 0
    r = add_buckets(r[~r["selector"].isin(LABELLED) | (r["n"] == n)])
    out = []
    for dim in ("selectivity", "vagueness"):
        t = _summarize(r.assign(bucket=r[dim]), ["scorer", "selector"] + TARGET + ["bucket"])
        out.append(t.assign(dimension=dim))
    t = pd.concat(out, ignore_index=True)
    first = ["dimension", "bucket", "scorer", "selector"] + TARGET
    t = t[first + [c for c in t.columns if c not in first]]
    sel_rank = {s: i for i, s in enumerate(SELECTORS)}
    return (t.assign(_s=t["selector"].map(sel_rank))
             .sort_values(["dimension"] + TARGET + ["_s", "scorer", "bucket"])
             .drop(columns="_s").reset_index(drop=True))


def _order(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    sel_rank = {s: i for i, s in enumerate(BASELINES + SELECTORS)}
    t = t.assign(_s=t["selector"].map(sel_rank).fillna(99))
    keys = [k for k in TARGET + ["_s", "scorer", "n"] if k in t]
    return t.sort_values(keys).drop(columns="_s").reset_index(drop=True)


# --------------------------------------------------------------------------- frontier
def reference_frontier(scores, label, oracle, max_cands: int = 200,
                       grid: np.ndarray | None = None) -> pd.DataFrame:
    """Best achievable F1 (vs `label`) at each oracle fraction, sweeping (lo, hi) on the
    given (eval) records. For plots only: it looks at eval labels, so no selector can use it.

    Routing semantics match `route()`: s >= hi accept, s <= lo reject, else take `oracle`.
    Returns columns oracle_frac (the grid) and f1 = max F1 with oracle share <= oracle_frac.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(label, dtype=bool)
    o = np.asarray(oracle, dtype=bool)
    order = np.argsort(s, kind="stable")
    s, y, o = s[order], y[order], o[order]
    n = len(s)
    if grid is None:
        grid = np.linspace(0.0, 1.0, 51)
    if n == 0:
        return pd.DataFrame({"oracle_frac": grid, "f1": np.nan})

    # realizable cut positions: boundaries between distinct score values
    cuts = np.concatenate([[0], np.flatnonzero(np.diff(s) > 0) + 1, [n]])
    if len(cuts) > max_cands:
        cuts = np.unique(cuts[np.linspace(0, len(cuts) - 1, max_cands).round().astype(int)])
    cum = lambda v: np.concatenate([[0], np.cumsum(v)])  # noqa: E731
    cY, cO, cOY = cum(y), cum(o), cum(o & y)
    n_pos = int(y.sum())

    klo, khi = np.meshgrid(cuts, cuts, indexing="ij")          # reject [0,klo), accept [khi,n)
    ok = klo <= khi
    tp = (n_pos - cY[khi]) + (cOY[khi] - cOY[klo])
    pred = (n - khi) + (cO[khi] - cO[klo])
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(pred + n_pos > 0, 2 * tp / (pred + n_pos), 1.0)
    frac = (khi - klo) / n
    f1, frac = f1[ok], frac[ok]

    best = np.full(len(grid), np.nan)
    for i, x in enumerate(grid):
        m = frac <= x + 1e-12
        best[i] = f1[m].max() if m.any() else np.nan
    return pd.DataFrame({"oracle_frac": grid, "f1": best})


def frontier_table(frames: dict[str, pd.DataFrame], scorers: list[str],
                   split: str = "eval") -> pd.DataFrame:
    """Mean reference frontier over filters, per scorer (routing on logit_<scorer>)."""
    from semroute.experiments.runner import _z

    rows = []
    for scorer in scorers:
        per = []
        for fid, df in frames.items():
            ev = df[df["split"] == split]
            if f"score_{scorer}" not in ev and f"logit_{scorer}" not in ev:
                continue
            fr = reference_frontier(_z(ev, scorer), ev["label"].astype(bool),
                                    ev["oracle"].astype(bool))
            per.append(fr.assign(filter=fid))
        if per:
            m = pd.concat(per).groupby("oracle_frac")["f1"].mean().reset_index()
            rows.append(m.assign(scorer=scorer, filters=len(per)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["oracle_frac", "f1", "scorer", "filters"])


def operating_points(res: pd.DataFrame, target: tuple[float, float]) -> pd.DataFrame:
    """Mean (oracle_frac, f1) per scorer x selector x n at one target, for the frontier plot."""
    r = res[(res["target_p"] == target[0]) & (res["target_r"] == target[1])
            & res["selector"].isin(SELECTORS + ("cheap_only",))]
    return r.groupby(["scorer", "selector", "n"]).agg(
        oracle_frac=("oracle_frac", "mean"), f1=("f1", "mean"),
        met_rate=("met", "mean")).reset_index()


# --------------------------------------------------------------------------- formatting
def to_markdown(t: pd.DataFrame, digits: int = 3) -> str:
    """Minimal GitHub-markdown table (no tabulate dependency)."""
    if t.empty:
        return "_(no rows)_\n"

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)

    cols = list(t.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines) + "\n"
