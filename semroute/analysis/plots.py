"""Plotting helpers. matplotlib is imported lazily (optional extra: `.[plots]`)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


_MARKERS = {"fixed_apriori": "s", "fixed_global": "D", "sample": "o", "adaptive": "^",
            "cheap_only": "x"}


def frontier_plot(frontier: pd.DataFrame, points: pd.DataFrame, title: str,
                  path: str | Path) -> Path:
    """T4.4: one panel per scorer. Line = reference frontier (best F1 at each oracle share,
    swept on eval, plots only); markers = each selector's mean operating point."""
    plt = _plt()
    scorers = list(dict.fromkeys(frontier["scorer"]))
    fig, axes = plt.subplots(1, max(len(scorers), 1), figsize=(3.4 * max(len(scorers), 1), 3.4),
                             squeeze=False, sharey=True)
    for ax, sc in zip(axes[0], scorers):
        fr = frontier[frontier["scorer"] == sc]
        ax.plot(fr["oracle_frac"], fr["f1"], color="0.35", lw=1.4, label="reference frontier")
        pts = points[points["scorer"] == sc]
        for i, (sel, g) in enumerate(pts.groupby("selector", sort=False)):
            g = g.sort_values("n")
            ax.plot(g["oracle_frac"], g["f1"], ls=":" if len(g) > 1 else "none",
                    marker=_MARKERS.get(sel, "."), color=f"C{i}", label=sel, ms=6)
        ax.set_title(sc, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_xlabel("share sent to strong LLM")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("F1 vs human labels")
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def label_efficiency_plot(t: pd.DataFrame, target: tuple[float, float], title: str,
                          path: str | Path) -> Path:
    """T4.3: saved_frac and met_rate against label budget n, for sample/adaptive."""
    plt = _plt()
    t = t[(t["target_p"] == target[0]) & (t["target_r"] == target[1])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.3))
    color = {sc: f"C{i % 10}" for i, sc in enumerate(dict.fromkeys(t["scorer"]))}
    for (sc, sel), g in t.groupby(["scorer", "selector"]):
        g = g.sort_values("n")
        kw = dict(marker=_MARKERS.get(sel, "."), ls="-" if sel == "adaptive" else "--",
                  color=color[sc], label=f"{sc} / {sel}")
        a1.plot(g["n"], g["calls_rel"], **kw)
        a2.plot(g["n"], g["met_rate"], **kw)
    a1.set_ylabel("strong-LLM calls / oracle-all\n(incl. threshold + calib labels)")
    a2.set_ylabel("met rate")
    a2.axhline(1.0, color="0.7", lw=0.8)
    for a in (a1, a2):
        a.set_xlabel("threshold labels n")
        a.grid(alpha=0.3)
    a2.set_ylim(-0.02, 1.05)
    a2.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def reliability_grid(tables: dict[str, pd.DataFrame], title: str, path: str | Path) -> Path:
    """One reliability panel per scorer. `tables[name]` comes from reliability_table()."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(tables)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.4), squeeze=False, sharey=True)
    for ax, (name, t) in zip(axes[0], tables.items()):
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color="0.6")
        if not t.empty:
            sizes = 15 + 185 * t["count"] / t["count"].max()
            ax.plot(t["mean_score"], t["frac_pos"], lw=1.2, color="C0")
            ax.scatter(t["mean_score"], t["frac_pos"], s=sizes, color="C0", alpha=0.7, zorder=3)
        ax.set_title(name, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("mean P(match)")
        ax.set_aspect("equal")
    axes[0][0].set_ylabel("observed match rate")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
