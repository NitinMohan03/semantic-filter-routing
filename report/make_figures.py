"""Build the figures for the final report from the cached results (no model calls).

Run from the repo root after `python scripts/reproduce.py configs/full16.yaml`:
    python report/make_figures.py
Writes PDF figures to report/figures/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "full16_labeloracle"
SCORES = ROOT / "data" / "scores" / "full16"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COL_W = 3.33  # ACM sigconf column width, inches
GREY, BLUE, ORANGE = "#9a9a9a", "#1f5fbf", "#c8742a"
NAMES = {"jev_prob": "Jev prob", "jev_conf": "Jev conf", "cheap_raw": "Qwen raw",
         "cheap_raw_temp": "Qwen calibrated"}
SCORERS = list(NAMES)
SELECTORS = ["fixed_apriori", "fixed_global", "sample", "adaptive"]

plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})


def routing(target=(0.9, 0.9)) -> pd.DataFrame:
    r = pd.read_parquet(RES / "routing_results.parquet")
    r = r[(r.target_p == target[0]) & (r.target_r == target[1])]
    oa = r[r.selector == "oracle_all"].groupby("filter")["oracle_calls"].mean()
    return r.assign(rel=r.oracle_calls / r["filter"].map(oa))


def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.0, 2.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")

    def stage(x, y, w, h, title):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    fc="#f4f4f4", ec="#bbbbbb", lw=0.6))
        ax.text(x + 0.8, y + h - 1.3, title, fontsize=7.5, fontweight="bold", va="top")

    def box(x, y, title, lines, main=False):
        w, h = 17.0, 8.6
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.6",
                                    fc="#e3ecf9" if main else "white",
                                    ec=BLUE if main else "#666666", lw=1.0 if main else 0.6))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=6.2, fontweight="bold")
        ax.text(x + w / 2, y + h - 4.0, "\n".join(lines), ha="center", va="top", fontsize=5.1,
                linespacing=1.25)
        return (x, y, w, h)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.7, color="#555555"))

    stage(0.5, 15.5, 99, 14, "1. Collect once (Kaggle GPU + Jev and Haiku APIs, $1.32 in total)")
    stage(0.5, 0.3, 99, 14, "2. Route offline (laptop, no model calls, offline guard)")
    y1, y2 = 16.5, 1.3
    b1 = box(1.5, y1, "Pinned data", ["SemBench, GoEmotions", "commit + SHA-256"])
    b2 = box(21.0, y1, "Loader", ["one shared prompt", "calib/thresh/eval split"])
    b3 = box(40.5, y1, "Models, once", ["Qwen 1.5B, Jev, Haiku", "pinned versions"])
    b4 = box(60.0, y1, "Cache + ledger", ["SQLite, key = sha256 of", "model, prompt, params"], main=True)
    b5 = box(79.5, y1, "Score tables", ["Parquet per filter", "score + log-odds"])
    c1 = box(79.5, y2, "Calibrate", ["calib split only", "temp / Platt / isotonic"])
    c2 = box(60.0, y2, "Routing grid", ["cut-offs on thresh", "metrics on eval"])
    c3 = box(40.5, y2, "Reports", ["Q1-Q4 tables", "both oracle modes"])
    c4 = box(21.0, y2, "reproduce --verify", ["delete, rebuild,", "compare every file"])
    for a, b in [(b1, b2), (b2, b3), (b3, b4), (b4, b5)]:
        arrow((a[0] + a[2] + 0.4, a[1] + a[3] / 2), (b[0] - 0.4, b[1] + b[3] / 2))
    arrow((b5[0] + b5[2] / 2, b5[1] - 0.4), (c1[0] + c1[2] / 2, c1[1] + c1[3] + 0.4))
    for a, b in [(c1, c2), (c2, c3), (c3, c4)]:
        arrow((a[0] - 0.4, a[1] + a[3] / 2), (b[0] + b[2] + 0.4, b[1] + b[3] / 2))
    fig.savefig(OUT / "architecture.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_q1() -> None:
    r = routing()
    r = r[r.selector.isin(["fixed_apriori", "fixed_global"]) |
          (r.selector.isin(["sample", "adaptive"]) & (r.n == 500))]
    g = r.groupby(["scorer", "selector"]).agg(calls=("rel", "mean"), met=("met", "mean"))
    fig, ax = plt.subplots(figsize=(COL_W, 2.55))
    ylabels, y = [], 0
    for s in SCORERS:
        for sel in SELECTORS:
            c, m = g.loc[(s, sel)]
            best = s == "jev_prob" and sel == "fixed_global"
            col = BLUE if best else GREY
            ax.plot([0, c], [y, y], color="#e2e2e2", lw=1.2, zorder=1)
            ax.scatter([c], [y], s=22, zorder=3, edgecolor=col, linewidth=1.0,
                       facecolor=col if m >= 0.9 else "white")
            ax.text(1.92, y, f"{c:.2f}", va="center", ha="right", fontsize=6.5,
                    fontweight="bold" if best else "normal")
            ax.text(2.16, y, f"{m:.0%}", va="center", ha="right", fontsize=6.5,
                    fontweight="bold" if best else "normal")
            ylabels.append(f"{NAMES[s]} · {sel}")
            y += 1
        y += 0.6
    ticks = [i + 0.6 * (i // 4) for i in range(16)]
    ax.set_yticks(ticks, ylabels, fontsize=6.3)
    ax.invert_yaxis()
    ax.axvline(1.0, color="#777777", ls=(0, (3, 3)), lw=0.7)
    ax.set_xlim(0, 2.18)
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.text(1.92, -1.2, "calls", ha="right", fontsize=6.5, fontweight="bold")
    ax.text(2.16, -1.2, "met", ha="right", fontsize=6.5, fontweight="bold")
    ax.set_xlabel("strong-LLM calls / oracle-all (labels included)")
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "q1_calls_vs_met.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_reliability() -> None:
    groups = {"SemBench movie (4)": "movie_", "SemBench medical (8)": "med_", "GoEmotions (4)": "emo_"}
    frames = {p.stem: pd.read_parquet(p) for p in sorted(SCORES.glob("*.parquet"))}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
    bins = np.linspace(0, 1, 11)
    style = {"jev_prob": (BLUE, "-", "o"), "cheap_raw": (GREY, "-", "s"),
             "cheap_raw_temp": (ORANGE, "--", "^")}
    for ax, (title, pre) in zip(axes, groups.items()):
        d = pd.concat([f for k, f in frames.items() if k.startswith(pre)])
        d = d[d.split == "eval"]
        for s, (col, ls, mk) in style.items():
            p, y = d[f"score_{s}"].to_numpy(), d["label"].astype(float).to_numpy()
            idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
            xs, ys = [], []
            for b in range(10):
                m = idx == b
                if m.sum() >= 20:
                    xs.append(p[m].mean())
                    ys.append(y[m].mean())
            ece = sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                      for b in range(10) if (idx == b).any())
            ax.plot(xs, ys, color=col, ls=ls, marker=mk, ms=3, lw=1.0,
                    label=f"{NAMES[s]} (ECE {ece:.2f})")
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.6)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("predicted P(match)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=5.8, frameon=False, loc="upper left")
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("observed match rate (eval)")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / "reliability.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_label_efficiency() -> None:
    r = routing()
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    style = {"jev_prob": BLUE, "cheap_raw": GREY}
    for s, col in style.items():
        for sel, ls, mk in [("sample", "-", "o"), ("adaptive", "--", "s")]:
            g = r[(r.scorer == s) & (r.selector == sel)].groupby("n").agg(
                calls=("rel", "mean"), met=("met", "mean"))
            ax.plot(g.index, g.calls, color=col, ls=ls, lw=1.0, label=f"{NAMES[s]}, {sel}")
            for n, row in g.iterrows():
                ax.scatter([n], [row.calls], s=16, marker=mk, edgecolor=col, linewidth=0.9,
                           facecolor=col if row.met >= 0.9 else "white", zorder=3)
        fg = r[(r.scorer == s) & (r.selector == "fixed_global")]
        ax.axhline(fg.rel.mean(), color=col, lw=0.6, ls=":")
    ax.axhline(1.0, color="#777777", lw=0.6, ls=(0, (3, 3)))
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 500], ["50", "100", "200", "500"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("labels drawn from the strong LLM (n)")
    ax.set_ylabel("calls / oracle-all")
    ax.legend(fontsize=5.8, frameon=False, ncol=2, loc="center left", bbox_to_anchor=(0.0, 0.62))
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.savefig(OUT / "label_efficiency.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture()
    fig_q1()
    fig_reliability()
    fig_label_efficiency()
    print("figures ->", OUT)
