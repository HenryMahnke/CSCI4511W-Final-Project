# This file was written by Claude Opus 5.5

"""Render standalone paper alternatives from plot_paper.py's two summaries."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

root = Path(__file__).resolve().parent.parent / "plots/paper"
methods = ["macro_d2", "macro_d4", "eval_macroxue", "eval_xiao_moravek", "eval_tuned",
           "eval_empty_mono", "eval_mono_penalty", "eval_empty_tiles"]
labels = ["D2 fit", "D4 fit", "Original", "Xiao & Morávek", "Tuned weights",
          "Empty + monotonicity", "Monotonicity penalty", "Empty cells"]
rows = ["Macroxue, D2 fit", "Macroxue, D4 fit", "Macroxue, original", *labels[3:]]
PUBLISHED = 4  # rows above the rule: Macroxue variants and Xiao & Morávek
ink, teal, rust, blue = "#202933", "#006D65", "#A24320", "#445988"
rule = "#CDD4D6"
STYLE = {
    "font.family": "DejaVu Serif", "font.size": 8, "pdf.fonttype": 42,
    "text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
}
width = 6.65


def save(fig, name, out):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def matrix(data, depths, field):
    return np.array([[float(data[d, m][field]) for d in depths] for m in methods])


def read(name):
    with (root / name).open() as f:
        return {(int(r["depth"]), r["strategy"]): r for r in csv.DictReader(f)}


def score_trends(out, depths, means):
    # A. Keep both panels on the same scale. Line styles survive grayscale printing.
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.95), sharey=True)
    fig.subplots_adjust(left=.107, right=.98, top=.865, bottom=.185, wspace=.10)
    for ax, subset, title in zip(axes, (range(PUBLISHED), range(PUBLISHED, len(methods))),
                                 ("(a)  Published evaluators", "(b)  Other evaluators")):
        ax.set_title(title, loc="left", size=9, weight="bold", pad=8)
        for i, color, marker, style in zip(subset, [teal, rust, ink, blue],
                                           "os^D", ["-", "--", ":", "-."]):
            ax.plot(depths, means[i], lw=1.45, color=color, ls=style,
                    marker=marker, ms=4, mec=color, mfc="white", label=labels[i])
        ax.set_xticks(depths)
        ax.set_ylim(0, np.ceil(means.max()/50)*50)
        ax.grid(axis="y", color=rule, lw=.45)
        ax.legend(loc="upper left", frameon=False, fontsize=7.5, handlelength=2.4)
    axes[0].set_ylabel("Mean score (thousands)")
    fig.text(.54, .025, "Search depth", ha="center")
    save(fig, "score_trends", out)


def score_table(out, depths, means):
    # B. Typeset numeric cells with a common-scale sparkline for each row.
    n = len(rows)
    fig, ax = plt.subplots(figsize=(width, 2.15 * (n + 2.25) / 9.25))
    fig.subplots_adjust(left=.01, right=.99, top=.98, bottom=.02)
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(n - .35, -1.6))
    xs = np.linspace(.435, .988, len(depths))
    for y, lw in [(-1.53, 1), (-.57, .55), (PUBLISHED - .5, .4), (n - .45, 1)]:
        ax.axhline(y, color=ink if y != PUBLISHED - .5 else rule, lw=lw)
    ax.text(0, -1, "Evaluator", va="center", weight="bold")
    ax.text(.305, -1, "Trend", ha="center", va="center", weight="bold")
    for d, x in zip(depths, xs):
        ax.text(x, -1, f"D{d}", va="center", ha="right", weight="bold")
    for i, label in enumerate(rows):
        ax.text(0, i, label, va="center", fontsize=7.6)
        xx = np.linspace(.263, .348, len(depths))
        yy = i + .32 - .64 * means[i] / means.max()
        ax.plot(xx, yy, color=teal, lw=1)
        ax.plot(xx[-1], yy[-1], "o", ms=2.5, color=teal)
        for x, value, best in zip(xs, means[i], means.max(axis=0)):
            ax.text(x, i, f"{value*1000:,.0f}", ha="right", va="center",
                    weight="bold" if value == best else "normal",
                    color=teal if value == best else ink, fontsize=7.6)
    save(fig, "score_table", out)


def tile_thresholds(out, depths, data):
    # C. Hold thresholds fixed and read search depth from left to right.
    cmap = LinearSegmentedColormap.from_list("reach", ["#ffffff", "#c1ded7", "#418880", "#064c50"])
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.25), sharey=True)
    fig.subplots_adjust(left=.254, right=.995, top=.83, bottom=.20, wspace=.12)
    for ax, tile in zip(axes, [4096, 8192, 16384]):
        rates = matrix(data, depths, f"pct_ge_{tile}")
        ax.imshow(rates, vmin=0, vmax=100, aspect="auto", cmap=cmap, interpolation="nearest")
        ax.set_title(f"≥ {tile:,}", fontsize=9, weight="bold")
        ax.set_xticks(range(len(depths)), depths)
        ax.set_yticks(range(len(rows)), rows, fontsize=7.6)
        for (i, j), value in np.ndenumerate(rates):
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if value >= 64 else ink if value else "#64716F")
        ax.axhline(PUBLISHED - .5, color="white", lw=1.2)
    fig.text(.625, .02, "Search depth", ha="center")
    save(fig, "tile_thresholds", out)


def paired_intervals(out, depths, paired):
    # D. Paired estimates with a shared zero line and explicit interval endpoints.
    fig, axes = plt.subplots(1, 2, figsize=(width, 1.08 + .31*len(depths)), sharey=True)
    fig.subplots_adjust(left=.065, right=.79, bottom=.20, top=.85, wspace=1.02)
    limit = max(abs(float(r[k])) for r in paired.values() for k in ("ci_low", "ci_high"))
    limit = 10*np.ceil(limit/10000)
    for ax, m, color, marker in zip(axes, methods[:2], (teal, rust), ("o", "s")):
        ax.set_title(labels[methods.index(m)], fontsize=9, loc="left", weight="bold", pad=9)
        ax.text(1.02, 1.055, "Mean [95% CI]", transform=ax.transAxes, weight="bold", fontsize=7.5)
        ax.axvline(0, color=ink, lw=.75)
        ax.set_xlim(-limit, limit)
        ax.set_xticks([-limit, 0, limit])
        ax.set_yticks(depths, [f"D{d}" for d in depths])
        ax.tick_params(labelleft=True)
        ax.set_ylim(depths[-1]+.5, .5)
        for d in depths:
            r = paired[d, m]
            mid, lo, hi = [float(r[k])/1000 for k in ("mean_difference", "ci_low", "ci_high")]
            ax.axhline(d, color=rule, lw=.4, zorder=0)
            ax.plot([lo, hi], [d, d], lw=1.5, color=color)
            ax.plot(mid, d, marker, ms=4.5, color=color)
            value = f"{mid:+.1f}  [{lo:.1f}, {hi:.1f}]".replace("-", "−")
            ax.text(1.02, d, value, transform=ax.get_yaxis_transform(), va="center", size=7.4)
    fig.text(.5, .035, "Mean score difference from original Macroxue (thousands)", ha="center")
    save(fig, "paired_intervals", out)


def render(out, *, alternatives=False):
    """Use the same score table and paired intervals in the paper and preview."""
    out.mkdir(exist_ok=True)
    data, paired = read("summary.csv"), read("paired.csv")
    depths = np.array(sorted({d for d, _ in data}))
    if any(int(data[d, m]["games"]) != 50 for d in depths for m in methods):
        raise ValueError("Expected 50 games per cell")
    means = matrix(data, depths, "mean") / 1000
    with plt.rc_context(STYLE):
        score_table(out, depths, means)
        paired_intervals(out, depths, paired)
        if alternatives:
            score_trends(out, depths, means)
            tile_thresholds(out, depths, data)


if __name__ == "__main__":
    render(root / "options", alternatives=True)
