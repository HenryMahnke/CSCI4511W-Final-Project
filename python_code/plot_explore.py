# This file was written by Claude Opus 5.5
"""Exploratory layouts for all strategies × depths; unfinished cells are left blank."""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent.parent)  # data paths below are relative to the project root

import numpy as np
from final_report import load, plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

out = Path("plots/paper/explore")
out.mkdir(parents=True, exist_ok=True)
groups = load(Path("results/paper"))
finalists = {
    "macro_d4": "Macroxue (D4 fit)",
    "macro_d2": "Macroxue (D2 fit)",
    "eval_macroxue": "Macroxue (original)",
    "eval_xiao_moravek": "Xiao & Morávek",
    "eval_tuned": "Tuned weights",
    "eval_empty_mono": "Empty + monotonicity",
    "eval_mono_penalty": "Monotonicity penalty",
    "eval_empty_tiles": "Empty cells",
}
primitives = {
    "eval_empty_edge": "Empty + edge",
    "eval_snake": "Snake",
    "eval_monotonicity": "Monotonicity",
    "eval_greedy": "Greedy (score)",
    "eval_uniformity": "Uniformity",
    "eval_none": "None (search only)",
}
labels = finalists | primitives
seeds = set(range(100001, 100051))
depths = range(1, 9)
done = {(d, n) for d in depths for n in labels if set(groups.get((d, n), {})) == seeds}
tiles = [1 << r for r in range(8, 16)]  # 256 .. 32768

ink, teal = "#162e43", "#00766b"
cmap = LinearSegmentedColormap.from_list("reach", ["#f1f6f8", "#83cdc3", "#006862", "#12324a"])
cmap.set_bad("white")
plt.rcParams.update({"font.size": 8, "text.color": ink, "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.major.size": 0, "ytick.major.size": 0})


def stat(d, name, f):
    if (d, name) not in done:
        return np.nan
    return f(np.array([groups[d, name][s][:2] for s in sorted(seeds)]).T)


def reach(d, name):
    return [stat(d, name, lambda st: 100 * np.mean(st[1] >= t)) for t in tiles]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=320, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def annotate(ax, m, fmt, light=48, vmax=None):
    for (i, j), v in np.ndenumerate(m):
        if np.isnan(v):
            ax.text(j, i, "·", ha="center", va="center", color="#b8c4cc", fontsize=6)
        elif 0 < v < 100:  # 0 and 100 read from the colour alone; labelling them crowds the strip
            dark = (v / vmax if vmax else v) >= light
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=5.2,
                    color="white" if dark else ink)


def strategy_axis(ax):
    ax.set_yticks(range(len(labels)), labels.values())
    ax.axhline(len(finalists) - .5, color="white", lw=3)  # finalists above, primitives below


def blocks(name, outer, inner, cell, outer_title, inner_ticks, caption):
    """One horizontal strip of heatmaps: one block per `outer`, `inner` columns inside each."""
    fig, axes = plt.subplots(1, len(outer), figsize=(.17 * len(outer) * len(inner) + 1.4, 3.3),
                             sharey=True, gridspec_kw={"wspace": .06})
    for k, (o, ax) in enumerate(zip(outer, axes)):
        m = np.array([[cell(o, i, n) for i in inner] for n in labels])
        ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=0, vmax=100, aspect="auto")
        annotate(ax, m, lambda v: f"{v:.0f}")
        ax.set_title(outer_title(o), fontsize=8, weight="bold")
        ax.set_xticks(range(len(inner)), inner_ticks, fontsize=5.5,
                      rotation=90 if max(map(len, inner_ticks)) > 2 else 0)
        strategy_axis(ax)
    fig.text(.5, -.04, caption, ha="center")
    save(fig, name)


# Option A: depth blocks side by side, tile thresholds inside each block.
blocks("reach_by_depth", list(depths), tiles, lambda d, t, n: reach(d, n)[tiles.index(t)],
       lambda d: f"D{d}", [f"{t // 1024}k" if t >= 1024 else str(t) for t in tiles],
       "Games reaching at least the tile (%), grouped by search depth; unlabelled cells are 0 or 100")

# Option B: tile blocks side by side, depths 1..8 inside each block (depth trend reads left to right).
blocks("reach_by_tile", tiles[1:], list(depths), lambda t, d, n: reach(d, n)[tiles.index(t)],
       lambda t: f"≥{t // 1024}k" if t >= 1024 else f"≥{t}", [str(d) for d in depths],
       "Games reaching at least the tile (%); columns inside each block are depths 1–8; unlabelled cells are 0 or 100")

# Option C: one compact strategy × depth grid of mean score (log colour), the whole sweep in 104 cells.
m = np.array([[stat(d, n, lambda st: st[0].mean()) for d in depths] for n in labels])
fig, ax = plt.subplots(figsize=(4.2, 3.4))
ax.imshow(np.ma.masked_invalid(m), cmap=cmap, norm=LogNorm(np.nanmin(m), np.nanmax(m)), aspect="auto")
logm = np.log(m / np.nanmin(m)) / np.log(np.nanmax(m) / np.nanmin(m))
for (i, j), v in np.ndenumerate(m):
    ax.text(j, i, "·" if np.isnan(v) else f"{v / 1000:.0f}k" if v >= 1e4 else f"{v / 1000:.1f}k",
            ha="center", va="center", fontsize=5.5,
            color="#b8c4cc" if np.isnan(v) else "white" if logm[i, j] > .5 else ink)
ax.set_xticks(range(8), [f"D{d}" for d in depths])
ax.xaxis.tick_top()
strategy_axis(ax)
ax.set_xlabel("Mean score over 50 matched games (log colour scale)")
save(fig, "score_grid")

print(f"{len(done)}/{len(depths) * len(labels)} cells complete; wrote {out}")
