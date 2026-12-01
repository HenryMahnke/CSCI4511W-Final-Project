"""Statistics and plots for the CSVs that run_many writes (columns: seed,score,max_tile).

    uv run python plot_results.py results/*.csv
    uv run python plot_results.py results/*.csv --out plots

Each CSV is one strategy, named after its file (results/empty_mono_d4.csv -> empty_mono_d4).
Prints a summary table, and writes into --out (default: plots/):
  summary.csv  the same table
  reach.png    % of games reaching each tile, one line per strategy
  scores.png   score distribution per strategy (box plot)
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray

# fixed categorical order: a strategy keeps its color in every chart. Validated for color-vision deficiency;
# several are below 3:1 contrast on white, so every line also gets a marker, a label and the table.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load(path: Path) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} has no games")
    return np.array([int(r["score"]) for r in rows]), np.array([int(r["max_tile"]) for r in rows])


def style(ax: Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csvs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("plots"))
    args = p.parse_args()
    if len(args.csvs) > len(COLORS):
        # more lines than distinguishable colors; compare in smaller groups instead
        raise SystemExit(f"at most {len(COLORS)} strategies per plot, got {len(args.csvs)}")
    args.out.mkdir(parents=True, exist_ok=True)

    data = {path.stem: load(path) for path in args.csvs}
    biggest = max(t.max() for _, t in data.values())
    tiles = [2**k for k in range(8, int(math.log2(biggest)) + 1)]  # 256 .. biggest tile seen

    # --- summary table ---
    header = ["strategy", "games", "mean", "95% CI ±", "std", "median", "min", "max"] + [f"≥{t}" for t in tiles]
    table: list[list[object]] = []
    for name, (scores, max_tiles) in data.items():
        n = len(scores)
        std = scores.std(ddof=1) if n > 1 else 0.0
        row: list[object] = [name, n, f"{scores.mean():.0f}", f"{1.96 * std / math.sqrt(n):.0f}", f"{std:.0f}",
               f"{np.median(scores):.0f}", scores.min(), scores.max()]
        row += [f"{100 * (max_tiles >= t).mean():.1f}%" for t in tiles]
        table.append(row)
    with open(args.out / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *table])
    widths = [max(len(str(r[i])) for r in [header, *table]) for i in range(len(header))]
    for r in [header, *table]:
        print("  ".join(str(c).rjust(w) for c, w in zip(r, widths)))

    # --- % of games reaching each tile ---
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    style(ax)
    x = np.arange(len(tiles))
    for i, (name, (_, max_tiles)) in enumerate(data.items()):
        y = [100 * (max_tiles >= t).mean() for t in tiles]
        ax.plot(x, y, color=COLORS[i], linewidth=2, marker=MARKERS[i], markersize=6,
                markeredgecolor="white", markeredgewidth=1, label=name, zorder=3)
    # no end-of-line labels: the lines all meet near 0% at the top tile, so labels pile up; legend + markers name them
    ax.set_xticks(x, [str(t) for t in tiles])
    ax.set_ylim(0, 102)
    ax.set_xlabel("tile", color=INK_2)
    ax.set_ylabel("% of games reaching tile", color=INK_2)
    ax.set_title("Share of games reaching each tile", color=INK, loc="left", fontsize=11)
    if len(data) >= 2:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(args.out / "reach.png")

    # --- score distribution ---
    names = list(data)
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(names) + 1.4), dpi=150)
    style(ax)
    ax.grid(False, axis="y")
    box = ax.boxplot([data[n][0] for n in names], orientation="horizontal", widths=0.5, patch_artist=True,
                     showfliers=True, medianprops={"color": INK, "linewidth": 1.5},
                     whiskerprops={"color": INK_2}, capprops={"color": INK_2},
                     flierprops={"marker": ".", "markersize": 3, "markerfacecolor": INK_2, "markeredgecolor": "none"})
    for i, patch in enumerate(box["boxes"]):
        patch.set_facecolor(COLORS[i])
        patch.set_edgecolor("white")
    ax.set_yticks(range(1, len(names) + 1), names)
    ax.invert_yaxis()  # first CSV on top, same order as the table
    ax.set_xlabel("final score", color=INK_2)
    ax.set_title("Final score per game (box = middle 50%, line = median)", color=INK, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out / "scores.png")
    print(f"wrote {args.out}/summary.csv, reach.png, scores.png")


if __name__ == "__main__":
    main()
