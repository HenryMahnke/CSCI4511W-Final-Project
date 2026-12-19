# This file was written by Claude Opus 5.5

"""Regenerate paper figures from the matched games and D4 training journal."""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent.parent)  # data paths below are relative to the project root

import numpy as np
from plot_options import render
from final_report import load, interval, plt, write
from matplotlib.colors import LinearSegmentedColormap

out = Path("plots/paper")
out.mkdir(parents=True, exist_ok=True)
groups = load(Path("results/paper"))
labels = {
    "macro_d4": "Macroxue (D4 fit)",
    "macro_d2": "Macroxue (D2 fit)",
    "eval_macroxue": "Macroxue (original)",
    "eval_xiao_moravek": "Xiao & Morávek",
    "eval_tuned": "Tuned weights",
    "eval_empty_mono": "Empty + monotonicity",
    "eval_mono_penalty": "Monotonicity penalty",
    "eval_empty_tiles": "Empty cells",
}
# compared with original Macroxue, seed by seed, in paired.csv
fits = ("macro_d2", "macro_d4", "eval_xiao_moravek")
# single-feature baselines: only in the all-evaluator table and overview, not the figures
baselines = {
    "eval_snake": "Snake",
    "eval_empty_edge": "Empty + edge",
    "eval_greedy": "Greedy (score)",
    "eval_monotonicity": "Monotonicity",
    "eval_uniformity": "Uniformity",
    "eval_none": "None (search only)",
}
seeds = range(100001, 100051)
last = 0
for d in range(1, 9):
    if not all(set(groups.get((d, name), {})) == set(seeds) for name in labels):
        break
    last = d
if last < 3:
    raise SystemExit("Waiting for complete depths 1–3")
depths = range(1, last + 1)
print(f"Plotting complete depths 1–{last} ({last * len(seeds) * len(labels)} games)")
highest_tile = max(int(game[1]) for d in depths for name in labels
                   for game in groups[d, name].values())
tiles = [1 << rank for rank in range(9, highest_tile.bit_length())]
ink, teal, orange = "#162e43", "#00766b", "#b44b13"
plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.major.size": 0, "ytick.major.size": 0})
scores = {}
rates = {}
# se: standard error of the mean; se_diff_vs_X: standard error of the seed-paired difference with X
table = [["depth", "strategy", "games", "mean", "se", "ci_low", "ci_high",
          *[f"pct_ge_{t}" for t in tiles], *[f"se_diff_vs_{n}" for n in labels]]]
for d in depths:
    for name in labels:
        games = groups[d, name]
        score, tile = np.array([games[s][:2] for s in seeds]).T
        scores[d, name] = score
        rates[d, name] = [100 * np.mean(tile >= t) for t in tiles]


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


for d in depths:
    for name in labels:
        score = scores[d, name]
        table.append([d, name, len(score), score.mean(), se(score),
                      *interval(score, np.random.default_rng(4511)), *rates[d, name],
                      *[se(score - scores[d, other]) for other in labels]])
write(out, "summary", table)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=320, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def panels(width, height, gap, *, wide=False):
    cols = 2 if wide or last in (4, 7, 8) else 3
    rows = (last + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(width, height*rows),
                             sharey=True, squeeze=False)
    fig.subplots_adjust(left=.21, wspace=gap, hspace=.54,
                        bottom=.21/rows, top=1-.12/rows)
    for ax in list(axes.flat)[last:]:
        ax.remove()
    return fig, axes.flat


fig, axes = panels(7.4, 2.45, .09, wide=len(tiles) > 5)
cmap = LinearSegmentedColormap.from_list("reach", ["#f1f6f8", "#83cdc3", "#006862", "#12324a"])
for d, ax in zip(depths, axes):
    matrix = np.array([rates[d, name] for name in labels])
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_title(f"Depth {d}", fontsize=10, weight="bold")
    ax.set_xticks(range(len(tiles)), tiles, fontsize=7.2)
    ax.set_yticks(range(len(labels)), labels.values())
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=8,
                color="white" if value >= 48 else ink)
fig.text(.60, .005, "Games reaching at least the indicated tile (%)", ha="center")
save(fig, "tile_reach")

pairs = [["depth", "strategy", "mean_difference", "ci_low", "ci_high", "wins", "ties"]]
for fit in fits:
    for d in depths:
        diff = scores[d, fit] - scores[d, "eval_macroxue"]
        lo, hi = interval(diff, np.random.default_rng(4511))
        pairs.append([d, fit, diff.mean(), lo, hi, sum(diff > 0), sum(diff == 0)])
write(out, "paired", pairs)
render(out)

# Plain tables for the paper: every evaluator's mean score, and one Markdown overview of all the numbers.
everyone = labels | baselines
for d in depths:
    for name in baselines:
        if set(groups.get((d, name), {})) != set(seeds):
            raise SystemExit(f"Missing games for {name} at D{d}")
        scores[d, name] = np.array([groups[d, name][s][0] for s in seeds])
mean = {(d, n): scores[d, n].mean() for d in depths for n in everyone}
Path("paper_figures").mkdir(exist_ok=True)
write(Path("paper_figures"), "score_table",
      [["Evaluator", *[f"D{d}" for d in depths]],
       *[[label, *[f"{mean[d, n]:.0f}" for d in depths]] for n, label in everyone.items()]])

def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
                      *["| " + " | ".join(map(str, r)) + " |" for r in rows]])

best = {d: max(everyone, key=lambda n: mean[d, n]) for d in depths}
# Everything below covers all evaluators in results/paper, not just the eight in the figures.
games = {(d, n): np.array([groups[d, n][s] for s in seeds]).T for d in depths for n in everyone}
ci = {k: interval(g[0], np.random.default_rng(4511)) for k, g in games.items()}  # same rng as summary.csv
all_tiles = [1 << r for r in range(7, highest_tile.bit_length())]  # from 128: baselines stall below 512
paired = {}
for d in depths:
    base = games[d, "eval_macroxue"][0]
    for n in everyone:
        if n != "eval_macroxue":
            diff = games[d, n][0] - base
            paired[d, n] = (diff.mean(), *interval(diff, np.random.default_rng(4511)), int(sum(diff > 0)))
k = lambda v: f"{v / 1000:,.1f}k"
by_depth = lambda title, cell, names=everyone: md(
    ["Evaluator", *[f"D{d}" for d in depths]],
    [[label, *[cell(d, n) for d in depths]] for n, label in names.items()])
parts = [
    "# Results overview",
    f"Expectimax with chance-node probability cutoff 0.0001. Every evaluator played the same {len(seeds)} "
    f"game seeds ({seeds[0]}–{seeds[-1]}) at every search depth D1–D{last}, so comparisons are paired by seed "
    f"({len(everyone)} evaluators × {last} depths × {len(seeds)} games = {len(everyone) * last * len(seeds):,} games). "
    "Generated by python_code/plot_paper.py from results/paper/.",
    "Rows above Tuned weights are published evaluators (Macroxue with original or CMA-ES-refit parameters, "
    "and Xiao & Morávek's CMA-ES-weighted heuristic); the rest were built in this project, single-feature baselines last.",
    "## Mean score",
    "Bold: highest mean at that depth.",
    by_depth("mean", lambda d, n: f"**{mean[d, n]:,.0f}**" if best[d] == n else f"{mean[d, n]:,.0f}"),
    "## Mean score with 95% bootstrap interval",
    "Thousands of points. Percentile bootstrap, 10,000 resamples of the 50 games.",
    by_depth("ci", lambda d, n: f"{k(mean[d, n])} [{k(ci[d, n][0])}, {k(ci[d, n][1])}]"),
    "## Median score",
    by_depth("median", lambda d, n: f"{np.median(games[d, n][0]):,.0f}"),
    "## Best single game",
    "Highest score in the 50 games, with its largest tile.",
    by_depth("max", lambda d, n: (lambda i: f"{games[d, n][0][i]:,.0f} ({games[d, n][1][i]:,.0f})")(
        int(np.argmax(games[d, n][0])))),
    "## Games reaching each tile (%)",
    "Each game counts toward every tile it reached or passed.",
    *[f"### Depth {d}\n\n" + md(["Evaluator", *[f"≥{t:,}" for t in all_tiles]],
                                  [[label, *[f"{100 * np.mean(games[d, n][1] >= t):.0f}" for t in all_tiles]]
                                   for n, label in everyone.items()])
      for d in depths],
    "## Paired difference from original Macroxue",
    "Mean score difference over the same 50 seeds in thousands of points, with a 95% percentile bootstrap "
    "interval (10,000 resamples of seed pairs). An interval that excludes 0 is a clear difference.",
    by_depth("paired", lambda d, n: f"{paired[d, n][0] / 1000:+,.1f}k [{paired[d, n][1] / 1000:+,.1f}k, {paired[d, n][2] / 1000:+,.1f}k]",
             {n: l for n, l in everyone.items() if n != "eval_macroxue"}),
    "### Seeds where it beat original Macroxue (of 50)",
    by_depth("wins", lambda d, n: paired[d, n][3], {n: l for n, l in everyone.items() if n != "eval_macroxue"}),
    "## Moves per game",
    "Mean number of moves before the game ended.",
    by_depth("moves", lambda d, n: f"{games[d, n][2].mean():,.0f}"),
    "## Search cost",
    "Mean search time per move in milliseconds, and mean evaluator calls (leaves) per move. Times are wall-clock "
    "with 12 games in parallel, and runs were made at different times under different machine load, so leaves "
    "per move is the fairer comparison of search effort.",
    "### Milliseconds per move",
    by_depth("ms", lambda d, n: f"{games[d, n][4].sum() / games[d, n][2].sum():,.3f}"),
    "### Leaves per move",
    by_depth("leaves", lambda d, n: f"{games[d, n][3].sum() / games[d, n][2].sum():,.0f}"),
]
# The same numbers as one CSV, unformatted: one row per evaluator and depth.
rows = [["evaluator", "strategy", "depth", "games", "mean", "ci_low", "ci_high", "median", "best_score",
         "best_game_tile", *[f"pct_ge_{t}" for t in all_tiles], "diff_vs_macroxue", "diff_ci_low",
         "diff_ci_high", "wins_vs_macroxue", "moves_per_game", "ms_per_move", "leaves_per_move"]]
for n, label in everyone.items():
    for d in depths:
        score, tile, moves, leaves, ms = games[d, n]
        i = int(np.argmax(score))
        diff = paired.get((d, n), ("", "", "", ""))
        rows.append([label, n, d, len(score), round(mean[d, n], 2), round(ci[d, n][0], 2), round(ci[d, n][1], 2),
                     np.median(score), int(score[i]), int(tile[i]),
                     *[round(100 * np.mean(tile >= t), 1) for t in all_tiles],
                     *[round(v, 2) if v != "" else "" for v in diff[:3]], diff[3],
                     round(moves.mean(), 2), round(ms.sum() / moves.sum(), 4), round(leaves.sum() / moves.sum(), 1)])
write(Path("paper_figures"), "results_all", rows)
(Path("paper_figures") / "results_overview.md").write_text("\n\n".join(parts) + "\n")

# Workers finish out of order, so group games by generation and candidate bits.
journal = Path("results/paper/macro_d4.training")
if journal.exists():
    candidates = {}
    with journal.open() as log:
        next(log)
        for line in log:
            generation, candidate, seed, score = line.strip().split(",")
            games = candidates.setdefault(int(generation), {}).setdefault(candidate, {})
            if seed in games:
                raise ValueError(f"Duplicate training game in generation {generation}")
            games[seed] = int(score)
    if set(candidates) != set(range(40)) or any(
        len(pop) != 8 or any(len(games) != 50 for games in pop.values())
        for pop in candidates.values()
    ):
        raise ValueError("Expected 40 generations of 8 candidates with 50 games each")
    means = np.array([[np.mean(list(games.values())) for games in candidates[g].values()]
                      for g in range(40)])
    generations = np.arange(1, len(means) + 1)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.grid(axis="y", color="#dae3ea", linewidth=.7)
    ax.scatter(np.repeat(generations, means.shape[1]), means.ravel(),
               color="#96a6ae", alpha=.65, s=12, label="Candidate")
    ax.plot(generations, means.max(axis=1), color=orange, label="Best candidate")
    ax.plot(generations, means.mean(axis=1), color=teal, label="Generation mean")
    ax.set(xlabel="Generation", ylabel="Mean score over 50 games", xlim=(0, 41))
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    save(fig, "cmaes_d4")

# Collect just the figures the paper uses into one folder to upload to Overleaf with final_paper.tex.
import shutil
figures = Path("paper_figures")
figures.mkdir(exist_ok=True)
for name in ("score_table", "tile_reach", "cmaes_d4", "paired_intervals"):
    for ext in ("pdf", "png"):
        if (out / f"{name}.{ext}").exists():
            shutil.copy2(out / f"{name}.{ext}", figures)
