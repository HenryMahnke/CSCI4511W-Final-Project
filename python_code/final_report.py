"""Aggregate final_sweep game logs, including partially completed runs."""
import csv
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TILES = [2**i for i in range(9, 16)]
Z = 1.959964
RESAMPLES = 10_000


def interval(values, rng):
    if len(values) < 2:
        return np.nan, np.nan
    # Resample games, or within-seed differences for a paired contrast.
    means = np.concatenate([
        rng.choice(values, (250, len(values))).mean(axis=1)
        for _ in range(RESAMPLES // 250)
    ])
    return np.percentile(means, [2.5, 97.5])


def wilson(p, n):
    scale = 1 + Z**2 / n
    center = (p + Z**2 / (2*n)) / scale
    half = Z * np.sqrt(p*(1-p)/n + Z**2/(4*n*n)) / scale
    return max(0, center-half), min(1, center+half)


def write(out, name, rows):
    with (out / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def load(root):
    groups = {}
    cutoff = None
    for path in sorted(root.glob("d[1-8]/*.csv")):
        games = {}
        with path.open() as f:
            for row in csv.DictReader(f):
                seed = int(row["seed"])
                if cutoff is None:
                    cutoff = float(row["cutoff"])
                if (seed in games or float(row["cutoff"]) != cutoff or
                        row["strategy"] != path.stem or f'd{row["depth"]}' != path.parent.name):
                    raise ValueError(f"Inconsistent or duplicate row in {path}, seed {seed}")
                games[seed] = [float(row[k]) for k in
                               ("score", "max_tile", "moves", "leaves", "search_time_ms")]
        if games:
            groups[int(path.parent.name[1:]), path.stem] = games
    if not groups:
        raise SystemExit(f"No game records under {root}")
    return groups


def summarize(groups, out):
    scores = [["depth", "strategy", "games", "mean", "ci_low", "ci_high", "median", "sd", "min", "max"]]
    reach = [["depth", "strategy", "games", "tile", "percent", "ci_low", "ci_high"]]
    compute = [["depth", "strategy", "games", "moves_per_game", "leaves_per_move", "ms_per_move", "leaves_per_second"]]
    pairs = [["depth", "strategy_a", "strategy_b", "paired_games", "mean_a_minus_b", "ci_low", "ci_high"]]
    lines = defaultdict(list)
    distributions = defaultdict(dict)
    rates, transfer = {}, {}
    for (d, name), games in groups.items():
        n = len(games)
        score, tile, moves, leaves, ms = np.array([games[s] for s in sorted(games)]).T
        lo, hi = interval(score, np.random.default_rng(4511))
        scores.append([d, name, n, score.mean(), lo, hi, np.median(score),
                       score.std(ddof=1) if n > 1 else np.nan, score.min(), score.max()])
        rates[d, name] = []
        for t in TILES:
            p = np.mean(tile >= t)
            low, high = wilson(p, n)
            reach.append([d, name, n, t, 100*p, 100*low, 100*high])
            rates[d, name].append(100*p)
        cost, nodes = ms.sum()/moves.sum(), leaves.sum()/moves.sum()
        compute.append([d, name, n, moves.mean(), nodes, cost,
                        1000*leaves.sum()/ms.sum() if ms.sum() else np.nan])
        lines[name].append([d, score.mean(), lo, hi, cost, nodes])
        distributions[d][name] = score
    for d, strategies in distributions.items():
        for a, b in combinations(strategies, 2):
            ga, gb = groups[d, a], groups[d, b]
            seeds = sorted(ga.keys() & gb.keys())
            if not seeds:
                continue
            x, y = np.array([(ga[s][0], gb[s][0]) for s in seeds]).T
            delta = x-y
            pairs.append([d, a, b, len(seeds), delta.mean(), *interval(delta, np.random.default_rng(4511))])
            if a == "eval_macroxue" and b.startswith("macro_d") and x.mean():
                transfer[b, d] = 100*(y.mean()/x.mean()-1)
    for name, rows in zip(("scores", "reach", "compute", "comparisons"), (scores, reach, compute, pairs)):
        write(out, name, rows)
    return lines, distributions, rates, transfer


def label(name):
    return name.removeprefix("eval_").replace("_", " ")


def finish(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def heatmap(out, name, values, rows, cols, title, **options):
    fig, ax = plt.subplots(figsize=(9, 1.7 + 0.38*len(rows)))
    ax.imshow(values, aspect="auto", **options)
    ax.set(xticks=range(len(cols)), xticklabels=cols, yticks=range(len(rows)),
           yticklabels=rows, title=title)
    for (r, c), value in np.ndenumerate(values):
        if np.isfinite(value):
            ax.text(c, r, f"{value:.1f}", ha="center", va="center",
                    bbox=dict(facecolor="white", alpha=.8, edgecolor="none", pad=1))
    finish(fig, out, name)


def figures(out, lines, distributions, rates, transfer):
    for file, x, y, xlabel, ylabel in [
        ("score_depth", 0, 1, "Search depth", "Mean score (95% bootstrap intervals)"),
        ("score_cost", 4, 1, "Search time (ms per move)", "Mean score"),
        ("leaves_depth", 0, 5, "Search depth", "Mean leaves per move"),
    ]:
        fig, ax = plt.subplots(figsize=(11, 6))
        for i, (name, rows) in enumerate(lines.items()):
            if name == "random" and y == 5:
                continue
            data = np.array(rows).T
            color = plt.cm.tab20(i)
            ax.plot(data[x], data[y], marker="o", color=color, label=label(name))
            if file == "score_depth":
                ax.vlines(data[0], data[2], data[3], color=color)
        if x == 4:
            ax.set_xscale("log")
        if y == 5 and ax.lines:
            ax.set_yscale("log")
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        finish(fig, out, file)
    for d, strategies in distributions.items():
        order = sorted(strategies, key=lambda k: strategies[k].mean())
        heatmap(out, f"reach_d{d}", np.array([rates[d,k] for k in order]),
                [label(k) for k in order], TILES, f"Reached tile or higher (%) at depth {d}",
                cmap="Blues", vmin=0, vmax=100)
        fig, ax = plt.subplots(figsize=(10, 2 + .4*len(order)))
        for i, k in enumerate(order):
            scores = strategies[k]
            if np.ptp(scores):
                ax.violinplot(scores, positions=[i], orientation="horizontal", showmedians=True)
            else:
                ax.scatter(scores[0], i)
        ax.set(yticks=range(len(order)), yticklabels=[label(k) for k in order],
               xlabel="Game score", title=f"Score distribution at depth {d}")
        finish(fig, out, f"distribution_d{d}")
    if transfer:
        names = sorted({k for k, d in transfer})
        depths = sorted({d for k, d in transfer})
        values = np.array([[transfer.get((k,d), np.nan) for d in depths] for k in names])
        bound = max(1, np.nanmax(abs(values)))
        heatmap(out, "transfer", values, [f"Trained D{k[-1]}" for k in names],
                [f"Test D{d}" for d in depths], "Mean score change vs original Macroxue (%)",
                cmap="RdBu", vmin=-bound, vmax=bound)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    groups = load(root)
    out = root / "summary"
    out.mkdir(exist_ok=True)
    figures(out, *summarize(groups, out))
    print(f"Reported {sum(map(len, groups.values()))} games in {out}")
