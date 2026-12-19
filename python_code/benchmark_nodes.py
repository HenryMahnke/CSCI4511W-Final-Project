# This file was written with the help of Claude Opus 5.5
#  Speed benchmark: how many expectimax nodes the Python solver searches per second.
# Rust twin: src/bin/benchmark_nodes.rs (same settings, so the two rates can be compared directly).
#
# For every eval function, play GAMES games of purely random moves. At every position along the way,
# run one expectimax search (the move it suggests is ignored) and record how many leaf nodes it scored
# and how long it took. "Nodes" here means leaves: the boards handed to the eval function
# (plus lost games), the same count the Rust solver reports.
#
# Run from the project root: uv run python python_code/benchmark_nodes.py
import random
import time

import numpy as np

from eval_functions import (
    eval_empty_edge,
    eval_empty_mono,
    eval_greedy,
    eval_macroxue,
    eval_mono_penalty,
    eval_monotonicity,
    eval_none,
    eval_snake,
    eval_tablebase,
    eval_uniformity,
)
from expectimax_solver import MOVES, Expectimax
from game2048 import Game2048

GAMES = 10  # random games per eval function
DEPTH = 2  # search depth; keep equal to the Rust benchmark's
CUTOFF = 1e-4  # same cutoff the rest of the project uses
MAX_MOVES = 50  # stop each game after this many random moves, so Python finishes in minutes

# same list (and order) as EVALS in src/eval_functions.rs
EVALS = [
    ("eval_none", eval_none),
    ("eval_greedy", eval_greedy),
    ("eval_uniformity", eval_uniformity),
    ("eval_monotonicity", eval_monotonicity),
    ("eval_empty_mono", eval_empty_mono),
    ("eval_empty_edge", eval_empty_edge),
    ("eval_snake", eval_snake),
    ("eval_mono_penalty", eval_mono_penalty),
    ("eval_macroxue", eval_macroxue),
    ("eval_tablebase", eval_tablebase),
]


def legal_moves(game: Game2048) -> list[MOVES]:
    """Moves that actually change the board."""
    return [m for m in MOVES if not np.array_equal(game.result(game.board, m)[0], game.board)]


def benchmark_one_game(eval_fn, seed: int) -> tuple[int, int, float]:
    """Play one random game, searching at every position. Returns (searches, leaves, seconds searching)."""
    random.seed(seed)  # spawns and random moves both come from Python's `random`
    game = Game2048()
    game.spawn_random()
    game.spawn_random()
    searches = 0
    leaves = 0
    seconds = 0.0
    for _ in range(MAX_MOVES):
        moves = legal_moves(game)
        if not moves:
            break  # game over

        # time just the search, not the random play around it
        solver = Expectimax(game, DEPTH, eval_fn, CUTOFF)
        start = time.perf_counter()
        solver.search(game.board)
        seconds += time.perf_counter() - start
        searches += 1
        leaves += solver.leaves

        # make a random move and spawn a tile
        game.board, _ = game.result(game.board, random.choice(moves))
        game.spawn_random()
    return searches, leaves, seconds


def main() -> None:
    print(f"Python: {GAMES} random games per eval, depth {DEPTH}, cutoff {CUTOFF}, up to {MAX_MOVES} moves per game")
    print(f"{'eval':<20}{'searches':>10}{'leaves':>14}{'seconds':>10}{'leaves/sec':>14}")
    all_leaves = 0
    all_seconds = 0.0
    for name, eval_fn in EVALS:
        searches = leaves = 0
        seconds = 0.0
        for seed in range(1, GAMES + 1):
            s, l, t = benchmark_one_game(eval_fn, seed)
            searches += s
            leaves += l
            seconds += t
        print(f"{name:<20}{searches:>10}{leaves:>14}{seconds:>10.2f}{leaves / seconds:>14.0f}")
        all_leaves += leaves
        all_seconds += seconds
    print(f"{'all evals':<20}{'':>10}{all_leaves:>14}{all_seconds:>10.2f}{all_leaves / all_seconds:>14.0f}")


if __name__ == "__main__":
    main()
