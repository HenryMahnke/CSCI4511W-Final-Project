# Evaluation functions for expectimax leaves, ported from src/eval_functions.rs.
# Each takes a 4x4 numpy board of tile values (0 = empty, 2, 4, 8, ...) and returns a score; higher = better.
# The Rust version uses precomputed per-row lookup tables for speed; these are the plain loop versions.
import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from game2048 import Board

Line = NDArray[np.float64]  # one row or column of a board

MONO_POW = 4.0  # how fast eval_mono_penalty's cost grows with tile rank
EMPTY_MONO_W = (1.0, 5.0)  # eval_empty_mono weights: (empty, monotonicity)
SNAKE_RATIO = 4.0  # each step along the snake path weighs 1/SNAKE_RATIO as much as the last


def rank(value: float) -> int:
    """log2 of a tile: 2 -> 1, 4 -> 2, ..., empty -> 0."""
    return int(math.log2(value)) if value else 0


def lines(board: Board) -> list[Line]:
    """The 4 rows followed by the 4 columns."""
    return list(board) + list(board.T)


def count_empty(board: Board) -> int:
    return int(np.count_nonzero(board == 0))


# ---------- per-line helpers ----------

def mono_line(line: Line) -> int:
    """How many of the 3 adjacent pairs fit the line's better direction (rising or falling). 0..3"""
    rising = sum(1 for i in range(3) if line[i] <= line[i + 1])
    falling = sum(1 for i in range(3) if line[i] >= line[i + 1])
    return max(rising, falling)


def mono_penalty_line(line: Line) -> float:
    """Cost of the steps that break the line's better order; each costs rank_a^P - rank_b^P."""
    r = [rank(v) ** MONO_POW for v in line]
    break_rising = break_falling = 0.0
    for i in range(3):
        if r[i] > r[i + 1]:
            break_rising += r[i] - r[i + 1]
        else:
            break_falling += r[i + 1] - r[i]
    return min(break_rising, break_falling)


def merges_line(line: Line) -> int:
    """Merges a slide along this line would make: drop gaps, then pair equal neighbours like the game."""
    tiles = [v for v in line if v != 0]
    merges, i = 0, 0
    while i + 1 < len(tiles):
        if tiles[i] == tiles[i + 1]:
            merges += 1
            i += 2  # both tiles are used up by this merge
        else:
            i += 1
    return merges


# ---------- evals ----------

def eval_snake(board: Board) -> float:
    """S: share of tile value along a snake path from the top-left corner, weighted by position.
    Path: row 0 left->right, row 1 right->left, row 2 left->right, row 3 right->left.
    1.0 = all value in the corner; smaller as value sits further down the path."""
    weighted = total = 0.0
    for step in range(16):
        row = step // 4
        col = step % 4 if row % 2 == 0 else 3 - step % 4
        value = board[row, col]
        weighted += value * SNAKE_RATIO ** -step
        total += value
    return weighted / total if total else 0.0


def eval_greedy(board: Board) -> float:
    """G: the score it took to build this board. A tile 2^k built from 2s earned (k-1) * 2^k."""
    return float(sum((rank(v) - 1) * v for v in board.flat if v > 2))


def eval_uniformity(board: Board) -> float:
    """U: sum over tile values of (cells holding that value)^3. Empty cells are not counted."""
    _, counts = np.unique(board[board != 0], return_counts=True)
    return float(sum(n**3 for n in counts))


def eval_monotonicity(board: Board) -> float:
    """M: monotonic adjacent pairs over all rows and columns. 24 = fully monotonic."""
    return float(sum(mono_line(line) for line in lines(board)))


# a line's penalty is at most 3 * 15^P / 2; there are 8 lines
MONO_PENALTY_MAX = 8 * 1.5 * 15**MONO_POW


def eval_mono_penalty(board: Board) -> float:
    """N: 1 - (rank-scaled non-monotonicity) / its max, so 0..1. Big tiles out of order cost much more."""
    return 1.0 - sum(mono_penalty_line(line) for line in lines(board)) / MONO_PENALTY_MAX


def eval_mergeable_tiles(board: Board) -> float:
    """Merges available summed over every row and column. 0..16"""
    return float(sum(merges_line(line) for line in lines(board)))


def eval_empty_tiles(board: Board) -> float:
    """E: number of empty cells."""
    return float(count_empty(board))


def eval_empty_mono(board: Board) -> float:
    """E + M, each scaled to 0..1 (16 empty cells, 24 monotonic pairs), weighted by EMPTY_MONO_W."""
    w_empty, w_mono = EMPTY_MONO_W
    return w_empty * eval_empty_tiles(board) / 16 + w_mono * eval_monotonicity(board) / 24


def edge_share(board: Board) -> float:
    """Share of the total tile value sitting on the 12 edge cells."""
    total = board.sum()
    inner = board[1:3, 1:3].sum()
    return float((total - inner) / total) if total else 0.0


def eval_empty_edge(board: Board) -> float:
    """Empty cells (0..1) + share of tile value on the edges (0..1)."""
    return eval_empty_tiles(board) / 16 + edge_share(board)


def eval_none(_board: Board) -> float:
    return 0.0


# ---------- weighted eval (what CMA-ES tunes) ----------

FEATURE_NAMES = ["empty", "monotonicity", "edge_share", "snake", "uniformity", "mono_penalty"]


def features(board: Board) -> list[float]:
    """Each feature scaled to 0..1 so the weights are comparable."""
    return [
        eval_empty_tiles(board) / 16,
        eval_monotonicity(board) / 24,
        edge_share(board),
        eval_snake(board),
        eval_uniformity(board) / 4096,  # max is 16^3: every cell the same value
        eval_mono_penalty(board),
    ]


def eval_weighted(board: Board, weights: Sequence[float]) -> float:
    """Weights used as |w| so the eval stays >= 0 (a lost game scores 0)."""
    return sum(f * abs(w) for f, w in zip(features(board), weights))


if __name__ == "__main__":
    # same checks as the Rust tests
    def b(*rows: list[float]) -> Board:
        return np.array(rows + ([0, 0, 0, 0],) * (4 - len(rows)), dtype=float)

    row0 = b([2, 2, 4, 8])
    assert eval_uniformity(row0) == 10  # 2^3 + 1 + 1
    assert eval_monotonicity(row0) == 24
    assert eval_monotonicity(b([2, 8, 2, 8])) == 23
    assert eval_mono_penalty(row0) == 1.0
    assert eval_mono_penalty(b([4, 2, 4, 2])) > eval_mono_penalty(b([2048, 1024, 2048, 1024]))
    assert mono_penalty_line(np.array([2.0, 4, 2, 4])) == 2**MONO_POW - 1
    assert eval_mergeable_tiles(row0) == 1
    assert eval_mergeable_tiles(b([2, 0, 2, 0])) == 1
    assert eval_mergeable_tiles(b([2, 2, 2, 2])) == 2
    assert eval_mergeable_tiles(np.full((4, 4), 2.0)) == 16
    assert eval_greedy(row0) == 4 + 16  # 4 earned 4, 8 earned 16
    snake = b([2048, 1024, 512, 256], [16, 32, 64, 128])
    broken = b([2048, 1024, 512, 256], [128, 64, 32, 16])
    assert eval_snake(snake) > eval_snake(broken)
    assert eval_snake(b([8, 0, 0, 0])) == 1.0
    edge = b([8, 0, 0, 0], [0, 2, 0, 0])
    assert abs(eval_empty_edge(edge) - (14 / 16 + 0.8)) < 1e-9
    assert eval_empty_edge(np.zeros((4, 4))) == 1.0
    w = [*EMPTY_MONO_W, 0, 0, 0, 0]
    assert abs(eval_weighted(snake, w) - eval_empty_mono(snake)) < 1e-9
    print("all eval checks pass")
