# Evaluation functions for expectimax leaves, ported from src/eval_functions.rs.
# Each takes a 4x4 numpy board of tile values (0 = empty, 2, 4, 8, ...) and returns a score; higher = better.
# The Rust version uses precomputed per-row lookup tables for speed; these are the plain loop versions for interpretability
import itertools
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


def macroxue_line(ranks: Sequence[int]) -> int:
    """Line score from macroxue/2048-ai (node.h), reimplemented from its formula. With t(r) = r * 2^r,
    t(r0) + for each neighbour pair (a, b): a + b if a >= b else (a - b) * 12, plus a more if a == b.
    r0 is the left end of a row / top end of a column, so lines should decrease away from the top-left."""
    t = [r << r for r in ranks]
    score = t[0]
    for a, b in zip(t, t[1:]):
        score += a + b if a >= b else (a - b) * 12
        if a == b:
            score += a
    return score


# their score can go negative but our search scores a lost game 0, so each line is shifted up by the
# lowest score any line can have (ranks 0..15, same as the Rust bitboard); same shift on every board
MACROXUE_LOWEST = min(macroxue_line(line) for line in itertools.product(range(16), repeat=4))


def eval_macroxue(board: Board) -> float:
    """Sum of macroxue_line over the 4 rows (left to right) and 4 columns (top to bottom)."""
    return float(sum(macroxue_line([rank(v) for v in line]) - MACROXUE_LOWEST for line in lines(board)))


# Heuristic from game-difficulty/2048EndgameTablebase (native_core/src/AIPlayer.cpp), ported line for line;
# see eval_tablebase in src/eval_functions.rs for what was left out (masking, live table edits, check_corner).
# Tile weights by rank: grow like the tile up to 128, then flatten out.
TABLEBASE_WEIGHT = [0, 2, 4, 8, 16, 32, 64, 128, 248, 388, 488, 518, 519, 519, 519, 520]


def tablebase_line(w: Sequence[int]) -> int:
    """Their diffs_evaluation_func on one line of tile weights: max(dpdf, t) / 4 - penalty."""
    # dpdf: reward the line getting smaller from w[0] on, punish steps that go up
    score_dpdf = w[0]
    for x in range(3):
        if w[x] < w[x + 1]:
            if w[x] > 400:
                score_dpdf += (w[x] << 1) + (w[x + 1] - w[x]) * x
            elif w[x] > 300 and x == 1 and w[0] > w[1]:
                score_dpdf += w[x] << 1
            else:
                score_dpdf -= (w[x + 1] - w[x]) << 3
                score_dpdf -= w[x + 1] * 3
                if x < 2 and w[x + 2] < w[x + 1] and w[x + 1] > 30:
                    score_dpdf -= max(80, w[x + 1])
        elif x < 2:
            score_dpdf += w[x + 1] + w[x]  # falling (or equal) step: reward
        else:
            score_dpdf += int((w[x + 1] + w[x]) * 0.5)
    if w[0] > 400 and w[1] > 300 and w[2] > 200 and w[2] > w[3] and w[3] < 300:
        score_dpdf += w[3] >> 2

    # t: reward big tiles at BOTH ends of the line
    if min(w[0], w[3]) < 32:
        score_t = -16384
    elif (w[0] < w[1] and w[0] < 400) or (w[3] < w[2] and w[3] < 400):
        score_t = -(max(w[1], w[2]) * 10)
    else:
        score_t = int((w[0] * 1.8 + w[3] * 1.8) + max(w[1], w[2]) * 1.5 + min(160, min(w[1], w[2])) * 2.5)
        if min(w[1], w[2]) < 8:
            score_t -= 60

    # small penalty for a big tile with almost nothing behind it
    zero_count = sum(1 for v in w if v == 0)
    sum_123 = w[1] + w[2] + w[3]
    penalty = 4 if w[0] > 100 and ((zero_count > 1 and sum_123 < 32) or sum_123 < 12) else 0

    # C++ int division truncates toward zero; Python's // rounds down, so use int(a / b)
    return int(max(score_dpdf, score_t) / 4) - penalty


# lowest score any line can have, so every line can be shifted to >= 0 (our search scores a lost game 0)
TABLEBASE_LOWEST = min(
    tablebase_line([TABLEBASE_WEIGHT[r] for r in line]) for line in itertools.product(range(16), repeat=4)
)


def eval_tablebase(board: Board) -> float:
    """Rows and columns each pick their better reading direction for the whole board, then add up."""
    def axis(lines_: list[Line]) -> int:
        forward = backward = 0
        for line in lines_:
            w = [TABLEBASE_WEIGHT[rank(v)] for v in line]
            forward += tablebase_line(w) - TABLEBASE_LOWEST
            backward += tablebase_line(w[::-1]) - TABLEBASE_LOWEST
        return max(forward, backward)

    return float(axis(list(board)) + axis(list(board.T)))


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


