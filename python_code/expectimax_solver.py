# This code was written mirroring the AIMA codebase implementation without all of the scaffolding
# from that particular code.
import time
from collections.abc import Callable
from enum import Enum, auto

import numpy as np

from game2048 import Board, Game2048
from eval_functions import eval_empty_mono, count_empty

Eval = Callable[[Board], float]

class MOVES(Enum):
    UP = auto()
    DOWN = auto()
    LEFT = auto()
    RIGHT = auto()

class Expectimax:
    game: Game2048
    depth: int
    eval: Eval
    cutoff: float
    leaves: int

    def __init__(self, game: Game2048, depth: int, eval: Eval, cutoff: float) -> None:
        self.game = game
        self.depth = depth
        self.eval = eval
        self.cutoff = cutoff
        self.leaves = 0

    def search(self, board: Board) -> MOVES | None:
        # returns a single move after searching all leaves
        # the root is reached with probability 1; move is None if no moves are legal
        _, move = self.max_value(board, self.depth, 1.0)
        return move

    def max_value(self, board: Board, depth: int, prob: float) -> tuple[float, MOVES | None]:
        if depth == 0 or prob < self.cutoff:
            self.leaves += 1
            return self.eval(board), None
        best_move: MOVES | None = None
        best_value: float = -float("inf")
        for m in MOVES:
            after, _ = self.game.result(board, m)
            if not np.array_equal(after, board):
                v = self.chance_value(after, depth, prob)
                if v >= best_value:
                    best_value = v
                    best_move = m
        if best_move is None:
            # lost game scores 0, not -inf: -inf would make every chance average containing it -inf
            self.leaves += 1
            return 0.0, None
        return best_value, best_move

    def chance_value(self, board: Board, depth: int, prob: float) -> float:
        n = count_empty(board)
        total = 0.0
        for row in range(4):
            for col in range(4):
                if board[row,col] == 0:
                    new_board_with_4 = board.copy()
                    new_board_with_4[row,col] = 4
                    new_board_with_2 = board.copy()
                    new_board_with_2[row,col] = 2
                    total += 0.9  * self.max_value(new_board_with_2, depth -1, prob * 0.9 / n)[0]
                    total += 0.1 * self.max_value(new_board_with_4, depth -1, prob * 0.1 / n)[0]
        # each empty cell is equally likely, so the expected value is the average over cells
        return total / n

def play(depth: int, eval: Eval, cutoff: float, print_every: int = 0) -> tuple[float, int, float]:
    # driver for the solver
    game = Game2048()
    solver = Expectimax(game,depth,eval,cutoff)
    game.spawn_random()
    game.spawn_random()
    moves = 0
    start = time.perf_counter()
    while (m := solver.search(game.board)) is not None:
        b,s = game.result(game.board,m)
        game.board = b
        game.score +=s
        game.spawn_random()
        moves +=1
        if print_every != 0 and moves % print_every == 0:
            print(f"move {moves} ({time.perf_counter() - start:.1f}s):")
            game.print()
    return game.score, moves, time.perf_counter() - start

if __name__ == "__main__":
    cutoff = 1e-4
    depth = 2  # Python is far slower than the Rust version; depth 4 takes seconds per move
    score, moves, elapsed = play(depth, eval_empty_mono, cutoff, print_every=50)
    print(f"final score {score:.0f} after {moves} moves in {elapsed:.1f}s ({1000 * elapsed / max(moves, 1):.0f} ms/move)")
