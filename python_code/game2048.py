# This file was written by Henry Mahnke

import random
import sys
import termios
import tty
from collections.abc import Callable
from enum import Enum

import numpy as np
from numpy.typing import NDArray

Board = NDArray[np.float64]  # 4x4 tile values, 0 = empty

def read_arrow_key() -> str:
    # this function was written by Claude Opus 5.5
    # arrow keys come in as 3 chars: ESC [ then A/B/C/D
    # cbreak mode reads keys without needing enter, ctrl+c still works
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        _ = tty.setcbreak(fd)
        key = sys.stdin.read(1)
        if key == "\x1b":
            key += sys.stdin.read(2)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    arrows = {"\x1b[A": "up", "\x1b[B": "down", "\x1b[C": "right", "\x1b[D": "left"}
    return arrows.get(key, key)

class Game2048:
    board: Board
    prev_board: Board
    score: float

    def __init__(self) -> None:
        board_rows = 4 
        board_cols = 4
        self.board = np.zeros((board_rows, board_cols))
        self.prev_board = np.zeros((board_rows, board_cols))
        self.score = 0
    def actions(self, _state: Board) -> list[str]:
        return ["up","down","left","right"]
        
    def terminal_test(self, _state: Board) -> bool:
        return self.game_end()
    
    def spawn_random(self) -> None:
        random_spawn_locations: list[tuple[int, int]] = []
        for row_idx, row in enumerate(self.board):
            for col_idx, col in enumerate(row):
                if col == 0:
                   random_spawn_locations.append((row_idx,col_idx)) 
        choice = random.choice(random_spawn_locations)
        value_of_choice = random.choices([2, 4], weights=[0.9, 0.1])[0]
        self.board[choice[0], choice[1]] = value_of_choice

    def result(self, state: Board, action: Enum) -> tuple[Board, float]:
        # (board after the move, score it earned) for any board; the game's own board and score are left alone
        # the move functions only work on self.board, so swap the board in, move, and swap the real one back
        saved_board, saved_score = self.board, self.score
        self.board, self.score = state.copy(), 0
        moves: dict[str, Callable[[], None]] = {"up": self.move_up, "down": self.move_down, "left": self.move_left, "right": self.move_right}
        moves[action.name.lower()]()  # action is a MOVES value, e.g. MOVES.UP -> "up"
        after, gained = self.board.copy(), self.score
        self.board, self.score = saved_board, saved_score
        return after, gained
    
          
    def move_left(self) -> None:
        # move_right but mirrored
        self.board = self.board[:, ::-1]
        self.move_right()
        self.board = self.board[:,::-1]
        
    def move_right(self) -> None:
        def collapse(row: NDArray[np.float64]) -> None:
            r = 3
            for l in range(3, -1, -1):
                if row[l] != 0:
                    row[l], row[r] = row[r], row[l]
                    r -= 1
        for row_idx, row in enumerate(self.board):
            collapse(row)
            for col_idx in reversed(range(3)):
                # iterate through columns in the direction of the swipe to merge
                if self.board[row_idx, col_idx] == self.board[row_idx, col_idx+1]:
                    if self.board[row_idx, col_idx] != 0: 
                        self.score += self.board[row_idx, col_idx] * 2
                        self.board[row_idx, col_idx+1] =  self.board[row_idx, col_idx] * 2
                        self.board[row_idx, col_idx] = 0
            collapse(row)
    def move_up(self) -> None:
        self.board = self.board[::-1, :]
        self.move_down() 
        self.board = self.board[::-1,:]

    def move_down(self) -> None:
        self.board = self.board.T 
        self.move_right() 
        self.board = self.board.T
    def board_full(self) -> bool:
        # if there is any 0 (empty slot) then a move is always possible
        for row in self.board:
            for col in row:
                if col == 0:
                    return False
        return True

    def game_end(self) -> bool:
        # a full board has a move left if any tile equals its right or lower neighbour;
        # left and up are the same pairs checked from the other tile
        for row_idx in range(4):
            for col_idx in range(4):
                # check right, skip last column, nothing to the right
                if col_idx < 3 and self.board[row_idx, col_idx] == self.board[row_idx, col_idx + 1]:
                    return False
                # check down, skip bottom row, nothing below
                if row_idx < 3 and self.board[row_idx, col_idx] == self.board[row_idx + 1, col_idx]:
                    return False
        return True

        
    def run_loop(self) -> None:
        print("board starts with no board pieces")
        self.print()
        print("then prior to game start, canonical 2048 starts with 2 pieces")
        self.spawn_random()
        self.spawn_random()
        self.print()
        while True:
            # only bother checking merges if the board is full
            if self.board_full() and self.game_end():
                print("game over, final score", self.score)
                break
            print("score", self.score)
            self.prev_board = self.board.copy()  # snapshot before the move; plain = would alias
            print("Enter your move (arrow keys)")
            input_move = read_arrow_key()
            if input_move =="up": 
                self.move_up()
            elif input_move =="down": 
                self.move_down()
            elif input_move =="right": 
                self.move_right()
            elif input_move =="left": 
                self.move_left()
            else:
                print("that  move is not possible")
            if not np.array_equal(self.board,self.prev_board): 
                self.spawn_random()
            print("prev_board")
            self.print(self.prev_board)
            print("board")
            self.print()

    def print(self, board: Board | None = None) -> None:
        # whole numbers in fixed-width columns, "." for empty, so big tiles don't throw the grid out of line
        board = self.board if board is None else board
        width = max(len(str(int(board.max()))), 1) + 1
        for row in board:
            print("".join(f"{int(v) if v else '.':>{width}}" for v in row))
        print()

if __name__ == "__main__": 
    game = Game2048()
    game.run_loop()
