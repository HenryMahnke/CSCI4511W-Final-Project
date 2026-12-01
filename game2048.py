# want to make 2048 game that can be solved bc 2048 is awesome 
# 
# it is a 4x4 grid and the prevailing premise is that there are 4 moves 
# up, down, left, right 
# every time  you move, a new piece gets spawned, the piece is either 
# a 2(90% chance) or a 4 (10% chance), when you "swipe" up,down,left, or right 
# the pieces will combine if there are 3 that would combine and you swipe to make pieces go left, the left most piece will be the combined
# 
# let 0s be empty slots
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
        # print(self.board)
    def actions(self, _state: Board) -> list[str]:
        # should just always return all of them? 
        # or only if the action does something...?
        return ["up","down","left","right"]
        
    def terminal_test(self, _state: Board) -> bool:
        return self.game_end()
    
    def spawn_random(self) -> None:
        # when you move, after you move the spawn happens
        random_spawn_locations: list[tuple[int, int]] = []
        for row_idx, row in enumerate(self.board):
            for col_idx, col in enumerate(row):
                if col == 0:
                   random_spawn_locations.append((row_idx,col_idx)) 
        choice = random.choice(random_spawn_locations)
        # returns the value, not the index
        value_of_choice = random.choices([2, 4], weights=[0.9, 0.1])[0]
        self.board[choice[0], choice[1]] = value_of_choice
        # print(self.board)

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
        # print(self.board)
        self.board = self.board[:, ::-1]
        self.move_right()
        self.board = self.board[:,::-1]
        # print(self.board)
        
    def move_right(self) -> None:
        # print("board")
        # print(self.board)
        def collapse(row: NDArray[np.float64]) -> None:
            r = 3
            for l in range(3, -1, -1):
                if row[l] != 0:
                    row[l], row[r] = row[r], row[l]
                    r -= 1
        for row_idx, row in enumerate(self.board):
            collapse(row)
            # print("the board after collapse:")
            # print(self.board)
            for col_idx in reversed(range(3)):
                # iterate through columns in the direction of the swipe to merge
                if self.board[row_idx, col_idx] == self.board[row_idx, col_idx+1]:
                    if self.board[row_idx, col_idx] != 0: 
                        self.score += self.board[row_idx, col_idx] * 2
                        self.board[row_idx, col_idx+1] =  self.board[row_idx, col_idx] * 2
                        self.board[row_idx, col_idx] = 0
            collapse(row)
            # this generates original row indices, skip bottom row, can't go down anymore
            # when moving right want to merge from the right
    def move_up(self) -> None:
        # this reverses the rows
        self.board = self.board[::-1, :]
        self.move_down() 
        # reverse the rows back
        self.board = self.board[::-1,:]
        # print("moved up")
        # print(self.board)

    def move_down(self) -> None:
        # print(self.board) 
        # print(self.board.T)
        self.board = self.board.T 
        # print(self.board)
        self.move_right() 
        # print(self.board)
        self.board = self.board.T
        # print("moved down")
        # print(self.board)
    def board_full(self) -> bool:
        # if there is any 0 (empty slot) then a move is always possible
        for row in self.board:
            for col in row:
                if col == 0:
                    return False
        return True

    def game_end(self) -> bool:
        # see if the game has ended check every piece with it's cardinal directions,
        # left right up down,
        # to see if there is a piece that it could merge with. i.e are they the same
        # only need right and down, left and up are the same pairs checked from the other piece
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
            # look to see if game is still possible to win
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
    # game.spawn_random()
    # row of [4,2,2,2]
    # after swipe right
    # row of [0,4,2,4]
    # assuming no spawn random yet
    # game.board[0,1] = 0
    game.run_loop()
    # need to add that if the move does nothing, no block will spawn
    # then add score
    # and check has won/lost

    # game.spawn_random()
