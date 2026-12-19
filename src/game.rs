//This file was written by Claude Opus 5.5

// Ported from nneonneo/2048-ai (C++, Copyright (c) 2014-2019 Robert Xiao and contributors, MIT License):
// https://github.com/nneonneo/2048-ai. See the Attribution section of README.md for what came from it
// and the full license notice.
// Bitboard 2048: the whole 4x4 board lives in one u64.
// Each of the 16 cells is a 4-bit nibble holding log2(tile) (0 = empty, 1 = 2, 2 = 4, ...).
// Cell (r, c) sits at bits 4 * (4r + c), so each row is one 16-bit chunk with column 0 in the low nibble.
// Moves are table lookups: every possible 16-bit row is precomputed once for left/right,
// and up/down reuse those tables by transposing the board.

pub type Board = u64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Move {
    Up,
    Down,
    Left,
    Right,
}

pub const MOVES: [Move; 4] = [Move::Up, Move::Down, Move::Left, Move::Right];

pub struct Game {
    pub board: Board,
    pub score: u64,
    rng: u64,
    left: Vec<u16>,
    right: Vec<u16>,
    row_score: Vec<u32>,
}

// Seed -> xorshift state. splitmix64's finalizer is a bijection, so distinct seeds give distinct states
// (the old `seed | 1` sent 2k and 2k+1 to the same state, so every game was played twice).
pub fn seed_state(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if z == 0 { 1 } else { z } // xorshift gets stuck at 0
}

// Swap rows and columns of the 4x4 nibble matrix (3 mask/shift steps).
pub fn transpose(x: Board) -> Board {
    // initial        round 1:              round 2:
    // a b c d   ->   a e c g          ->   a e i m
    // e f g h        b f d h               b f j n
    // i j k l        i m k o               c g k o
    // m n o p        j n l p               d h l p
    let a1 = x & 0xF0F0_0F0F_F0F0_0F0F; //masks cells on boards diagonal
    let a2 = x & 0x0000_F0F0_0000_F0F0; //pick cell at even row, odd column
    let a3 = x & 0x0F0F_0000_0F0F_0000;
    let a = a1 | (a2 << 12) | (a3 >> 12);
    let b1 = a & 0xFF00_FF00_00FF_00FF;
    let b2 = a & 0x00FF_00FF_0000_0000;
    let b3 = a & 0x0000_0000_FF00_FF00;
    b1 | (b2 >> 24) | (b3 << 24)
}

fn reverse_row(row: u16) -> u16 {
    (row >> 12) | ((row >> 4) & 0x00F0) | ((row << 4) & 0x0F00) | (row << 12)
}

// Slide one row toward column 0, merging each tile at most once. Returns (new row, score gained).
fn slide_row_left(row: u16) -> (u16, u32) {
    let cells = [row & 0xF, (row >> 4) & 0xF, (row >> 8) & 0xF, row >> 12];
    let mut out = [0u16; 4];
    let mut n = 0;
    let mut score = 0;
    let mut can_merge = false; // true if out[n-1] was just placed and hasn't merged yet
    for &v in cells.iter().filter(|&&v| v != 0) {
        // shortcut: 32768+32768 can't fit in a nibble, so those never merge; fine for any realistic game
        if can_merge && out[n - 1] == v && v < 15 {
            out[n - 1] += 1;
            score += 1u32 << out[n - 1];
            can_merge = false;
        } else {
            out[n] = v;
            n += 1;
            can_merge = true;
        }
    }
    (out[0] | (out[1] << 4) | (out[2] << 8) | (out[3] << 12), score)
}

// Apply a per-row table to all 4 rows of the board.
fn apply_rows(board: Board, table: &[u16], scores: &[u32]) -> (Board, u64) {
    let mut out = 0;
    let mut score = 0;
    for r in 0..4 {
        let row = ((board >> (16 * r)) & 0xFFFF) as usize;
        out |= (table[row] as u64) << (16 * r);
        score += scores[row] as u64;
    }
    (out, score)
}

impl Game {
    pub fn new(seed: u64) -> Self {
        let mut left = vec![0u16; 65536];
        let mut right = vec![0u16; 65536];
        let mut row_score = vec![0u32; 65536];
        for row in 0..=0xFFFFu16 {
            let (l, s) = slide_row_left(row);
            left[row as usize] = l;
            row_score[row as usize] = s;
            // a right move is a left move on the mirrored row; same score
            right[reverse_row(row) as usize] = reverse_row(l);
        }
        Game { board: 0, score: 0, rng: seed_state(seed), left, right, row_score }
    }

    // xorshift64: no external crate needed for a game RNG
    fn rand(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }

    // Result of a move on any board (doesn't touch self.board), so solvers can search with it.
    pub fn result(&self, board: Board, m: Move) -> (Board, u64) {
        // one score table serves both directions: a run of n equal tiles makes n/2 merges either way
        let rs = &self.row_score;
        match m {
            Move::Left => apply_rows(board, &self.left, rs),
            Move::Right => apply_rows(board, &self.right, rs),
            Move::Up => {
                let (b, s) = apply_rows(transpose(board), &self.left, rs);
                (transpose(b), s)
            }
            Move::Down => {
                let (b, s) = apply_rows(transpose(board), &self.right, rs);
                (transpose(b), s)
            }
        }
    }

    // Legal = moves that actually change the board.
    pub fn actions(&self, board: Board) -> Vec<Move> {
        MOVES.into_iter().filter(|&m| self.result(board, m).0 != board).collect()
    }

    pub fn terminal_test(&self, board: Board) -> bool {
        self.actions(board).is_empty()
    }

    pub fn empty_cells(board: Board) -> Vec<u32> {
        (0..16).filter(|&i| (board >> (4 * i)) & 0xF == 0).collect()
    }

    // Same count as empty_cells().len() without allocating: fold each nibble's 4 bits into its low bit.
    pub fn count_empty(board: Board) -> u32 {
        let mut x = board | ((board >> 2) & 0x3333_3333_3333_3333);
        x |= x >> 1;
        (!x & 0x1111_1111_1111_1111).count_ones()
    }

    pub fn spawn_random(&mut self) {
        let empty = Game::empty_cells(self.board);
        if empty.is_empty() {
            return;
        }
        let i = empty[(self.rand() % empty.len() as u64) as usize];
        let rank = if self.rand() % 10 == 0 { 2 } else { 1 }; // 10% a 4, 90% a 2
        self.board |= rank << (4 * i);
    }

    pub fn print(&self) {
        for r in 0..4 {
            for c in 0..4 {
                let rank = (self.board >> (4 * (4 * r + c))) & 0xF;
                let tile = if rank == 0 { 0 } else { 1u64 << rank };
                print!("{tile:6}");
            }
            println!();
        }
        println!("score {}", self.score);
    }
}



#[cfg(test)]
mod tests {
    use super::*;

    // build a board from tile values, row-major
    fn board(tiles: [u64; 16]) -> Board {
        tiles.iter().enumerate().fold(0, |b, (i, &t)| {
            b | (if t == 0 { 0 } else { t.trailing_zeros() as u64 } << (4 * i))
        })
    }

    #[test]
    fn moves() {
        let g = Game::new(1);
        // [4,2,2,2] right -> [0,4,2,4] (same case as the python comment)
        let b = board([4, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(g.result(b, Move::Right), (board([0, 4, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), 4));
        // [2,2,2,2] left -> [4,4,0,0], each tile merges once
        let b = board([2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(g.result(b, Move::Left), (board([4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), 8));
        // column 0 = [2,0,2,4] top to bottom
        let b = board([2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 4, 0, 0, 0]);
        assert_eq!(g.result(b, Move::Up), (board([4, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), 4));
        assert_eq!(g.result(b, Move::Down), (board([0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0]), 4));
    }

    #[test]
    fn terminal() {
        let g = Game::new(1);
        let stuck = board([2, 4, 2, 4, 4, 2, 4, 2, 2, 4, 2, 4, 4, 2, 4, 2]);
        assert!(g.terminal_test(stuck));
        assert!(!g.terminal_test(board([2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])));
    }

    #[test]
    fn count_empty_matches() {
        for b in [0u64, 0x0123_4567_89AB_CDEF, 0x1000_0F00_0010_0001, u64::MAX, 0x8000_0000_0000_0000] {
            assert_eq!(Game::count_empty(b) as usize, Game::empty_cells(b).len(), "{b:x}");
        }
    }

    #[test]
    fn neighbouring_seeds_differ() {
        assert_ne!(seed_state(4), seed_state(5));
        let mut a = Game::new(4);
        let mut b = Game::new(5);
        assert_ne!((0..4).map(|_| a.rand()).collect::<Vec<_>>(), (0..4).map(|_| b.rand()).collect::<Vec<_>>());
    }

    #[test]
    fn transpose_roundtrip() {
        let b = 0x0123_4567_89AB_CDEF;
        assert_eq!(transpose(transpose(b)), b);
    }
}
