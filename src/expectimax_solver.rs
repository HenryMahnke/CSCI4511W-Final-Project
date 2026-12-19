//This file was written by Claude Opus 5.5

// Ported from nneonneo/2048-ai (C++, Copyright (c) 2014-2019 Robert Xiao and contributors, MIT License):
// https://github.com/nneonneo/2048-ai. See the Attribution section of README.md for what came from it
// and the full license notice.
// Depth-limited expectimax for 2048.
// Max nodes: the player picks the move with the best expected value.
// Chance nodes: a tile spawns on a uniformly random empty cell, a 2 (90%) or a 4 (10%).
// Leaves are scored by whatever eval function is passed in, so the eval sweep can reuse this.

use crate::game::{Board, Game, MOVES, Move};
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub type Eval = fn(Board) -> f64;

// std's default hasher (SipHash) is built to resist attacks, which we don't need; this one is
// a multiply-and-fold, enough to spread u64 boards over the table.
#[derive(Default)]
struct BoardHasher(u64);

impl Hasher for BoardHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64);
    }
    fn finish(&self) -> u64 {
        // multiply mixes into the high bits; fold them down since the table indexes with the low bits
        self.0 ^ (self.0 >> 32)
    }
}

// chance-node values keyed by (board after the move, depth left);
// the same board is reached by many move/spawn orders
type Cache = HashMap<(Board, u32), f64, BuildHasherDefault<BoardHasher>>;

thread_local! {
    // one cache per thread, cleared (not freed) each move so it doesn't regrow from empty every time
    static CACHE: RefCell<Cache> = RefCell::new(Cache::default());
}

struct Search<'a, E> {
    game: &'a Game,
    eval: E,
    cutoff: f64,
    cache: &'a mut Cache,
    leaves: u64, // boards scored without expanding: eval calls plus lost games
}

// Best move from `board`, looking `depth` player moves ahead. None if the game is over.
// `cutoff`: branches less likely than this are scored by the eval instead of searched deeper
// (0.0 = search everything; ~1e-4 is the usual setting and makes depth 4+ affordable).
pub fn best_move(game: &Game, board: Board, depth: u32, eval: impl Fn(Board) -> f64, cutoff: f64) -> Option<Move> {
    best_move_counted(game, board, depth, eval, cutoff).0
}

// Like `best_move`, also returning how many leaves the search scored (cache hits skip whole subtrees).
pub fn best_move_counted(game: &Game, board: Board, depth: u32, eval: impl Fn(Board) -> f64, cutoff: f64) -> (Option<Move>, u64) {
    CACHE.with_borrow_mut(|cache| {
        cache.clear();
        let mut s = Search { game, eval, cutoff, cache, leaves: 0 };
        let mut best = None;
        let mut best_v = f64::NEG_INFINITY;
        for m in MOVES {
            let after = game.result(board, m).0;
            if after == board {
                continue; // illegal: move changes nothing
            }
            let v = s.chance_value(after, depth, 1.0);
            if v >= best_v {
                // >= keeps the old tie-break (last of the tied moves wins)
                best_v = v;
                best = Some(m);
            }
        }
        (best, s.leaves)
    })
}

impl<E: Fn(Board) -> f64> Search<'_, E> {
    // `prob`: chance of reaching this board from the root
    fn max_value(&mut self, board: Board, depth: u32, prob: f64) -> f64 {
        if depth == 0 || prob < self.cutoff {
            self.leaves += 1;
            return (self.eval)(board);
        }
        let mut best = None::<f64>;
        for m in MOVES {
            let after = self.game.result(board, m).0;
            if after != board {
                let v = self.chance_value(after, depth, prob);
                best = Some(best.map_or(v, |b| b.max(v)));
            }
        }
        if best.is_none() {
            self.leaves += 1;
        }
        // shortcut: a lost game scores 0, which assumes evals are >= 0; use a large negative if yours aren't
        best.unwrap_or(0.0)
    }

    // Board right after the player's move, before the spawn. Uses up one level of depth.
    fn chance_value(&mut self, board: Board, depth: u32, prob: f64) -> f64 {
        // shortcut: with a cutoff the cached value ignores `prob`, so a board first reached by an unlikely
        // path is reused as-is by likelier ones; standard trade-off, set cutoff 0.0 for exact results
        if let Some(&v) = self.cache.get(&(board, depth)) {
            return v;
        }
        // a move always leaves at least one empty cell, so this never divides by 0
        let n = Game::count_empty(board) as f64;
        let mut total = 0.0;
        for i in 0..16 {
            if (board >> (4 * i)) & 0xF == 0 {
                total += 0.9 * self.max_value(board | (1 << (4 * i)), depth - 1, prob * 0.9 / n);
                total += 0.1 * self.max_value(board | (2 << (4 * i)), depth - 1, prob * 0.1 / n);
            }
        }
        let v = total / n;
        self.cache.insert((board, depth), v);
        v
    }
}

// Play one full game with expectimax. Prints the board every `print_every` moves (0 = never)
// and at the end. Returns (final score, biggest tile).
pub fn play(seed: u64, depth: u32, eval: impl Fn(Board) -> f64, cutoff: f64, print_every: u32) -> (u64, u64) {
    let mut game = Game::new(seed);
    game.spawn_random();
    game.spawn_random();
    let mut moves = 0;
    while let Some(m) = best_move(&game, game.board, depth, &eval, cutoff) {
        let (b, s) = game.result(game.board, m);
        game.board = b;
        game.score += s;
        game.spawn_random();
        moves += 1;
        if print_every != 0 && moves % print_every == 0 {
            println!("move {moves}:");
            game.print();
        }
    }
    if print_every != 0 {
        println!("final board after {moves} moves:");
        game.print();
    }
    let max_rank = (0..16).map(|i| (game.board >> (4 * i)) & 0xF).max().unwrap();
    (game.score, 1 << max_rank)
}

// Play one game like `play` (same seed = same game), returning the leaves scored on each move.
pub fn leaves_per_move(seed: u64, depth: u32, eval: impl Fn(Board) -> f64, cutoff: f64) -> Vec<u64> {
    let mut game = Game::new(seed);
    game.spawn_random();
    game.spawn_random();
    let mut out = Vec::new();
    while let (Some(m), leaves) = best_move_counted(&game, game.board, depth, &eval, cutoff) {
        out.push(leaves);
        let (b, s) = game.result(game.board, m);
        game.board = b;
        game.score += s;
        game.spawn_random();
    }
    out
}

// Play `games` games (seeds 1..=games, so every strategy faces the same spawns) on all CPU cores.
// Each finished game is appended to `csv_path` right away, so a killed run keeps what it finished.
// Prints progress to stderr and a summary at the end. Returns (seed, score, max tile) sorted by seed.
pub fn run_many(name: &str, eval: Eval, depth: u32, cutoff: f64, games: u64, csv_path: &str) -> Vec<(u64, u64, u64)> {
    use std::io::Write;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    assert!(games > 0, "run_many needs at least one game");
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut file = std::fs::File::create(csv_path).unwrap_or_else(|e| panic!("can't create {csv_path}: {e}"));
    writeln!(file, "seed,score,max_tile").unwrap();
    let file = Mutex::new(file);
    let results = Mutex::new(Vec::with_capacity(games as usize));
    let next_seed = AtomicU64::new(1);
    let start = std::time::Instant::now();
    let report_every = (games / 100).max(1);

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    // workers pull the next seed, so a thread that finishes early takes more games
                    let seed = next_seed.fetch_add(1, Ordering::Relaxed);
                    if seed > games {
                        break;
                    }
                    let (score, max_tile) = play(seed, depth, eval, cutoff, 0);
                    writeln!(file.lock().unwrap(), "{seed},{score},{max_tile}").expect("csv write failed");
                    let mut r = results.lock().unwrap();
                    r.push((seed, score, max_tile));
                    let done = r.len() as u64;
                    if done % report_every == 0 {
                        let secs = start.elapsed().as_secs_f64();
                        let left = secs / done as f64 * (games - done) as f64;
                        eprintln!("{name}: {done}/{games} games, {secs:.0}s elapsed, ~{left:.0}s left");
                    }
                }
            });
        }
    });

    let mut results = results.into_inner().unwrap();
    results.sort();
    print!("{}", summarize(name, depth, cutoff, &results, start.elapsed().as_secs_f64()));
    results
}

// The text run_many prints when it finishes: score stats and how often each tile was reached.
// Returned as a string so the sweep can also save it next to the CSVs.
pub fn summarize(name: &str, depth: u32, cutoff: f64, results: &[(u64, u64, u64)], secs: f64) -> String {
    let mut scores: Vec<u64> = results.iter().map(|r| r.1).collect();
    scores.sort();
    let n = results.len() as f64;
    let mean = scores.iter().sum::<u64>() as f64 / n;
    let mid = scores.len() / 2;
    // even count: average the two middle games (same as numpy's median)
    let median = if scores.len() % 2 == 0 { (scores[mid - 1] + scores[mid]) as f64 / 2.0 } else { scores[mid] as f64 };
    let mut out = format!(
        "{name} (depth {depth}, cutoff {cutoff}, {} games, {secs:.0}s): mean score {mean:.0}, median {median}, min {}, max {}\n",
        results.len(),
        scores[0],
        scores[scores.len() - 1]
    );
    let biggest = results.iter().map(|r| r.2).max().unwrap();
    let mut tile = 256;
    while tile <= biggest {
        let pct = 100.0 * results.iter().filter(|r| r.2 >= tile).count() as f64 / n;
        out += &format!("  reached {tile}: {pct:.1}%\n");
        tile *= 2;
    }
    out
}

// Local date and time like 2026-12-01_14-03-22, used to name each run's results folder so runs never overwrite.
pub fn timestamp() -> String {
    let out = std::process::Command::new("date").arg("+%Y-%m-%d_%H-%M-%S").output().expect("can't run `date`");
    String::from_utf8(out.stdout).expect("date printed non-UTF-8").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_count(b: Board) -> f64 {
        Game::count_empty(b) as f64
    }

    #[test]
    fn picks_the_merge() {
        let g = Game::new(1);
        // top row [2,2,4,8]: left/right merge (more empty cells), up/down do nothing
        let b: Board = 0x3211;
        let m = best_move(&g, b, 1, empty_count, 0.0).unwrap();
        assert!(m == Move::Left || m == Move::Right);
        // no moves left -> None
        let stuck: Board = 0x1212_2121_1212_2121;
        assert_eq!(best_move(&g, stuck, 2, empty_count, 0.0), None);
    }

    #[test]
    fn counts_leaves() {
        let g = Game::new(1);
        let b: Board = 0x3211;
        // depth 1, no cutoff: each legal move spawns a 2 and a 4 on every empty cell, each one a leaf
        let want: u64 = MOVES
            .iter()
            .map(|&m| g.result(b, m).0)
            .filter(|&a| a != b)
            .map(|a| 2 * Game::count_empty(a) as u64)
            .sum();
        assert_eq!(best_move_counted(&g, b, 1, empty_count, 0.0).1, want);
    }

    #[test]
    fn beats_random_play() {
        // random play almost never reaches 256; even this weak eval at depth 2 should
        let (_, max_tile) = play(42, 2, empty_count, 0.0, 0);
        assert!(max_tile >= 256, "max tile {max_tile}");
    }
}
