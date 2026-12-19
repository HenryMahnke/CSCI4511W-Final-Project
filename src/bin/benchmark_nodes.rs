// This file was written by Claude Opus 5.5, and reviewed.

// Speed benchmark: how many expectimax nodes the Rust solver searches per second.
// Python twin: benchmark_nodes.py (same settings, so the two rates can be compared directly).
//
// For every eval function, play GAMES games of purely random moves. At every position along the way,
// run one expectimax search (the move it suggests is ignored) and record how many leaf nodes it scored
// and how long it took. "Nodes" here means leaves: the boards handed to the eval function
// (plus lost games), the count best_move_counted reports.
// Runs on one thread so the comparison with single-threaded Python is fair.
//
// Run: cargo run --release --bin benchmark_nodes

use final_project::eval_functions::EVALS;
use final_project::expectimax_solver::{Eval, best_move_counted};
use final_project::game::{Game, seed_state};
use std::time::Instant;

const GAMES: u64 = 10; // random games per eval function
const DEPTH: u32 = 2; // search depth; keep equal to the Python benchmark's
const CUTOFF: f64 = 1e-4; // same cutoff the rest of the project uses
const MAX_MOVES: u32 = 50; // stop each game after this many random moves, same as Python

// Play one random game, searching at every position. Returns (searches, leaves, seconds searching).
fn benchmark_one_game(eval: Eval, seed: u64) -> (u64, u64, f64) {
    let mut game = Game::new(seed); // spawns come from the game's own RNG
    game.spawn_random();
    game.spawn_random();
    let mut move_rng = seed_state(seed); // separate xorshift RNG for picking random moves

    let mut searches = 0;
    let mut leaves = 0;
    let mut seconds = 0.0;
    for _ in 0..MAX_MOVES {
        let moves = game.actions(game.board);
        if moves.is_empty() {
            break; // game over
        }

        // time just the search, not the random play around it
        let start = Instant::now();
        let (_, searched) = best_move_counted(&game, game.board, DEPTH, eval, CUTOFF);
        seconds += start.elapsed().as_secs_f64();
        searches += 1;
        leaves += searched;

        // make a random move and spawn a tile
        move_rng ^= move_rng << 13;
        move_rng ^= move_rng >> 7;
        move_rng ^= move_rng << 17;
        let m = moves[(move_rng % moves.len() as u64) as usize];
        game.board = game.result(game.board, m).0;
        game.spawn_random();
    }
    (searches, leaves, seconds)
}

fn main() {
    println!("Rust: {GAMES} random games per eval, depth {DEPTH}, cutoff {CUTOFF}, up to {MAX_MOVES} moves per game");
    println!("{:<20}{:>10}{:>14}{:>10}{:>14}", "eval", "searches", "leaves", "seconds", "leaves/sec");
    let mut all_leaves = 0;
    let mut all_seconds = 0.0;
    for (name, eval) in EVALS {
        let mut searches = 0;
        let mut leaves = 0;
        let mut seconds = 0.0;
        for seed in 1..=GAMES {
            let (s, l, t) = benchmark_one_game(eval, seed);
            searches += s;
            leaves += l;
            seconds += t;
        }
        println!("{name:<20}{searches:>10}{leaves:>14}{seconds:>10.4}{:>14.0}", leaves as f64 / seconds);
        all_leaves += leaves;
        all_seconds += seconds;
    }
    println!("{:<20}{:>10}{all_leaves:>14}{all_seconds:>10.4}{:>14.0}", "all evals", "", all_leaves as f64 / all_seconds);
}
