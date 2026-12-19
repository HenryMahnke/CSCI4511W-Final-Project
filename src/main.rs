// This file was written by Henry Mahnke, with assistance for input handling from Claude Opus 5.5
// 
// `cargo run`: a menu to play 2048 yourself, or watch the expectimax AI play it
// (eval_macroxue, or a replay of the macro_d2 32768 game).
// Experiments are their own binaries in src/bin: final_sweep (the paper's sweep), cmaes_macroxue, leaves.

use final_project::eval_functions::{eval_macroxue, eval_macroxue_with, macroxue_table};
use final_project::expectimax_solver::best_move;
use final_project::game::{Game, Move};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const DEPTH: u32 = 9;
const CUTOFF: f64 = 1e-4; // same as the experiments
// macro_d2 weights and the seed of its 32768 game at depth 8 in results/paper/d8/macro_d2.csv
const D2: [f64; 4] = [0.3916, 1.3668, 1.2541, 0.5285];
const REPLAY_SEED: u64 = 100010;

fn main() {
    let seed = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64;
    clear();
    println!("2048\n");
    println!("  1) play it yourself");
    println!("  2) watch the AI play (expectimax, depth {DEPTH}, eval_macroxue)");
    println!("  3) replay the macro_d2 32768 game (depth 8, seed {REPLAY_SEED})");
    println!("  q) quit");
    let choice = {
        let _raw = RawMode::on();
        read_key()
    };
    match choice {
        Some(b'1') => play_yourself(seed),
        Some(b'2') => watch(new_game(seed), "eval_macroxue", DEPTH, eval_macroxue),
        Some(b'3') => {
            let t = macroxue_table(&D2);
            watch(new_game(REPLAY_SEED), "macro_d2", 8, |b| eval_macroxue_with(b, &t))
        }
        _ => {}
    }
}

fn new_game(seed: u64) -> Game {
    let mut game = Game::new(seed);
    game.spawn_random();
    game.spawn_random();
    game
}

fn play_yourself(seed: u64) {
    let mut game = new_game(seed);
    let _raw = RawMode::on();
    loop {
        clear();
        game.print();
        if game.terminal_test(game.board) {
            println!("game over, final score {}", game.score);
            return;
        }
        println!("w/a/s/d or arrow keys to move, h to let the AI take over, q to quit");
        let m = match read_key() {
            Some(b'w') => Move::Up,
            Some(b'a') => Move::Left,
            Some(b's') => Move::Down,
            Some(b'd') => Move::Right,
            Some(b'h') => {
                drop(_raw); // back to a normal terminal, so ctrl+c can stop the AI
                return watch(game, "eval_macroxue", DEPTH, eval_macroxue);
            }
            Some(b'q') | Some(3) | None => return, // 3 = ctrl+c, which raw mode delivers as a key
            _ => continue,
        };
        let (b, s) = game.result(game.board, m);
        if b != game.board {
            game.board = b;
            game.score += s;
            game.spawn_random(); // only spawn if the move did something
        }
    }
}

// expectimax_solver::play from `game`'s current board, redrawing it in place after every move
fn watch(mut game: Game, name: &str, depth: u32, eval: impl Fn(u64) -> f64) {
    let (mut moves, start) = (0, Instant::now());
    loop {
        clear();
        println!("{name}, depth {depth}: move {moves}, score {}, {:.1}s", game.score, start.elapsed().as_secs_f64());
        game.print();
        let Some(m) = best_move(&game, game.board, depth, &eval, CUTOFF) else { break };
        let (b, s) = game.result(game.board, m);
        game.board = b;
        game.score += s;
        game.spawn_random();
        moves += 1;
    }
    println!("game over after {moves} moves, score {}", game.score);
}

// clear the terminal so the board redraws in place
fn clear() {
    print!("\x1b[2J\x1b[H");
    std::io::stdout().flush().unwrap();
}

// One keypress, no Enter needed. Arrow keys (ESC [ A..D) come back as w/s/d/a.
fn read_key() -> Option<u8> {
    let mut stdin = std::io::stdin().lock();
    let mut b = [0u8; 1];
    stdin.read_exact(&mut b).ok()?;
    if b[0] != 0x1b {
        return Some(b[0]);
    }
    let mut seq = [0u8; 2];
    stdin.read_exact(&mut seq).ok()?;
    Some(match seq[1] {
        b'A' => b'w',
        b'B' => b's',
        b'C' => b'd',
        b'D' => b'a',
        _ => 0,
    })
}

// Key-at-a-time input while this is alive: no Enter, no echo; the terminal's old settings come back on drop.
// shortcut: shells out to `stty`, so Unix terminals only (Linux/WSL/macOS); use the crossterm crate for Windows.
struct RawMode(String);

impl RawMode {
    fn on() -> Self {
        let saved = stty(&["-g"]);
        // -isig: ctrl+c arrives as a key instead of killing us with the terminal still in raw mode
        stty(&["-icanon", "-echo", "-isig", "min", "1"]);
        RawMode(saved)
    }
}

impl Drop for RawMode {
    fn drop(&mut self) {
        stty(&[self.0.trim()]);
    }
}

fn stty(args: &[&str]) -> String {
    // stty acts on its stdin, so it has to be our terminal
    let out = Command::new("stty").args(args).stdin(Stdio::inherit()).output().expect("can't run stty");
    String::from_utf8_lossy(&out.stdout).into_owned()
}
