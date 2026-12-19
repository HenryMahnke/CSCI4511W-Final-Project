// This file was written by Claude Opus 5.5, and reviewed.

// L1 data-cache hit rate of the Rust expectimax search, measured with the CPU's hardware counters.
// Companion to benchmark_speed.rs: same random games, same settings, but instead of timing each
// search it counts L1 data-cache loads and misses during that search only.
//
// The counters are switched on right before each search and off right after it, so building the
// lookup tables at startup and the random play between searches are not counted
// (running `perf stat` on the whole program would count them).
//
// Linux only: it uses the same kernel interface `perf` uses (perf_event_open), with no extra crates.
// Works in WSL2 when the kernel exposes the CPU counters (it does when `perf stat` works).
//
// Run: cargo run --release --bin benchmark_l1

use final_project::eval_functions::EVALS;
use final_project::expectimax_solver::{Eval, best_move_counted};
use final_project::game::{Game, seed_state};
use std::fs::File;
use std::io::Read;
use std::os::fd::{AsRawFd, FromRawFd};

const GAMES: u64 = 10; // random games per eval function
const DEPTH: u32 = 2; // search depth, same as benchmark_speed
const CUTOFF: f64 = 1e-4; // same cutoff the rest of the project uses
const MAX_MOVES: u32 = 50; // stop each game after this many random moves, same as benchmark_speed

// ---------- hardware counters (Linux perf_event_open) ----------

unsafe extern "C" {
    fn syscall(number: i64, ...) -> i64;
    fn ioctl(fd: i32, request: u64, ...) -> i32;
}

const SYS_PERF_EVENT_OPEN: i64 = 298; // x86_64 syscall number
const PERF_TYPE_HW_CACHE: u32 = 3;
const L1_DATA_READ_ACCESS: u64 = 0; // cache L1D (0) | op read (0 << 8) | result access (0 << 16)
const L1_DATA_READ_MISS: u64 = 1 << 16; // cache L1D (0) | op read (0 << 8) | result miss (1 << 16)
const IOC_ENABLE: u64 = 0x2400;
const IOC_DISABLE: u64 = 0x2401;

// The first 64 bytes of the kernel's perf_event_attr struct (the original version, which kernels still accept).
#[repr(C)]
struct PerfEventAttr {
    kind: u32,
    size: u32,
    config: u64,
    sample_period: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup_events: u32,
    bp_type: u32,
    config1: u64,
}

// One hardware counter for this process, created switched off. Counts user-space code only,
// which is all an unprivileged program may count.
struct Counter(File);

impl Counter {
    fn open(config: u64) -> Counter {
        let attr = PerfEventAttr {
            kind: PERF_TYPE_HW_CACHE,
            size: size_of::<PerfEventAttr>() as u32,
            config,
            sample_period: 0,
            sample_type: 0,
            read_format: 0,
            flags: 1 | (1 << 5) | (1 << 6), // start disabled, exclude kernel, exclude hypervisor
            wakeup_events: 0,
            bp_type: 0,
            config1: 0,
        };
        // pid 0 = this process, cpu -1 = whichever core it runs on, no group, no flags
        let fd = unsafe { syscall(SYS_PERF_EVENT_OPEN, &attr as *const PerfEventAttr, 0, -1, -1, 0u64) };
        assert!(fd >= 0, "perf_event_open failed: {} (are hardware counters available?)", std::io::Error::last_os_error());
        Counter(unsafe { File::from_raw_fd(fd as i32) })
    }

    fn start(&self) {
        unsafe { ioctl(self.0.as_raw_fd(), IOC_ENABLE, 0) };
    }

    fn stop(&self) {
        unsafe { ioctl(self.0.as_raw_fd(), IOC_DISABLE, 0) };
    }

    // Total counted so far; it keeps adding up across start/stop pairs.
    fn total(&mut self) -> u64 {
        let mut bytes = [0u8; 8];
        self.0.read_exact(&mut bytes).expect("reading counter failed");
        u64::from_ne_bytes(bytes)
    }
}

// ---------- benchmark ----------

// Play one random game (same moves as benchmark_speed), counting L1 loads and misses during each search.
fn benchmark_one_game(eval: Eval, seed: u64, loads: &Counter, misses: &Counter) {
    let mut game = Game::new(seed); // spawns come from the game's own RNG
    game.spawn_random();
    game.spawn_random();
    let mut move_rng = seed_state(seed); // separate xorshift RNG for picking random moves

    for _ in 0..MAX_MOVES {
        let moves = game.actions(game.board);
        if moves.is_empty() {
            break; // game over
        }

        // count just the search, not the random play around it
        loads.start();
        misses.start();
        best_move_counted(&game, game.board, DEPTH, eval, CUTOFF);
        misses.stop();
        loads.stop();

        // make a random move and spawn a tile
        move_rng ^= move_rng << 13;
        move_rng ^= move_rng >> 7;
        move_rng ^= move_rng << 17;
        let m = moves[(move_rng % moves.len() as u64) as usize];
        game.board = game.result(game.board, m).0;
        game.spawn_random();
    }
}

fn main() {
    println!("Rust L1 data cache: {GAMES} random games per eval, depth {DEPTH}, cutoff {CUTOFF}, up to {MAX_MOVES} moves per game");
    println!("{:<20}{:>14}{:>12}{:>12}", "eval", "L1 loads", "L1 misses", "hit rate");
    let mut all_loads = 0;
    let mut all_misses = 0;
    for (name, eval) in EVALS {
        // evals build their lookup tables on first use; do that now so it isn't counted as search
        eval(0);
        // fresh counters per eval so each row only counts its own searches
        let mut loads = Counter::open(L1_DATA_READ_ACCESS);
        let mut misses = Counter::open(L1_DATA_READ_MISS);
        for seed in 1..=GAMES {
            benchmark_one_game(eval, seed, &loads, &misses);
        }
        let (l, m) = (loads.total(), misses.total());
        println!("{name:<20}{l:>14}{m:>12}{:>11.2}%", 100.0 * (1.0 - m as f64 / l as f64));
        all_loads += l;
        all_misses += m;
    }
    println!("{:<20}{all_loads:>14}{all_misses:>12}{:>11.2}%", "all evals", 100.0 * (1.0 - all_misses as f64 / all_loads as f64));
}
