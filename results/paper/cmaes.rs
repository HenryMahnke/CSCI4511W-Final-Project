// CMA-ES (via the `cmaes` crate): tunes eval_weighted's feature weights, or eval_macroxue's constants.
// Fitness = mean score over a batch of expectimax games.

use crate::eval_functions::*;
use crate::game::Board;
use crate::expectimax_solver::play;
use ::cmaes::{CMAESOptions, DVector};
mod checkpoint;
use checkpoint::Journal;
use std::{fmt::Write, io, path::Path, sync::Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

const N: usize = FEATURE_NAMES.len();

// Tune eval_weighted's weights: each candidate plays `games` games at `depth`, fitness = mean score.
// Every candidate in a generation gets the same seeds (fair comparison); each generation gets new ones
// so the weights don't overfit one set of spawns.
// Tuning games use seeds from TRAIN_SEEDS up, so they never overlap the sweep's `many`/`tuned` (seeds 1..=games).
const TRAIN_SEEDS: u64 = 1 << 32;

// `seed` drives CMA-ES's own sampling; rerun with a few different ones to see if the weights agree.
pub fn tune(gens: u64, games: u64, depth: u32, cutoff: f64, seed: u64) -> Weights {
    let path = format!("results/cmaes/weighted_d{depth}_n{games}_s{seed}_c{cutoff}.log");
    let w = tune_checkpointed(gens, games, depth, cutoff, seed, Path::new(&path))
        .expect("weighted training failed");
    print_weights(w);
    w
}

pub fn tune_checkpointed(gens: u64, games: u64, depth: u32, cutoff: f64, seed: u64, path: &Path) -> io::Result<Weights> {
    // start at eval_empty_mono (it is eval_weighted with these weights), the best hand-made eval
    let mut x0 = vec![0.0; N];
    (x0[0], x0[1]) = (1.0, 5.0);
    let to_w = |x: &[f64]| -> Weights { std::array::from_fn(|i| x[i]) };
    let x = run(x0, 0.5, gens, games, depth, cutoff, seed, path, |x| show(&to_w(x)), |x| {
        let w = to_w(x);
        move |b| eval_weighted(b, &w)
    })?;
    Ok(to_w(&x))
}

fn print_weights(w: Weights) {
    println!("final mean weights: {}", show(&w));
    let raw: Vec<String> = w.iter().map(|x| format!("{:.4}", x.abs())).collect();
    println!("validate: in src/bin/evaluation_function_sweep.rs set MODE = Mode::Tuned and");
    println!("    const TUNED_WEIGHTS: Weights = [{}];", raw.join(", "));
}

// Tune eval_macroxue's constants. CMA-ES searches their logs: they stay positive, and one step size
// fits up_penalty (12) and the rest (1) alike. Starts at macroxue's own values.
pub fn tune_macroxue(gens: u64, games: u64, depth: u32, cutoff: f64, seed: u64, sigma: f64) -> MacroxueParams {
    let path = format!("results/cmaes/macro_d{depth}_n{games}_s{seed}_c{cutoff}_sigma{sigma}.log");
    let p = tune_macroxue_checkpointed(gens, games, depth, cutoff, seed, sigma, Path::new(&path))
        .expect("Macroxue training failed");
    let raw: Vec<String> = p.iter().map(|v| format!("{v:.4}")).collect();
    println!("validate: in src/bin/evaluation_function_sweep.rs set MODE = Mode::MacroxueTuned and");
    println!("    const MACROXUE_PARAMS: MacroxueParams = [{}];", raw.join(", "));
    p
}

pub fn tune_macroxue_checkpointed(gens: u64, games: u64, depth: u32, cutoff: f64, seed: u64, sigma: f64, path: &Path) -> io::Result<MacroxueParams> {
    let to_p = |x: &[f64]| -> MacroxueParams { std::array::from_fn(|i| x[i].exp()) };
    let show_p = |p: &MacroxueParams| {
        MACROXUE_PARAM_NAMES.iter().zip(p).map(|(n, v)| format!("{n}={v:.3}")).collect::<Vec<_>>().join(" ")
    };
    let x0 = MACROXUE_DEFAULT.iter().map(|v| v.ln()).collect();
    let x = run(x0, sigma, gens, games, depth, cutoff, seed, path, |x| show_p(&to_p(x)), |x| {
        let t = macroxue_table(&to_p(x)); // 65536 rows, built once per candidate
        move |b| eval_macroxue_with(b, &t)
    })?;
    let p = to_p(&x);
    println!("final mean params: {}", show_p(&p));
    Ok(p)
}

// The CMA-ES loop both tuners share: each candidate x plays `games` games at `depth` with eval_for(x),
// fitness = mean score. Every candidate in a generation gets the same seeds (fair comparison); each
// generation gets new ones so the result doesn't overfit one set of spawns. Returns the final mean.
#[allow(clippy::too_many_arguments)]
fn run<E: Fn(Board) -> f64>(
    x0: Vec<f64>,
    sigma: f64,
    gens: u64,
    games: u64,
    depth: u32,
    cutoff: f64,
    seed: u64,
    path: &Path,
    show: impl Fn(&[f64]) -> String,
    eval_for: impl Fn(&[f64]) -> E + Sync,
) -> io::Result<Vec<f64>> {
    if games == 0 || gens == 0 || gens > (u64::MAX - TRAIN_SEEDS) / games / 10 {
        return Err(io::Error::other("invalid training budget"));
    }
    let settings = format!("initial={x0:?} sigma={sigma} games={games} depth={depth} cutoff={cutoff} seed={seed}");
    let journal = Mutex::new(Journal::open(path, &settings, gens, games, x0.len())?);
    let restored = journal.lock().unwrap().count;
    // the crate scores one candidate at a time and doesn't pass the generation, so we share it here
    let generation = AtomicU64::new(0);
    // progress: games finished out of all games in the run (set once the population size is known)
    let games_done = AtomicU64::new(0);
    let games_total = AtomicU64::new(0);
    let start = std::time::Instant::now();
    let fitness = |x: &DVector<f64>| -> f64 {
        let g = generation.load(Ordering::Relaxed);
        let mut key = String::new();
        for value in x.iter() {
            write!(key, "{:016x}", value.to_bits()).unwrap();
        }
        let cached = journal.lock().unwrap().take(g, &key);
        let mut total: u64 = cached.iter().sum();
        if cached.len() as u64 != games {
            let eval = eval_for(x.as_slice());
            for i in cached.len() as u64..games {
                let game_seed = TRAIN_SEEDS + g * games + i;
                let score = play(game_seed, depth, &eval, cutoff, 0).0;
                if !journal.lock().unwrap().record(g, &key, game_seed, score) {
                    return f64::NAN;
                }
                total += score;
                let done = games_done.fetch_add(1, Ordering::Relaxed) + 1;
                print_progress(g, gens, done, games_total.load(Ordering::Relaxed), start, restored);
            }
        }
        -(total as f64 / games as f64) // CMA-ES minimizes
    };
    let mut cma = CMAESOptions::new(x0, sigma)
        .max_generations(gens as usize)
        .seed(seed)
        .build(&fitness)
        .expect("bad CMA-ES options");
    // every generation scores `lambda` candidates, each playing `games` games
    games_total.store(gens * cma.parameters().lambda() as u64 * games, Ordering::Relaxed);
    // step generation by generation (candidates run in parallel within one) so the seed counter can advance
    let end = loop {
        let done = cma.next_parallel();
        let g = generation.fetch_add(1, Ordering::Relaxed);
        journal.lock().unwrap().verify(g)?;
        if let Some(best) = cma.current_best_individual() {
            eprintln!(); // finish the progress line so the summary starts on its own line
            println!("gen {}/{gens}: best mean score {:.0}, best {}", g + 1, -best.value, show(best.point.as_slice()));
        }
        if let Some(end) = done {
            break end;
        }
    };
    println!("stopped: {:?}", end.reasons);
    journal.lock().unwrap().verify(u64::MAX)?;
    Ok(end.final_mean.as_slice().to_vec())
}

// One progress line on stderr, redrawn in place: generation, games finished, time so far and time left.
fn print_progress(generation: u64, gens: u64, done: u64, total: u64, start: std::time::Instant, restored: u64) {
    let secs = start.elapsed().as_secs_f64();
    let played = done;
    let done = done + restored;
    let left = secs / played as f64 * total.saturating_sub(done) as f64;
    let pct = 100.0 * done as f64 / total.max(1) as f64;
    eprint!("\rgen {}/{gens}: {done}/{total} games ({pct:.1}%), {secs:.0}s elapsed, ~{left:.0}s left   ", generation + 1);
}

// |w| scaled to sum to 1: only the ratios matter, since expectimax picks the same move under any positive scale
fn show(w: &Weights) -> String {
    let total: f64 = w.iter().map(|x| x.abs()).sum();
    FEATURE_NAMES.iter().zip(w).map(|(name, x)| format!("{name}={:.3}", x.abs() / total)).collect::<Vec<_>>().join(" ")
}

