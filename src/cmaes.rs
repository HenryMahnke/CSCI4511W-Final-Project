// CMA-ES (via the `cmaes` crate) to tune the feature weights of eval_weighted.
// Fitness = mean score over a batch of expectimax games.

use crate::eval_functions::{FEATURE_NAMES, Weights, eval_weighted};
use crate::expectimax_solver::play;
use ::cmaes::{CMAESOptions, DVector};
use std::sync::atomic::{AtomicU64, Ordering};

const N: usize = FEATURE_NAMES.len();

// Tune eval_weighted's weights: each candidate plays `games` games at `depth`, fitness = mean score.
// Every candidate in a generation gets the same seeds (fair comparison); each generation gets new ones
// so the weights don't overfit one set of spawns.
// Tuning games use seeds from TRAIN_SEEDS up, so they never overlap the sweep's `many`/`tuned` (seeds 1..=games).
const TRAIN_SEEDS: u64 = 1 << 32;

// `seed` drives CMA-ES's own sampling; rerun with a few different ones to see if the weights agree.
pub fn tune(gens: u64, games: u64, depth: u32, cutoff: f64, seed: u64) -> Weights {
    // the crate scores one candidate at a time and doesn't pass the generation, so we share it here
    let generation = AtomicU64::new(0);
    // progress: games finished out of all games in the run (set once the population size is known)
    let games_done = AtomicU64::new(0);
    let games_total = AtomicU64::new(0);
    let start = std::time::Instant::now();
    let fitness = |x: &DVector<f64>| -> f64 {
        let w: Weights = std::array::from_fn(|i| x[i]);
        let g = generation.load(Ordering::Relaxed);
        let mut total = 0;
        for i in 0..games {
            total += play(TRAIN_SEEDS + g * games + i, depth, |b| eval_weighted(b, &w), cutoff, 0).0;
            let done = games_done.fetch_add(1, Ordering::Relaxed) + 1;
            print_progress(g, gens, done, games_total.load(Ordering::Relaxed), start);
        }
        -(total as f64 / games as f64) // CMA-ES minimizes
    };
    // start at eval_empty_mono (it is eval_weighted with these weights), the best hand-made eval
    let mut x0 = vec![0.0; N];
    (x0[0], x0[1]) = (1.0,5.0);
    let mut cma = CMAESOptions::new(x0, 0.5)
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
        if let Some(best) = cma.current_best_individual() {
            eprintln!(); // finish the progress line so the summary starts on its own line
            println!("gen {}/{gens}: best mean score {:.0}, best weights {}", g + 1, -best.value, show_dv(&best.point));
        }
        if let Some(end) = done {
            break end;
        }
    };
    println!("stopped: {:?}", end.reasons);
    let w: Weights = std::array::from_fn(|i| end.final_mean[i]);
    println!("final mean weights: {}", show(&w));
    let raw: Vec<String> = w.iter().map(|x| format!("{:.4}", x.abs())).collect();
    println!("validate: in src/bin/evaluation_function_sweep.rs set MODE = Mode::Tuned and");
    println!("    const TUNED_WEIGHTS: Weights = [{}];", raw.join(", "));
    w
}

// One progress line on stderr, redrawn in place: generation, games finished, time so far and time left.
fn print_progress(generation: u64, gens: u64, done: u64, total: u64, start: std::time::Instant) {
    let secs = start.elapsed().as_secs_f64();
    let left = secs / done as f64 * total.saturating_sub(done) as f64;
    let pct = 100.0 * done as f64 / total.max(1) as f64;
    eprint!("\rgen {}/{gens}: {done}/{total} games ({pct:.1}%), {secs:.0}s elapsed, ~{left:.0}s left   ", generation + 1);
}

fn show_dv(x: &DVector<f64>) -> String {
    show(&std::array::from_fn(|i| x[i]))
}

// |w| scaled to sum to 1: only the ratios matter, since expectimax picks the same move under any positive scale
fn show(w: &Weights) -> String {
    let total: f64 = w.iter().map(|x| x.abs()).sum();
    FEATURE_NAMES.iter().zip(w).map(|(name, x)| format!("{name}={:.3}", x.abs() / total)).collect::<Vec<_>>().join(" ")
}

