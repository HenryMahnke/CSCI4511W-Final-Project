// CMA-ES (via the `cmaes` crate) to tune the feature weights of eval_weighted.
// Fitness = mean score over a batch of expectimax games.

use crate::eval_functions::{EMPTY_MONO_W, FEATURE_NAMES, Weights, eval_weighted};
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
    let fitness = |x: &DVector<f64>| -> f64 {
        let w: Weights = std::array::from_fn(|i| x[i]);
        let g = generation.load(Ordering::Relaxed);
        let total: u64 = (0..games).map(|i| play(TRAIN_SEEDS + g * games + i, depth, |b| eval_weighted(b, &w), cutoff, 0).0).sum();
        -(total as f64 / games as f64) // CMA-ES minimizes
    };
    // start at eval_empty_mono (it is eval_weighted with these weights), the best hand-made eval
    let mut x0 = vec![0.0; N];
    (x0[0], x0[1]) = EMPTY_MONO_W;
    let mut cma = CMAESOptions::new(x0, 0.5)
        .max_generations(gens as usize)
        .seed(seed)
        .build(&fitness)
        .expect("bad CMA-ES options");
    // step generation by generation (candidates run in parallel within one) so the seed counter can advance
    let end = loop {
        let done = cma.next_parallel();
        let g = generation.fetch_add(1, Ordering::Relaxed);
        if let Some(best) = cma.current_best_individual() {
            println!("gen {g}: best mean score {:.0}, best weights {}", -best.value, show_dv(&best.point));
        }
        if let Some(end) = done {
            break end;
        }
    };
    println!("stopped: {:?}", end.reasons);
    let w: Weights = std::array::from_fn(|i| end.final_mean[i]);
    println!("final mean weights: {}", show(&w));
    let raw: Vec<String> = w.iter().map(|x| format!("{:.4}", x.abs())).collect();
    println!("validate with: cargo run --release --bin evaluation_function_sweep -- tuned <games> <depth> {}", raw.join(" "));
    w
}

fn show_dv(x: &DVector<f64>) -> String {
    show(&std::array::from_fn(|i| x[i]))
}

// |w| scaled to sum to 1: only the ratios matter, since expectimax picks the same move under any positive scale
fn show(w: &Weights) -> String {
    let total: f64 = w.iter().map(|x| x.abs()).sum();
    FEATURE_NAMES.iter().zip(w).map(|(name, x)| format!("{name}={:.3}", x.abs() / total)).collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_finds_ill_conditioned_minimum() {
        // ellipsoid centered at (1, 2, 3, ...), axes scaled up to 1000x apart: needs the covariance to adapt
        let f = |x: &DVector<f64>| -> f64 {
            (0..N).map(|i| 1000f64.powf(i as f64 / (N - 1) as f64) * (x[i] - (i + 1) as f64).powi(2)).sum()
        };
        let end = CMAESOptions::new(vec![0.0; N], 1.0).max_generations(400).seed(7).build(f).unwrap().run();
        for i in 0..N {
            assert!((end.final_mean[i] - (i + 1) as f64).abs() < 1e-3, "{:?}", end.final_mean);
        }
    }
}
