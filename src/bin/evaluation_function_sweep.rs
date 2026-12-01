// The main experiment: play many expectimax games with each eval function, save the results to
// results/d<depth>/<eval>.csv and plot them into plots/d<depth>/.
// `cargo run --release --bin evaluation_function_sweep -- many <games> <depth>`: <games> games per eval at <depth> on all cores
// `cargo run --release --bin evaluation_function_sweep -- tuned <games> <depth> <w1..w6>`: like `many`, for eval_weighted
//     with these weights; same seeds 1..=games as `many`, so the results pair game-by-game with the other evals
// `cargo run --release --bin evaluation_function_sweep -- rounds`: the progressive rounds in ROUNDS below

use final_project::eval_functions::*;
use final_project::expectimax_solver;

fn main() {
    let cutoff = 1e-4; // skip branches less likely than this; 0.0 = exact (slow at depth)
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("many") => {
            let games: u64 = args.get(2).map_or(1000, |s| s.parse().expect("games must be a number"));
            let depth: u32 = args.get(3).map_or(3, |s| s.parse().expect("depth must be a number"));
            run_batch(&EVALS, games, depth, cutoff);
        }
        Some("tuned") => {
            let games: u64 = args.get(2).map_or(1000, |s| s.parse().expect("games must be a number"));
            let depth: u32 = args.get(3).map_or(3, |s| s.parse().expect("depth must be a number"));
            let w: Vec<f64> = args.get(4..).unwrap_or_default().iter().map(|s| s.parse().expect("weights must be numbers")).collect();
            let w: Weights = w.try_into().unwrap_or_else(|_| panic!("need {} weights: {FEATURE_NAMES:?}", FEATURE_NAMES.len()));
            TUNED.set(w).unwrap();
            run_batch(&[("eval_tuned", eval_tuned)], games, depth, cutoff);
        }
        Some("rounds") => run_rounds(&EVALS, cutoff),
        _ => eprintln!("usage: evaluation_function_sweep many <games> <depth> | tuned <games> <depth> <w1..w6> | rounds"),
    }
}

type Results = Vec<(u64, u64, u64)>; // (seed, score, max tile) per game, from run_many

// Progressive rounds, each deeper than the last. Every eval plays round 1; an eval only plays the
// next round if, in this round, at least `pct`% of its games reached `tile`.
// (depth, games, tile, pct): the last round's bar is only reported, since nothing comes after it.
// Round 1's bar was checked on 48 games at depth 4: empty_mono and empty_edge clear it, greedy and
// monotonicity don't. Depth 8 runs ~12 moves/s per thread, so its 200 games take hours per eval.
const ROUNDS: [(u32, u64, u64, f64); 4] = [
    (8, 200, 2048, 90.0),
    (8, 300, 4096, 50.0),
    (8, 400, 8192, 10.0),
    (8, 500, 16384, 1.0),
];

// Run `games` games per eval at `depth` on all cores, save results/d<depth>/<eval>.csv,
// then plot them into plots/d<depth>/. Returns each eval's results, in the same order as `evals`.
fn run_batch(evals: &[(&str, expectimax_solver::Eval)], games: u64, depth: u32, cutoff: f64) -> Vec<Results> {
    let root = env!("CARGO_MANIFEST_DIR");
    let results_dir = format!("{root}/results/d{depth}");
    std::fs::create_dir_all(&results_dir).expect("can't create results dir");
    let mut csvs = Vec::new();
    let mut all = Vec::new();
    for &(name, eval) in evals {
        let csv = format!("{results_dir}/{name}.csv");
        all.push(expectimax_solver::run_many(name, eval, depth, cutoff, games, &csv));
        csvs.push(csv);
    }
    let status = std::process::Command::new("uv")
        .args(["run", "python", "plot_results.py"])
        .args(&csvs)
        .args(["--out", &format!("{root}/plots/d{depth}")])
        .current_dir(root)
        .status();
    match status {
        Ok(s) if s.success() => {}
        // the CSVs are already saved, so a failed plot only needs a rerun of the script
        _ => eprintln!("plotting failed; rerun: uv run python plot_results.py {results_dir}/*.csv --out plots/d{depth}"),
    }
    all
}

// % of games whose biggest tile was at least `tile`
fn reach_pct(results: &Results, tile: u64) -> f64 {
    100.0 * results.iter().filter(|r| r.2 >= tile).count() as f64 / results.len() as f64
}

fn run_rounds(evals: &[(&str, expectimax_solver::Eval)], cutoff: f64) {
    let mut alive: Vec<(&str, expectimax_solver::Eval)> = evals.to_vec();
    let mut log = Vec::new(); // one line per eval per round, printed together at the end
    for (round, &(depth, games, tile, pct)) in ROUNDS.iter().enumerate() {
        if alive.is_empty() {
            break;
        }
        let names: Vec<&str> = alive.iter().map(|e| e.0).collect();
        println!("\n=== round {}: depth {depth}, {games} games each: {} ===", round + 1, names.join(", "));
        let results = run_batch(&alive, games, depth, cutoff);
        let mut next = Vec::new();
        for (e, r) in alive.iter().zip(&results) {
            let got = reach_pct(r, tile);
            let passed = got >= pct;
            log.push(format!(
                "round {} (depth {depth}): {:<20} reached {tile} in {got:5.1}% (bar {pct}%) -> {}",
                round + 1,
                e.0,
                if !passed { "stopped" } else if round + 1 < ROUNDS.len() { "continues" } else { "passed final bar" }
            ));
            if passed {
                next.push(*e);
            }
        }
        alive = next;
    }
    println!("\n=== rounds summary ===");
    for line in &log {
        println!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_pct_counts_bigger_tiles_too() {
        let r = vec![(1, 0, 1024), (2, 0, 2048), (3, 0, 4096), (4, 0, 512)];
        assert_eq!(reach_pct(&r, 2048), 50.0); // the 4096 game also reached 2048
        assert_eq!(reach_pct(&r, 8192), 0.0);
    }
}
