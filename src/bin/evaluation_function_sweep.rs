// The main experiment: play many expectimax games with each eval function, save the results to
// results/d<depth>/<start time>/<eval>.csv (plus run_info.txt) and plot them into plots/d<depth>/<start time>/.
// `cargo run --release --bin evaluation_function_sweep`; edit the settings below to change the run.

use final_project::eval_functions::*;
use final_project::expectimax_solver;

#[allow(dead_code)] // only the selected mode is constructed
enum Mode {
    Many,   // GAMES games per eval in EVALS at DEPTH, on all cores
    Tuned,  // like Many, for eval_weighted with TUNED_WEIGHTS; same seeds 1..=GAMES, so results pair game-by-game
    Rounds, // the progressive rounds in ROUNDS below (ignores GAMES and DEPTH)
}

const MODE: Mode = Mode::Many;
const GAMES: u64 = 10;
const DEPTH: u32 = 6;
// weights for Mode::Tuned, in FEATURE_NAMES order; cmaes_tune prints a line to paste here
const TUNED_WEIGHTS: Weights = [1.9554, 2.9800, 3.0688, 1.7790, 0.9941, 0.2539];
const CUTOFF: f64 = 1e-4; // skip branches less likely than this; 0.0 = exact (slow at depth)

fn main() {
    match MODE {
        Mode::Many => {
            run_batch(&EVALS, GAMES, DEPTH, CUTOFF);
        }
        Mode::Tuned => {
            TUNED.set(TUNED_WEIGHTS).unwrap();
            run_batch(&[("eval_tuned", eval_tuned)], GAMES, DEPTH, CUTOFF);
        }
        Mode::Rounds => run_rounds(&EVALS, CUTOFF),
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

// Run `games` games per eval at `depth` on all cores, then plot them.
// Each call gets its own folder, so earlier runs are never overwritten:
//   results/d<depth>/<start time>/<eval>.csv   one row per game
//   results/d<depth>/<start time>/run_info.txt settings, start/finish time, and each eval's summary
//   plots/d<depth>/<start time>/               the plots
// Returns each eval's results, in the same order as `evals`.
fn run_batch(evals: &[(&str, expectimax_solver::Eval)], games: u64, depth: u32, cutoff: f64) -> Vec<Results> {
    use std::io::Write;
    let root = env!("CARGO_MANIFEST_DIR");
    let started = expectimax_solver::timestamp();
    let results_dir = format!("{root}/results/d{depth}/{started}");
    let plots_dir = format!("{root}/plots/d{depth}/{started}");
    std::fs::create_dir_all(&results_dir).expect("can't create results dir");

    // settings go in first, so a run that gets killed still says what it was
    let info_path = format!("{results_dir}/run_info.txt");
    let mut info = std::fs::File::create(&info_path).unwrap_or_else(|e| panic!("can't create {info_path}: {e}"));
    let names: Vec<&str> = evals.iter().map(|e| e.0).collect();
    writeln!(info, "started: {started}").unwrap();
    writeln!(info, "evals: {}", names.join(", ")).unwrap();
    writeln!(info, "games per eval: {games}").unwrap();
    writeln!(info, "depth: {depth}").unwrap();
    writeln!(info, "cutoff: {cutoff}").unwrap();
    if let Some(w) = TUNED.get() {
        writeln!(info, "tuned weights ({}): {w:?}", FEATURE_NAMES.join(", ")).unwrap();
    }
    writeln!(info).unwrap();

    let start = std::time::Instant::now();
    let mut csvs = Vec::new();
    let mut all = Vec::new();
    for &(name, eval) in evals {
        let csv = format!("{results_dir}/{name}.csv");
        let eval_start = std::time::Instant::now();
        let results = expectimax_solver::run_many(name, eval, depth, cutoff, games, &csv);
        // each eval's summary is saved as soon as it finishes
        let summary = expectimax_solver::summarize(name, depth, cutoff, &results, eval_start.elapsed().as_secs_f64());
        write!(info, "{summary}").expect("run_info write failed");
        all.push(results);
        csvs.push(csv);
    }
    writeln!(info, "\nfinished: {}", expectimax_solver::timestamp()).unwrap();
    writeln!(info, "took: {:.0}s", start.elapsed().as_secs_f64()).unwrap();
    println!("saved {results_dir}");

    let status = std::process::Command::new("uv")
        .args(["run", "python", "plot_results.py"])
        .args(&csvs)
        .args(["--out", &plots_dir])
        .current_dir(root)
        .status();
    match status {
        Ok(s) if s.success() => {}
        // the CSVs are already saved, so a failed plot only needs a rerun of the script
        _ => eprintln!("plotting failed; rerun: uv run python plot_results.py {results_dir}/*.csv --out {plots_dir}"),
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
