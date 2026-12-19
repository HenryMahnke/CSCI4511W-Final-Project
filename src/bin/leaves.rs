// This file was written by Claude Opus 5.5, and reviewed.

// This file calculates statistics related to how many leaves are actually
// explored in reality when running our expectimax algorithm, with the cutoff 
// Typical expectimax balloons to an insane number of leaves that need to be 
// evaluated. With the cutoff, this number is reduced signifantly, but by how much?
// this lets us evaluate how feasible it is to continue scaling depth and design experiments
// `cargo run --release --bin leaves`; edit the settings below to change the run.

use final_project::eval_functions::eval_snake;

const GAMES: u64 = 10; // games per depth
const MAX_DEPTH: u32 = 8; // runs every depth 1..=MAX_DEPTH
const CUTOFF: f64 = 1e-4; // same as the sweep

fn main() {
    run_leaves(GAMES, MAX_DEPTH, CUTOFF);
}

// Leaves expectimax scores per move with eval_snake: `games` games (seeds 1..=games) at each depth
// 1..=max_depth on all cores. Each run gets its own folder, so earlier runs are never overwritten:
//   results/leaves/<start time>/g<games>_d1-<max_depth>.csv  one row per move, appended as each game finishes
//   results/leaves/<start time>/run_info.txt                 settings, start/finish time, and the summary table
// The summary (per depth, next to the worst case (8n)^d with n = 8) is also printed.
fn run_leaves(games: u64, max_depth: u32, cutoff: f64) {
    use std::io::Write;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    // deepest first, so the slowest games start right away
    let jobs: Vec<(u32, u64)> = (1..=max_depth).rev().flat_map(|d| (1..=games).map(move |s| (d, s))).collect();
    let started = final_project::expectimax_solver::timestamp();
    let dir = format!("{}/results/leaves/{started}", env!("CARGO_MANIFEST_DIR"));
    std::fs::create_dir_all(&dir).expect("can't create results/leaves");
    // settings go in first, so a run that gets killed still says what it was
    let info_path = format!("{dir}/run_info.txt");
    let mut info = std::fs::File::create(&info_path).unwrap_or_else(|e| panic!("can't create {info_path}: {e}"));
    writeln!(info, "started: {started}\neval: eval_snake\ngames per depth: {games}\ndepths: 1..={max_depth}\ncutoff: {cutoff}\n").unwrap();
    let path = format!("{dir}/g{games}_d1-{max_depth}.csv");
    let mut file = std::fs::File::create(&path).unwrap_or_else(|e| panic!("can't create {path}: {e}"));
    writeln!(file, "depth,seed,move,leaves").unwrap();
    let out = Mutex::new((file, Vec::new())); // (csv, (depth, leaves per move) per game)
    let next = AtomicUsize::new(0);
    let start = std::time::Instant::now();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while let Some(&(depth, seed)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let leaves = final_project::expectimax_solver::leaves_per_move(seed, depth, eval_snake, cutoff);
                    let mut o = out.lock().unwrap();
                    for (i, l) in leaves.iter().enumerate() {
                        writeln!(o.0, "{depth},{seed},{},{l}", i + 1).expect("csv write failed");
                    }
                    eprintln!("depth {depth}, seed {seed}: {} moves, {:.0}s elapsed", leaves.len(), start.elapsed().as_secs_f64());
                    o.1.push((depth, leaves));
                }
            });
        }
    });
    let done = out.into_inner().unwrap().1;
    // the table is built as text so it can be printed and saved to run_info.txt
    let mut table = String::from("depth   moves  mean leaves/move     median        max  worst case (n=8)\n");
    for d in 1..=max_depth {
        let mut all: Vec<u64> = done.iter().filter(|g| g.0 == d).flat_map(|g| g.1.iter().copied()).collect();
        all.sort();
        let mean = all.iter().sum::<u64>() as f64 / all.len() as f64;
        let (median, max) = (all[all.len() / 2], all[all.len() - 1]);
        table += &format!("{d:>5}  {:>6}  {mean:>16.0}  {median:>9}  {max:>9}  {:>16.1e}\n", all.len(), 64f64.powi(d as i32));
    }
    println!("cutoff {cutoff}, {games} games per depth, saved {path}");
    print!("{table}");
    write!(info, "{table}").unwrap();
    writeln!(info, "\nfinished: {}", final_project::expectimax_solver::timestamp()).unwrap();
    writeln!(info, "took: {:.0}s", start.elapsed().as_secs_f64()).unwrap();
}
