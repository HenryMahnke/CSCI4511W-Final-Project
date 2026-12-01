// This file calculates statistics related to how many leaves are actually
// explored in reality when running our expectimax algorithm, with the cutoff 
// Typical expectimax balloons to an insane number of leaves that need to be 
// evaluated. With the cutoff, this number is reduced signifantly, but by how much?
// this lets us evaluate how feasible it is to continue scaling depth and design experiments
// `cargo run --release --bin leaves -- <games> <max_depth>` (default 10 games, depths 1..=8).

use final_project::eval_functions::eval_snake;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let games: u64 = args.get(1).map_or(10, |s| s.parse().expect("games must be a number"));
    let max_depth: u32 = args.get(2).map_or(8, |s| s.parse().expect("max_depth must be a number"));
    let cutoff = 1e-4; // same as the sweep
    run_leaves(games, max_depth, cutoff);
}

// Leaves expectimax scores per move with eval_snake: `games` games (seeds 1..=games) at each depth
// 1..=max_depth on all cores. Each finished game is appended to results/leaves/g<games>_d1-<max_depth>.csv (one row per move),
// then a summary per depth is printed next to the worst case (8n)^d with n = 8.
fn run_leaves(games: u64, max_depth: u32, cutoff: f64) {
    use std::io::Write;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    // deepest first, so the slowest games start right away
    let jobs: Vec<(u32, u64)> = (1..=max_depth).rev().flat_map(|d| (1..=games).map(move |s| (d, s))).collect();
    // own folder, named by run size, so different sweeps don't overwrite each other
    let dir = format!("{}/results/leaves", env!("CARGO_MANIFEST_DIR"));
    std::fs::create_dir_all(&dir).expect("can't create results/leaves");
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
    println!("cutoff {cutoff}, {games} games per depth, saved {path}");
    println!("depth   moves  mean leaves/move     median        max  worst case (n=8)");
    for d in 1..=max_depth {
        let mut all: Vec<u64> = done.iter().filter(|g| g.0 == d).flat_map(|g| g.1.iter().copied()).collect();
        all.sort();
        let mean = all.iter().sum::<u64>() as f64 / all.len() as f64;
        let (median, max) = (all[all.len() / 2], all[all.len() - 1]);
        println!("{d:>5}  {:>6}  {mean:>16.0}  {median:>9}  {max:>9}  {:>16.1e}", all.len(), 64f64.powi(d as i32));
    }
}
