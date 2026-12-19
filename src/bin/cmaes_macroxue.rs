// This file was written by Claude Opus 5.5, and reviewed.

// To run: `cargo run --release --bin cmaes_macroxue`; 
// edit the settings below to change the run.

const GENS: u64 = 40; // CMA-ES generations (8 candidates each for 4 params)
const GAMES: u64 = 50; // games each candidate plays per generation; its fitness is their mean score
const DEPTH: u32 = 4; // expectimax depth for those games
const SIGMA: f64 = 0.3; // starting step in log space: about +-35% on each constant
const SEED: u64 = 0x5EED; // drives CMA-ES's own sampling; rerun with a few to see if the params agree
const CUTOFF: f64 = 1e-4; // same as the sweep

fn main() {
    final_project::cmaes::tune_macroxue(GENS, GAMES, DEPTH, CUTOFF, SEED, SIGMA);
}
