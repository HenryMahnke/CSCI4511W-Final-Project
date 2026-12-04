// Tune eval_weighted's feature weights with CMA-ES (see src/cmaes.rs).
// `cargo run --release --bin cmaes_tune`; edit the settings below to change the run.
// Test the weights it prints with evaluation_function_sweep's Mode::Tuned.

const GENS: u64 = 100; // CMA-ES generations
const GAMES: u64 = 50; // games each candidate plays per generation; its fitness is their mean score
const DEPTH: u32 = 2; // expectimax depth for those games
const SEED: u64 = 0x5EED; // drives CMA-ES's own sampling; rerun with a few to see if the weights agree
const CUTOFF: f64 = 1e-4; // same as the sweep

fn main() {
    final_project::cmaes::tune(GENS, GAMES, DEPTH, CUTOFF, SEED);
}
