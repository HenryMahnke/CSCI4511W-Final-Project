This is the final project for CSCI4511W

Tech stack: 
Languages, python, rust 

This project was developed in windows subsystem for linux on ubuntu 24.04, we provide no guarantees that the rust code will work properly on a system that is not linux (will likely work on mac, will probably not work on native windows, nor will all of the commands be the same on windows, you have been warned.)

Python: 
uses uv for package, and python version management, you will need this on your system in order to be able to run. Made by Astral (now owned by OpenAI) You can install this here: 
https://docs.astral.sh/uv/getting-started/installation/ 

to get started you will need to run `uv sync` in order for the dependencies and python to be downloaded.

Rust: 
This project uses rust, you will need rust on your system, at the start of each file that is executable there are instructions for how to run. You can otherwise find them below. 


to run the python version of the code simply: 
`uv run python_code/expectimax_solver.py`
or to play on your own run
`uv run python_code/game2048.py`


to run the rust code:
the primary code that will be of interest(and the coolest) to run is running 
`cargo run --release`
this runs `main.rs` it will prompt you with a menu to play it yourself, watch the ai play it (with the best tuned parameters that we have that is still feasible to run on most hardware) and shows you the game in real time

the experiments are packaged as separate binaries that can be run as follows:

in the paper there is reference the empirical number of leaves at each layer. To validate this experiment you may run 
`cargo run --release --bin leaves`

the evaluation function sweep, which produces the scores and statistics for every evaluation function in the paper, is `final_sweep`; see [Paper sweep](#paper-sweep) and [Final experiments](#final-experiments) below.

as a side experiment we experimented with the meta optimization framework of feature tuning through cmaes, which tunes the weights of different objective function to maximize score.


## Paper sweep

`./run_paper.sh` ran every evaluator at depths 1–8 with 50 matched seeds per evaluator and saved the games
in `results/paper/` (see its README). That sweep is complete; the sources have changed since, so the script
now refuses to resume into that folder (use a new `--output` for a fresh run).
Run `.venv/bin/python python_code/plot_paper.py` to regenerate the figures into `plots/paper/`.

## Final experiments

Build once from the repository root. The preview lists planned games before
subtracting any completed seeds. Running without arguments prints help.

```bash
cargo build --release --bin final_sweep
bin=target/release/final_sweep
$bin main --dry-run
$bin --list
```

For a quick check, keep pilot seeds and output separate from the final data.

```bash
$bin main --depth 2 --games 5 --seed-start 1 --output results/pilot
$bin report --output results/pilot
```

For the full experiment, run these stages in order. The deep stage is optional.
Use `uv sync` for the plotting dependencies.

```bash
$bin main
$bin report
$bin deep
$bin report
```

| Stage | Depth | Games per strategy | Strategies |
| --- | --- | --- | --- |
| main | 1, 2, 3 | 500 each | All 14 evaluators, plus random legal play once at D1 |
| main | 4, 5, 6 | 300, 200, 100 | All 14 evaluators |
| deep | 7, 8 | 50, 30 | Empty + mono, mono penalty, Macroxue, tuned weighted, D2-tuned Macroxue |

The main sweep schedules 29,900 games. Deep adds 400. The controls include
empty tiles alone, equal weights on all six features and a constant-zero
evaluator with deterministic tie-breaking. To run a subset, use for example
`$bin main --depth 4 --evals eval_empty_mono,eval_macroxue --games 100`.
Running the full stage later fills missing games. Smaller requests leave
existing rows in place and reports include every saved game.

### Tuning and transfer

`eval_tuned` uses the six fixed weights from the original sweep, and
`macro_d2` uses the four D2 values recorded in `results_for_macroxue.md`.
To refit `macro_d2`, run `$bin train --depth 2` **before** main in a new output directory.
For the transfer experiment with the supplied D2 fit, run the following.

```bash
$bin train --depth 1
$bin train --depth 3
$bin train --depth 4
$bin transfer
$bin report
```

Training defaults to 50 games per candidate and 40 generations for Macroxue
or 100 for weighted features. Use `--gens`, `--games` and `--optimizer-seed`
to override them. Use a separate `--output` for each independent fit.
Training seeds start at 2^32. A completed fit is saved automatically.
Transfer evaluates
all four fits and original Macroxue at D1–D6, sharing completed cells with main.

### Resuming CMA-ES

Press Ctrl+C to stop. Repeat the same command with the same output directory
to resume either tuner. Increase the total generation target to extend a run.

```bash
$bin train --depth 4 --gens 40
$bin train --depth 4 --gens 80
```

The second command targets 80 generations total. Normal CMA-ES stopping
criteria still apply. Extend a fit before using that strategy in a sweep.
Once evaluation has recorded its parameters, the directory keeps them fixed.

Keep the `*.training` log and the rest of the output directory together.
Each game appends its score, generation, exact candidate bits and game seed.
On restart the seeded optimizer rebuilds its state using those scores.
Only unfinished games need to run again. While a `.pending` marker exists,
evaluation of that fit is blocked until training finishes. Keep the same
source, seed, depth, games per candidate and cutoff. Older runs without
checkpoint logs cannot be resumed.

The standalone `cmaes_macroxue` binary also resumes
automatically using its own logs under `results/cmaes/`.

### Resuming and interpreting results

Results default to `results/final/d<depth>/<strategy>.csv`. Each completed
game is appended immediately. Rerun the same command after interruption.
The runner checks seeds, settings, source snapshots and parameter files,
and records commands and Git revisions in `runs.log`. Keep the same
`--threads` (default available CPUs), `--seed-start` (100001), build profile
and `--cutoff` (0.0001) within one output directory. Use a new directory
when changing these. The same seed gives common RNG inputs across strategies,
though boards and spawn locations can diverge.

`report` regenerates `summary/` from saved CSVs, including partial batches.
Check sample counts before publication. Scores and paired differences use
95% percentile bootstrap intervals (10,000 draws, fixed RNG seed).
`comparisons.csv` subtracts B from A on shared seeds only. Intervals are
per comparison without a multiple-testing adjustment. Tile reach uses 95%
Wilson intervals. Transfer percentages compare means on shared seeds.
Compute rates use total leaves, moves and elapsed decision time, excluding
game setup, applying moves and spawning. Parallel latency depends on CPU
contention and the boards visited. For fixed-board single-thread comparisons
see `cargo run --release --bin benchmark_speed`.

## Attribution

Due to the overall complexity of creating the game to be as efficient as possible, this repo was ported to rust (trying to learn rust, and hate c++ :) ) by claude code. The comments in the code are our attempt at understanding the code and the ways in which it achieved such speed ups, the likes of which are talked about in our report. During our preliminary work we implemented the 2048 game and expectimax solver in python, as well as the evaluation functions, which we developed in lockstep with the rust version so that this porting didn't take away from the primary learning objectives of implementing such algorithms. 
Additionally, claude optimized the evaluation functions from the python implementations so that we could maintain the speed at which the rest of the game is capable of operating. 

The prevailing thesis that this code was meant for was to develop and benchmark interesting evaluation functions, as well as explore just how much compute matters, which we demonstrate rigorously through our report, and that is directly relevant when you run the code on your own.

We again believe that this is fair and valid because the nature of the final project was "The project is not a programming assignments, it is a research project where you select a problem, solve it, and analyze the results." That is exactly what we do here. We hope you enjoy :)

The Rust bitboard game (`src/game.rs`) and the expectimax search (`src/expectimax_solver.rs`) are a port of
[nneonneo/2048-ai](https://github.com/nneonneo/2048-ai) by Robert Xiao, written in C++. Specifically:

- the board as one 64-bit integer of 4-bit cells holding log2 of each tile, and the `transpose` function
- moves done by lookup tables precomputed for all 65536 possible rows, with up/down reusing them through `transpose`
- the score formula `(rank - 1) * 2^rank` per tile
- the expectimax search: chance nodes that average over empty cells with 90% / 10% weights for a 2 / 4,
  the probability cutoff of 0.0001, and the cache of already-scored boards
- the rank^4 monotonicity penalty idea behind `eval_mono_penalty`

`eval_macroxue` (Rust and Python) reimplements the line-scoring heuristic of
[macroxue/2048-ai](https://github.com/macroxue/2048-ai) (`BuildScoreMap` and `Evaluate` in its `node.h`)
from its formula; none of its code is included. Its lookup tables are not reimplemented.

`eval_tablebase` (Rust and Python) ports the evaluation function of
[game-difficulty/2048EndgameTablebase](https://github.com/game-difficulty/2048EndgameTablebase)
(`TILE_WEIGHT_MAP`, `diffs_evaluation_func` and `AIPlayer::evaluate` in its `native_core/src/AIPlayer.cpp`,
GPL-3.0). Its endgame tables, big-tile masking, live score-table edits and `check_corner` are not included.

The evaluation functions otherwise, the CMA-ES tuning, the experiments and the Python version are our own.
The algorithm is explained in the author's Stack Overflow answer: https://stackoverflow.com/a/22498940/1204143

nneonneo/2048-ai is used under the MIT License:

```
MIT License

Copyright (c) 2014-2019 Robert Xiao <nneonneo@gmail.com> and contributors.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
