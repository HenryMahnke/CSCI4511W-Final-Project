# Paper experiment: evaluators × search depth

Raw data behind the paper's figures. Every evaluator plays the **same 50 game seeds
(100001–100050)** at every search depth **D1–D8** with expectimax, so each comparison
between evaluators is paired by seed.

## Setup

| Setting | Value |
|---|---|
| Search | expectimax, chance-node probability cutoff 0.0001 |
| Depths | 1–8 (`main` stage for D1–D6, `deep` stage for D7–D8) |
| Games per cell | 50, seeds 100001–100050 |
| Workers | 12 threads, `nice -n 12`, release build |
| Code | commit `45994f5` plus the working tree; exact copies of the source are snapshotted here (`*.rs`, `Cargo.lock`), and the runner refuses to resume if they differ |

`settings.txt` records the seed, cutoff, threads and build. `runs.log` records each
invocation with timestamp, git revision and arguments.

## Evaluators

**Main ones (the paper's original seven, plus Xiao & Morávek)**

| Name | Description | Parameters |
|---|---|---|
| `macro_d4` | Macroxue evaluator fit by CMA-ES at depth 4 | `macro_d4.fit` / `.params` |
| `macro_d2` | Macroxue evaluator fit by CMA-ES at depth 2 | `macro_d2.params` |
| `eval_macroxue` | Macroxue evaluator with its original parameters | `eval_macroxue.params` |
| `eval_xiao_moravek` | Xiao and Morávek's heuristic (nneonneo/2048-ai), their CMA-ES weights; played by the former `src/bin/xiao_moravek.rs` (now removed) with the same seeds, cutoff and threads | weights in `src/bin/final_sweep.rs` |
| `eval_tuned` | Six-feature weighted sum, weights fit by CMA-ES | `eval_tuned.params` |
| `eval_empty_mono` | Empty cells + monotonicity (weights 1 : 5) | |
| `eval_mono_penalty` | Rank-scaled monotonicity penalty | |
| `eval_empty_tiles` | Number of empty cells | |

**Single-feature baselines (added later, same setup)**

| Name | Description |
|---|---|
| `eval_empty_edge` | Empty cells + share of tile value on the edges |
| `eval_snake` | Snake-shaped positional weights (ratio 4) |
| `eval_monotonicity` | Count of monotonic adjacent pairs in rows/columns |
| `eval_greedy` | Score implied by the board (merge score so far) |
| `eval_uniformity` | Sum of cubed counts of equal tiles |
| `eval_none` | Constant 0: search only, no heuristic |

Definitions are in `eval_functions.rs` in this directory.

### D4 fit training

`macro_d4.training` is the CMA-ES journal: 40 generations × 8 candidates × 50 games at
depth 4, cutoff 0.0001, σ 0.3, optimizer seed 24301 (16,000 games). Columns:
`generation, candidate, seed, score`. `macro_d4.fit` holds the full-precision mean taken
from it; `macro_d4.progress.log`, `macro_d4.replay.log` and `macro_d4.runs.log` are its logs.

## Files

```
d<depth>/<evaluator>.csv   one row per finished game
settings.txt, runs.log     run settings and invocations
progress.log               batch progress messages
*.params, *.fit            parameters each evaluator was run with
*.rs, Cargo.lock           source snapshot the games were played with
paper.lock                 lock file held by run_paper.sh while it runs
```

Columns in each game CSV:

| Column | Meaning |
|---|---|
| `seed` | game seed (same seeds across evaluators and depths) |
| `strategy` | evaluator name |
| `depth` | search depth |
| `cutoff` | probability cutoff |
| `score` | final game score |
| `max_tile` | largest tile reached |
| `moves` | moves played |
| `leaves` | evaluator calls (search leaves) over the whole game |
| `search_time_ms` | total search wall time for the game, in milliseconds |

Rows are appended as games finish, so they are not in seed order.

## Reproduce

From the project root:

```sh
./run_paper.sh                                  # run or resume the whole sweep (skips finished seeds)
.venv/bin/python python_code/plot_paper.py      # paper figures -> plots/paper/
.venv/bin/python python_code/plot_explore.py    # all-evaluator layouts -> plots/paper/explore/
```

Stop with Ctrl+C and rerun the same command to resume. A game that was interrupted
mid-play restarts from its seed. Keep this directory and the Rust source unchanged, or
the runner will refuse to resume.

## Xiao and Morávek evaluator

`d*/eval_xiao_moravek.csv` were played with the same setup as the rest of this folder: expectimax at D1–D8,
probability cutoff 0.0001, 50 games per depth on seeds 100001–100050, 12 threads, `nice -n 12`, release build,
and the same CSV columns. They were played by the former `src/bin/xiao_moravek.rs`, which has since been removed;
the evaluator now lives in `src/bin/final_sweep.rs` as `eval_xiao_moravek` and replays these games exactly.

The source snapshots (`*.rs`, `Cargo.lock`) in this folder are the code that ran the sweep, so they are kept as is. The current
sources differ (Xiao and Morávek were added to `final_sweep.rs`, and some comments changed), so `final_sweep` and `run_paper.sh` now refuse
to resume into this folder; the data is complete and `python_code/plot_paper.py` still regenerates every figure.

Evaluator and weights: `2048.cpp` in https://github.com/nneonneo/2048-ai (weights from commit a64d749).
Their own AI varies its search depth, max(3, distinct tiles − 2); here the depth is fixed, as for our other evaluators.
