# This file was written by Claude Opus 5.5

#!/usr/bin/env bash
# Resume the matched paper sweep, retaining all completed seeds.
set -euo pipefail
cd "$(dirname "$0")"
out=results/paper
mkdir -p "$out"
exec 9>>"$out/paper.lock"
flock -n 9 || { echo "Paper sweep already running." >&2; exit 1; }
# Retire the links used by the sweep that was running during the rename.
if [[ $(readlink results/paper_pilot || true) == paper ]]; then
    unlink results/paper_pilot
fi
if [[ $(readlink plot_pilot.py || true) == plot_paper.py ]]; then
    unlink plot_pilot.py
fi
cargo build --release --locked --bin final_sweep
# Use the finished standalone optimizer journal to recover the full-precision fit.
if [[ ! -f "$out/macro_d4.fit" ]]; then
    journal=backup/old/results/cmaes/macro_d4_n50_s24301_c0.0001_sigma0.3.log
    [[ $(wc -l < "$journal") == 16001 ]] || { echo "Incomplete D4 journal" >&2; exit 1; }
    if [[ ! -f "$out/macro_d4.training" ]]; then
        cp "$journal" "$out/macro_d4.training"
    fi
    cmp "$journal" "$out/macro_d4.training"
    target/release/final_sweep train --depth 4 --output "$out"
fi
evals=eval_empty_tiles,eval_empty_mono,eval_mono_penalty,eval_tuned,eval_macroxue,macro_d2,macro_d4
# Primitive single-feature baselines, same seeds and games; finished cells above resume instantly.
evals+=,eval_none,eval_greedy,eval_uniformity,eval_monotonicity,eval_snake,eval_empty_edge
for d in {1..8}; do
    stage=main
    if (( d >= 7 )); then stage=deep; fi
    nice -n 12 target/release/final_sweep "$stage" --depth "$d" --games 50 \
        --threads 12 --evals "$evals" --output "$out"
    if (( d >= 3 )) && [[ ! -f "$out/d$((d+1))/macro_d4.csv" ]]; then
        .venv/bin/python python_code/plot_paper.py
    fi
done
