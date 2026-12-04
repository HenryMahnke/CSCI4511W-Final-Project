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
`uv run expectimax_solver.py`
or to play on your own run
`uv run game2048.py`


to run the rust code:
the primary code that will be of interest(and the coolest) to run is running 
`cargo run --release`
this runs `main.rs` it will prompt you with a menu to play it yourself, watch the ai play it (with the best tuned parameters that we have that is still feasible to run on most hardware) and shows you the game in real time

the experiments are packaged as separate binaries that can be run as follows:

in the paper there is reference the empirical number of leaves at each layer. To validate this experiment you may run 
`cargo run --release --bin leaves`

to run the evaluation function sweep which produces the results for the different games, and determining the scores and statistics associated with the evaluation functions, run 
`cargo run --release --bin evaluation_function_sweep`

as a side experiment we experimented with the meta optimization framework of feature tuning through cmaes, which tunes the weights of different objective function to maximize score.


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
