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
`cargo run --release --bin cmaes_tune`

