//This file was written by Claude Opus 5.5 and reviewed

// Evaluation functions for the expectimax leaves: each scores a board, higher = better.

use crate::game::{self, Board, transpose};
use std::sync::{LazyLock, OnceLock};

const EMPTY_MONO_W: (f64,f64) = (1.0, 5.0);
// Evals run at every leaf of the search, so the row-based ones read precomputed per-row tables:
// one entry for each of the 65536 possible rows, built on first use.
fn row_table<T>(f: impl Fn([u64; 4]) -> T) -> Vec<T> {
    (0..65536u64)
        .map(|r| f([r & 0xF, (r >> 4) & 0xF, (r >> 8) & 0xF, r >> 12]))
        .collect()
}

fn rows(board: Board) -> [usize; 4] {
    [0, 1, 2, 3].map(|r| ((board >> (16 * r)) & 0xFFFF) as usize)
}

fn tile(k: u64) -> u32 {
    if k == 0 { 0 } else { 1 << k }
}

// greedy score of a row: sum of (k-1)*2^k over its tiles
static GREEDY_ROW: LazyLock<Vec<u32>> = LazyLock::new(|| {
    row_table(|c| {
        c.iter()
            .filter(|&&k| k > 1)
            .map(|&k| ((k - 1) << k) as u32)
            .sum()
    })
});
// monotonic pairs in a line (0..3), for whichever direction fits better
fn mono_line(c: [u64; 4]) -> u8 {
    let up = (0..3).filter(|&i| c[i] <= c[i + 1]).count();
    let down = (0..3).filter(|&i| c[i] >= c[i + 1]).count();
    up.max(down) as u8
}
static MONO_ROW: LazyLock<Vec<u8>> = LazyLock::new(|| row_table(mono_line));
// merges a slide along this line would make: drop the gaps, then pair equal neighbours left to right
// like the game does ([2,2,2,2] -> 2, [2,2,2] -> 1, [2,0,2,0] -> 1)
fn merges_line(c: [u64; 4]) -> u8 {
    let tiles: Vec<u64> = c.into_iter().filter(|&k| k != 0).collect();
    let (mut i, mut n) = (0, 0);
    while i + 1 < tiles.len() {
        if tiles[i] == tiles[i + 1] {
            n += 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    n
}
static MERGE_ROW: LazyLock<Vec<u8>> = LazyLock::new(|| row_table(merges_line));
// Rank-scaled non-monotonicity of a line: each step against the line's better direction costs
// rank_a^P - rank_b^P (rank = log2 of the tile), so a 1024 out of order costs far more than a 4.
// P = MONO_POW sets how fast the cost grows with rank; 1 = plain rank gap.
pub const MONO_POW: f64 = 4.0;
fn mono_penalty_line(c: [u64; 4]) -> f64 {
    let r = c.map(|k| (k as f64).powf(MONO_POW));
    let (mut up, mut down) = (0.0, 0.0); // cost of breaking a rising / falling order
    for i in 0..3 {
        if r[i] > r[i + 1] {
            up += r[i] - r[i + 1]
        } else {
            down += r[i + 1] - r[i]
        }
    }
    f64::min(up, down)
}
static MONO_PENALTY_ROW: LazyLock<Vec<f64>> = LazyLock::new(|| row_table(mono_penalty_line));
// a line's penalty is at most half its total |rank^P| change, 3 * 15^P / 2; 8 lines on the board
static MONO_PENALTY_MAX: LazyLock<f64> = LazyLock::new(|| 8.0 * 1.5 * 15f64.powf(MONO_POW));

// Composite table: a board row's whole contribution (its empty cells + its monotonicity) in one lookup.
// Columns only add monotonicity, since their empty cells were already counted in the rows.
static EMPTY_MONO_ROW: LazyLock<Vec<f64>> = LazyLock::new(|| {
    row_table(|c| {
        let empty = c.iter().filter(|&&k| k == 0).count() as f64;
        EMPTY_MONO_W.0 * empty / 16.0 + EMPTY_MONO_W.1 * mono_line(c) as f64 / 24.0
    })
});
static EMPTY_MONO_COL: LazyLock<Vec<f64>> =
    LazyLock::new(|| row_table(|c| EMPTY_MONO_W.1 * mono_line(c) as f64 / 24.0));
// total tile value in a row, and the value of just its two end cells (the edge cells of a middle row)
static VALUE_ROW: LazyLock<Vec<u32>> =
    LazyLock::new(|| row_table(|c| c.iter().map(|&k| tile(k)).sum()));
static ENDS_ROW: LazyLock<Vec<u32>> = LazyLock::new(|| row_table(|c| tile(c[0]) + tile(c[3])));

// sweep different evaluation functions
//
//

// S: tiles should line up from largest to smallest along a snake path that winds through the board
// from the top-left corner: row 0 left->right, row 1 right->left, row 2 left->right, row 3 right->left.
// Unlike M, this keeps the order going across rows (the end of one row continues into the next),
// so the board fills like one long monotonic chain that ends in a corner.
// Each cell's tile value is weighted by SNAKE_RATIO^-(its place on the path), the sum divided by the
// board's total tile value: 1.0 = everything in the corner, smaller as value sits further down the path.
// One fixed corner: tried against "best of all 8 corners/directions" on 200 depth-3 games, the fixed
// corner scored at least as well (86k vs 74k mean at ratio 4) and runs ~2x faster. Ratios 2, 3, 4, 8
// were all within noise of each other; 4 was best measured.
pub const SNAKE_RATIO: f64 = 4.0;

static SNAKE_W: LazyLock<[f64; 16]> = LazyLock::new(|| {
    let mut w = [0.0; 16];
    for i in 0..16 {
        let (r, c) = (i / 4, if (i / 4) % 2 == 0 { i % 4 } else { 3 - i % 4 }); // i-th cell along the snake
        w[4 * r + c] = SNAKE_RATIO.powi(-(i as i32));
    }
    w
});

pub fn eval_snake(board: game::Board) -> f64 {
    let w = &*SNAKE_W;
    let (mut weighted, mut total) = (0.0, 0.0);
    for i in 0..16 {
        let v = tile((board >> (4 * i)) & 0xF) as f64;
        weighted += w[i] * v;
        total += v;
    }
    if total == 0.0 { 0.0 } else { weighted / total }
}
// G: the score it took to build this board. A tile 2^k made from 2s earned (k-1)*2^k,
// so the gap between two boards is exactly the merge score between them (a spawned 4 adds a constant 4).
pub fn eval_greedy(board: game::Board) -> f64 {
    rows(board).iter().map(|&r| GREEDY_ROW[r] as f64).sum()
}

// U = sum over values v of (n_v)^3, n_v = number of cells holding v.
// Empty cells are not a value, so they're left out (otherwise U mostly rewards empty cells).
pub fn eval_uniformity(board: game::Board) -> f64 {
    let mut n = [0u32; 16];
    for i in 0..16 {
        n[((board >> (4 * i)) & 0xF) as usize] += 1;
    }
    n[1..].iter().map(|&c| (c * c * c) as f64).sum()
}

// M: for each of the 4 rows and 4 columns, count the adjacent pairs that agree with the line's
// better direction (non-decreasing or non-increasing; equal pairs fit both). 3 per line, 24 = fully monotonic.
pub fn eval_monotonicity(board: game::Board) -> f64 {
    // columns are the rows of the transposed board; fetch the table once (per-lookup access was 5x slower)
    let t = &*MONO_ROW;
    let lines = rows(board).into_iter().chain(rows(transpose(board)));
    lines.map(|r| t[r] as u32).sum::<u32>() as f64
}
// N: 1 - (rank-scaled non-monotonicity over rows and columns) / its max, so 0..1 and >= 0 like the
// others (max_value's lost game is 0); unlike M, out-of-order big tiles are penalized much more than small.
pub fn eval_mono_penalty(board: game::Board) -> f64 {
    let t = &*MONO_PENALTY_ROW;
    let lines = rows(board).into_iter().chain(rows(transpose(board)));
    1.0 - lines.map(|r| t[r]).sum::<f64>() / *MONO_PENALTY_MAX
}
// Potential merges: for each row and column, how many merges a slide along it would make.
// Both directions along a line merge the same number of times, so each line counts once: 0..16.
pub fn eval_mergeable_tiles(board: game::Board) -> f64 {
    let t = &*MERGE_ROW;
    let lines = rows(board).into_iter().chain(rows(transpose(board)));
    lines.map(|r| t[r] as u32).sum::<u32>() as f64
}
// E: more empty cells is better; the search picks the move(s) that leave the most
pub fn eval_empty_tiles(board: game::Board) -> f64 {
    game::Game::count_empty(board) as f64
}
// E + M, each scaled to 0..1 by its max (16 empty cells, 24 monotonic pairs) so neither drowns the other;
// weights in EMPTY_MONO_W. 8 lookups: 4 rows from the composite table, 4 columns from the mono-only one.
pub fn eval_empty_mono(board: game::Board) -> f64 {
    let (rt, ct) = (&*EMPTY_MONO_ROW, &*EMPTY_MONO_COL);
    let [a, b, c, d] = rows(board);
    let [e, f, g, h] = rows(transpose(board));
    rt[a] + rt[b] + rt[c] + rt[d] + ct[e] + ct[f] + ct[g] + ct[h]
}
// Empty cells + large tiles on the edges. Edge part = share of the total tile value sitting on the
// 12 edge cells, so one big tile on an edge outweighs many small ones. Both parts are 0..1.
pub fn eval_empty_edge(board: game::Board) -> f64 {
    let [r0, r1, r2, r3] = rows(board);
    let total = (VALUE_ROW[r0] + VALUE_ROW[r1] + VALUE_ROW[r2] + VALUE_ROW[r3]) as f64;
    // edge cells: all of the top and bottom rows, plus the two ends of each middle row
    let edge = (VALUE_ROW[r0] + VALUE_ROW[r3] + ENDS_ROW[r1] + ENDS_ROW[r2]) as f64;
    let edge_share = if total == 0.0 { 0.0 } else { edge / total };
    eval_empty_tiles(board) / 16.0 + edge_share
}
// Heuristic from macroxue/2048-ai (node.h, BuildScoreMap + Evaluate), reimplemented here from its formula.
// Rewards every row and column for decreasing away from the top-left corner. With t(r) = r * 2^r for a
// tile of rank r, a line [c0, c1, c2, c3] (c0 = left end for rows, top end for columns) scores
//   t(c0) + for each neighbour pair (a, b):  a >= b ? a + b : (a - b) * 12   (+ a more if a == b)
// so steps down earn points, steps up cost 12x their size, and equal neighbours get a merge bonus.
// the rak of the tile is its exponent ex: 2:1, 8:3 2048:11
// t(r) is the weights of that tile, so larger tiles are more important/have more weight
// t(c0) is the anchor, rows read left to right, and columns read top to bottom
// so all big tiles are 
//
// The constants are tunable (cmaes::tune_macroxue): with the step-down reward fixed at 1 (only ratios matter),
//   t(r) = r^rank_pow * 2^r,  step up costs up_penalty * (b - a),  merge bonus merge * a,  anchor corner * t(c0).
pub const MACROXUE_PARAM_NAMES: [&str; 4] = ["up_penalty", "merge", "corner", "rank_pow"];
pub type MacroxueParams = [f64; 4];
pub const MACROXUE_DEFAULT: MacroxueParams = [12.0, 1.0, 1.0, 1.0];

fn macroxue_line(c: [u64; 4], p: &MacroxueParams) -> f64 {
    let [up_penalty, merge, corner, rank_pow] = *p;
    let t = c.map(|r| if r == 0 { 0.0 } else { (r as f64).powf(rank_pow) * (1u64 << r) as f64 });
    let mut score = corner * t[0];
    for i in 0..3 {
        let (a, b) = (t[i], t[i + 1]);
        score += if a >= b { a + b } else { (a - b) * up_penalty };
        if a == b {
            score += merge * a;
        }
    }
    score
}
// Their score can go negative, but our search scores a lost game 0 and needs evals >= 0, so every line
// is shifted up by the lowest score any line can have. Same constant on every board, so the same moves.
pub fn macroxue_table(p: &MacroxueParams) -> Vec<f64> {
    let raw = row_table(|c| macroxue_line(c, p));
    let lowest = raw.iter().cloned().fold(f64::INFINITY, f64::min);
    raw.iter().map(|&s| s - lowest).collect()
}
static MACROXUE_ROW: LazyLock<Vec<f64>> = LazyLock::new(|| macroxue_table(&MACROXUE_DEFAULT));

pub fn eval_macroxue_with(board: game::Board, t: &[f64]) -> f64 {
    let lines = rows(board).into_iter().chain(rows(transpose(board)));
    lines.map(|r| t[r]).sum()
}
pub fn eval_macroxue(board: game::Board) -> f64 {
    eval_macroxue_with(board, &MACROXUE_ROW)
}
// Table for eval_macroxue_tuned, set once from the sweep; a global so it fits the plain `Eval` fn type.
pub static MACROXUE_TUNED: OnceLock<Vec<f64>> = OnceLock::new();
pub fn eval_macroxue_tuned(board: game::Board) -> f64 {
    eval_macroxue_with(board, MACROXUE_TUNED.get().expect("MACROXUE_TUNED not set"))
}

// Heuristic from game-difficulty/2048EndgameTablebase (native_core/src/AIPlayer.cpp: TILE_WEIGHT_MAP,
// diffs_evaluation_func, init_evaluate_tables, AIPlayer::evaluate), ported line for line.
// Left out because they belong to that AI's wider machinery, not the formula: masking big tiles as 0xF
// placeholders before searching, the score-table edits made during play (update_specific_scores), and
// check_corner (only used when its Python driver sets do_check).
//
// Tile weights grow like the tile up to 128, then flatten out: past 256 bigger tiles count about the same.
const TABLEBASE_WEIGHT: [i32; 16] = [0, 2, 4, 8, 16, 32, 64, 128, 248, 388, 488, 518, 519, 519, 519, 520];

// Score of one line of tile weights `w` (their diffs_evaluation_func): the better of two ideas, / 4.
fn tablebase_line(w: [i32; 4]) -> i32 {
    // dpdf: reward the line getting smaller from w[0] on, punish steps that go up
    let mut score_dpdf = w[0];
    for x in 0..3 {
        if w[x] < w[x + 1] {
            if w[x] > 400 {
                score_dpdf += (w[x] << 1) + (w[x + 1] - w[x]) * x as i32;
            } else if w[x] > 300 && x == 1 && w[0] > w[1] {
                score_dpdf += w[x] << 1;
            } else {
                score_dpdf -= (w[x + 1] - w[x]) << 3;
                score_dpdf -= w[x + 1] * 3;
                if x < 2 && w[x + 2] < w[x + 1] && w[x + 1] > 30 {
                    score_dpdf -= 80.max(w[x + 1]);
                }
            }
        } else if x < 2 {
            score_dpdf += w[x + 1] + w[x]; // falling (or equal) step: reward
        } else {
            score_dpdf += ((w[x + 1] + w[x]) as f64 * 0.5) as i32;
        }
    }
    if w[0] > 400 && w[1] > 300 && w[2] > 200 && w[2] > w[3] && w[3] < 300 {
        score_dpdf += w[3] >> 2;
    }

    // t: reward big tiles at BOTH ends of the line (a "T" shape)
    let score_t = if w[0].min(w[3]) < 32 {
        -16384
    } else if (w[0] < w[1] && w[0] < 400) || (w[3] < w[2] && w[3] < 400) {
        -(w[1].max(w[2]) * 10)
    } else {
        let t = (w[0] as f64 * 1.8 + w[3] as f64 * 1.8) + w[1].max(w[2]) as f64 * 1.5 + 160.min(w[1].min(w[2])) as f64 * 2.5;
        (t as i32) - if w[1].min(w[2]) < 8 { 60 } else { 0 }
    };

    // small penalty for a big tile with almost nothing behind it
    let zero_count = w.iter().filter(|&&v| v == 0).count();
    let sum_123 = w[1] + w[2] + w[3];
    let penalty = if w[0] > 100 && ((zero_count > 1 && sum_123 < 32) || sum_123 < 12) { 4 } else { 0 };

    score_dpdf.max(score_t) / 4 - penalty
}

// Per row: (score read one way, score read the other way), like their _diffs_merged d1 / d2.
// Their scores go negative but our search scores a lost game 0 and needs evals >= 0, so every entry
// is shifted up by the lowest entry. Each board sums 4 entries per direction, so every board moves up
// by the same amount and the eval picks the same moves.
static TABLEBASE_ROW: LazyLock<Vec<(f64, f64)>> = LazyLock::new(|| {
    let raw = row_table(|c| {
        let w = c.map(|r| TABLEBASE_WEIGHT[r as usize]);
        let rev = [w[3], w[2], w[1], w[0]];
        (tablebase_line(w), tablebase_line(rev))
    });
    let lowest = raw.iter().map(|&(a, b)| a.min(b)).min().unwrap();
    raw.iter().map(|&(a, b)| ((a - lowest) as f64, (b - lowest) as f64)).collect()
});

// Their AIPlayer::evaluate: rows and columns each pick their better reading direction for the whole
// board (not line by line), so big tiles can go in any corner.
pub fn eval_tablebase(board: game::Board) -> f64 {
    let t = &*TABLEBASE_ROW;
    let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
    for r in rows(board) {
        x1 += t[r].0;
        x2 += t[r].1;
    }
    for r in rows(transpose(board)) {
        y1 += t[r].0;
        y2 += t[r].1;
    }
    f64::max(x1, x2) + f64::max(y1, y2)
}

pub fn eval_none(_board: game::Board) -> f64 {
    return 0.0;
}

// The hand-made evals by name: the sweep plays all of them, and `watch` in main.rs picks one by name.
pub const EVALS: [(&str, crate::expectimax_solver::Eval); 10] = [
    ("eval_none", eval_none),
    // ("eval_empty_tiles", eval_empty_tiles),
    ("eval_greedy", eval_greedy),
    ("eval_uniformity", eval_uniformity),
    ("eval_monotonicity", eval_monotonicity),
    ("eval_empty_mono", eval_empty_mono),
    ("eval_empty_edge", eval_empty_edge),
    ("eval_snake", eval_snake),
    ("eval_mono_penalty", eval_mono_penalty),
    ("eval_macroxue", eval_macroxue),
    ("eval_tablebase", eval_tablebase),
];

// Features for the weighted eval that CMA-ES tunes, each scaled to 0..1 so the weights are comparable.
pub const FEATURE_NAMES: [&str; 6] = [
    "empty",
    "monotonicity",
    "edge_share",
    "snake",
    "uniformity",
    "mono_penalty",
];
pub type Weights = [f64; FEATURE_NAMES.len()];

pub fn features(board: Board) -> Weights {
    let empty = eval_empty_tiles(board) / 16.0;
    [
        empty,
        eval_monotonicity(board) / 24.0,
        eval_empty_edge(board) - empty, // eval_empty_edge is empty/16 + edge share
        eval_snake(board),
        eval_uniformity(board) / 4096.0, // max is 16^3: every cell the same value
        eval_mono_penalty(board),
    ]
}

// Weights are used as |w|: features are >= 0, so the eval stays >= 0, which max_value's lost-game 0 needs.
pub fn eval_weighted(board: Board, w: &Weights) -> f64 {
    features(board)
        .iter()
        .zip(w)
        .map(|(f, w)| f * w.abs())
        .sum()
}

// Weights for eval_tuned, set once from the command line; a global so eval_tuned fits the plain `Eval` fn type.
pub static TUNED: OnceLock<Weights> = OnceLock::new();

pub fn eval_tuned(board: Board) -> f64 {
    eval_weighted(board, TUNED.get().expect("TUNED weights not set"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_mono_is_a_weighted_point() {
        // eval_tuned's weights were tuned from this point, so it must really be eval_empty_mono
        let w = [EMPTY_MONO_W.0, EMPTY_MONO_W.1, 0.0, 0.0, 0.0, 0.0];
        for b in [
            0x3211u64,
            0x0123_4567_89AB_CDEF,
            0x1000_0F00_0010_0001,
            0x1212_2121_1212_2121,
        ] {
            assert!(
                (eval_weighted(b, &w) - eval_empty_mono(b)).abs() < 1e-9,
                "{b:x}"
            );
        }
    }

    #[test]
    fn uniformity_and_monotonicity() {
        // row 0 = tiles [2,2,4,8], rest empty
        let b: game::Board = 0x3211;
        assert_eq!(eval_uniformity(b), 8.0 + 1.0 + 1.0); // 2^3 + 1^3 + 1^3
        assert_eq!(eval_monotonicity(b), 24.0); // row 0 rises, columns only fall
        // row 0 = [1,3,1,3] zigzag: 2 of 3 pairs fit at best; columns stay monotonic
        assert_eq!(eval_monotonicity(0x3131), 23.0);
        assert_eq!(eval_uniformity(0), 0.0);
    }

    #[test]
    fn macroxue_matches_hand_count() {
        // ranks [2,1,0,0] -> t = [8,2,0,0]: 8 + (8+2) + (2+0) + (0+0, equal so +0) = 20
        let d = &MACROXUE_DEFAULT;
        assert_eq!(macroxue_line([2, 1, 0, 0], d), 20.0);
        // ranks [0,1,0,0] -> t = [0,2,0,0]: 0 + (0-2)*12 + (2+0) + 0 = -22
        assert_eq!(macroxue_line([0, 1, 0, 0], d), -22.0);
        // equal neighbours [1,1]: t = [2,2]: 2 + (2+2) + 2 bonus + (2+0) + 0 = 10
        assert_eq!(macroxue_line([1, 1, 0, 0], d), 10.0);
        // a 1024 in the top-left corner beats the same tile in the top-right corner
        assert!(eval_macroxue(0xA) > eval_macroxue(0xA000));
        assert!(eval_macroxue(0x0123_4567_89AB_CDEF) >= 0.0);
    }

    #[test]
    fn tablebase_matches_hand_count() {
        // weights [128,64,0,0]: dpdf = 128 + (64+128) + (0+64) + (0+0)*0.5 = 384; t = -16384 (an end < 32);
        // zero_count 2, sum_123 = 64 -> no penalty. max(384, -16384) / 4 = 96
        assert_eq!(tablebase_line([128, 64, 0, 0]), 96);
        // all empty: dpdf 0, t -16384 -> 0 / 4 = 0
        assert_eq!(tablebase_line([0, 0, 0, 0]), 0);
        // mirror boards score the same: each axis picks its better direction
        assert_eq!(eval_tablebase(0x0000_0000_0000_00A9), eval_tablebase(0x0000_0000_0000_9A00));
        assert!(eval_tablebase(0x0123_4567_89AB_CDEF) >= 0.0);
    }

    #[test]
    fn mono_penalty_scales_with_rank() {
        assert_eq!(eval_mono_penalty(0x3211), 1.0); // fully monotonic: no penalty
        assert_eq!(eval_mono_penalty(0), 1.0);
        // same zigzag shape [k,k+1,k,k+1] in row 0, low ranks vs high ranks: high costs more
        assert!(eval_mono_penalty(0x2121) > eval_mono_penalty(0xBABA));
        // [2,4,2,4]: the falling order breaks once (4->2), the rising order twice, so cost = 2^P - 1^P
        assert_eq!(mono_penalty_line([1, 2, 1, 2]), 2f64.powf(MONO_POW) - 1.0);
    }

    #[test]
    fn mergeable_tiles() {
        assert_eq!(eval_mergeable_tiles(0x3211), 1.0); // row 0 = [2,2,4,8]; columns hold one tile each
        assert_eq!(eval_mergeable_tiles(0x0101), 1.0); // [2,_,2,_]: the gap slides away
        assert_eq!(eval_mergeable_tiles(0x1111), 2.0); // [2,2,2,2]: two merges, not three pairs
        assert_eq!(eval_mergeable_tiles(0x0111), 1.0); // [2,2,2]: one merge
        assert_eq!(eval_mergeable_tiles(0x1111_1111_1111_1111), 16.0); // all 2s: 2 per line, 8 lines
        assert_eq!(eval_mergeable_tiles(0x1212_2121_1212_2121), 0.0); // checkerboard: nothing merges
        assert_eq!(eval_mergeable_tiles(0), 0.0);
    }
}

#[cfg(test)]
mod table_tests {
    use super::*;

    fn cell(b: Board, r: u32, c: u32) -> u64 {
        (b >> (4 * (4 * r + c))) & 0xF
    }
    // the original loop versions, kept here as references
    fn greedy_ref(b: Board) -> f64 {
        (0..16)
            .map(|i| (b >> (4 * i)) & 0xF)
            .filter(|&k| k > 1)
            .map(|k| ((k - 1) << k) as f64)
            .sum()
    }
    fn mono_ref(b: Board) -> f64 {
        let mut total = 0;
        for line in 0..4 {
            for is_col in [false, true] {
                let at = |i| {
                    if is_col {
                        cell(b, i, line)
                    } else {
                        cell(b, line, i)
                    }
                };
                let (mut up, mut down) = (0, 0);
                for i in 0..3 {
                    up += (at(i) <= at(i + 1)) as u32;
                    down += (at(i) >= at(i + 1)) as u32;
                }
                total += up.max(down);
            }
        }
        total as f64
    }
    fn edge_ref(b: Board) -> f64 {
        let (mut edge, mut total) = (0.0, 0.0);
        for r in 0..4 {
            for c in 0..4 {
                let k = cell(b, r, c);
                if k == 0 {
                    continue;
                }
                let v = (1u64 << k) as f64;
                total += v;
                if r == 0 || r == 3 || c == 0 || c == 3 {
                    edge += v;
                }
            }
        }
        let share = if total == 0.0 { 0.0 } else { edge / total };
        eval_empty_tiles(b) / 16.0 + share
    }

    #[test]
    fn tables_match_loops() {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..100_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // mask some nibbles to 0 so boards have empty cells too
            let b = x & (x >> 1 | 0xF0F0_F0F0_0F0F_0F0F);
            assert_eq!(eval_greedy(b), greedy_ref(b), "{b:x}");
            assert_eq!(eval_monotonicity(b), mono_ref(b), "{b:x}");
            assert_eq!(eval_empty_edge(b), edge_ref(b), "{b:x}");
            // the composite table adds in a different order than the formula, so allow rounding error
            let em =
                EMPTY_MONO_W.0 * eval_empty_tiles(b) / 16.0 + EMPTY_MONO_W.1 * mono_ref(b) / 24.0;
            assert!((eval_empty_mono(b) - em).abs() < 1e-12, "{b:x}");
        }
    }
}

#[cfg(test)]
mod snake_tests {
    use super::*;

    // rows listed top to bottom, tiles left to right
    fn board(rows: [[u64; 4]; 4]) -> Board {
        let mut b = 0;
        for (r, row) in rows.iter().enumerate() {
            for (c, &t) in row.iter().enumerate() {
                let k = if t == 0 { 0 } else { t.trailing_zeros() as u64 };
                b |= k << (4 * (4 * r + c));
            }
        }
        b
    }

    #[test]
    fn snake_prefers_the_chain() {
        // a perfect snake from the top-left corner
        let snake = board([
            [2048, 1024, 512, 256],
            [16, 32, 64, 128],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]);
        // the same tiles, rows monotonic but the second row doesn't continue the chain
        let broken = board([
            [2048, 1024, 512, 256],
            [128, 64, 32, 16],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]);
        assert!(eval_snake(snake) > eval_snake(broken));
        // the same snake built in the wrong corner scores far lower
        let other_corner = board([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [128, 64, 32, 16],
            [256, 512, 1024, 2048],
        ]);
        assert!(eval_snake(snake) > 10.0 * eval_snake(other_corner));
        // one tile in the top-left corner: all value at the head of the path
        assert_eq!(
            eval_snake(board([
                [8, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0]
            ])),
            1.0
        );
        assert_eq!(eval_snake(0), 0.0);
    }
}

#[cfg(test)]
mod edge_tests {
    use super::*;

    #[test]
    fn edge_share() {
        // 8 in a corner (rank 3 at cell 0), 2 in the middle (rank 1 at cell 5): 8/10 of value on the edge
        let b: game::Board = 0x3 | (1 << 20);
        assert!((eval_empty_edge(b) - (14.0 / 16.0 + 0.8)).abs() < 1e-9);
        assert_eq!(eval_empty_edge(0), 1.0); // empty board: 16/16 empty, no tiles
    }
}
