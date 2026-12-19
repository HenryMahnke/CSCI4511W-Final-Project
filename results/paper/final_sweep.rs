// Reproducible final experiments. See README.md for the protocol.
use final_project::{cmaes, eval_functions::*, expectimax_solver::best_move_counted, game::*};
use std::{
    collections::{BTreeMap, HashSet},
    env,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const HELP: &str = "final_sweep [main|deep|transfer|train|report] [options]
  main       depths 1..6 with 500,500,500,300,200,100 games per strategy
  deep       depths 7,8 with 50,30 games for five finalists
  transfer   original Macroxue and saved training depths 1..4 at depths 1..6
  train      resume or start a Macroxue fit (--depth 1..4) or --evals eval_tuned
  report     regenerate statistics and figures from saved games
  --output DIR       default results/final
  --depth N          select one test or training depth (1..8)
  --games N          override games per cell (training: per candidate)
  --evals LIST       all or comma-separated strategy names (see --list)
  --seed-start N     first game seed (100001)
  --cutoff P         branch probability threshold (0.0001)
  --threads N        game workers (defaults to available CPUs)
  --optimizer-seed N CMA-ES random seed (24301, training only)
  --gens N           generations (40 Macroxue, 100 weighted)
  --dry-run          print plan without running games
  --list             show main strategies";
const HEADER: &str = "seed,strategy,depth,cutoff,score,max_tile,moves,leaves,search_time_ms\n";
const SIZES: [u64; 8] = [500, 500, 500, 300, 200, 100, 50, 30];
const DEEP: [&str; 5] = [
    "eval_empty_mono",
    "eval_mono_penalty",
    "eval_macroxue",
    "eval_tuned",
    "macro_d2",
];
const TRANSFER: [&str; 5] = [
    "eval_macroxue",
    "macro_d1",
    "macro_d2",
    "macro_d3",
    "macro_d4",
];
const WEIGHTS: Weights = [1.9554, 2.9800, 3.0688, 1.7790, 0.9941, 0.2539];
const D2: MacroxueParams = [0.3916, 1.3668, 1.2541, 0.5285];

fn names() -> Vec<&'static str> {
    EVALS
        .iter()
        .map(|e| e.0)
        .chain([
            "eval_empty_tiles",
            "eval_equal",
            "eval_tuned",
            "macro_d2",
            "random",
        ])
        .collect()
}

struct Config {
    root: PathBuf,
    first: u64,
    cutoff: f64,
    threads: usize,
}
fn main() -> Result<()> {
    let mut args = env::args().skip(1).peekable();
    if args.peek().is_none() || env::args().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    if args.peek().unwrap() == "--list" {
        println!("{}", names().join(","));
        return Ok(());
    }
    let mode = if args.peek().unwrap().starts_with("--") {
        "main".into()
    } else {
        args.next().unwrap()
    };
    let mut opts = BTreeMap::new();
    let mut dry = false;
    while let Some(k) = args.next() {
        if k == "--dry-run" {
            dry = true;
            continue;
        }
        let v = args
            .next()
            .ok_or_else(|| format!("missing value for {k}"))?;
        if v.starts_with("--") || opts.insert(k.clone(), v).is_some() {
            return Err(format!("missing or duplicate {k}").into());
        }
    }
    let root = PathBuf::from(opts.remove("--output").unwrap_or("results/final".into()));
    if mode == "report" && opts.is_empty() && !dry {
        let base = Path::new(env!("CARGO_MANIFEST_DIR"));
        let python = base.join(".venv/bin/python");
        let mut cmd = if python.exists() {
            Command::new(python)
        } else {
            let mut c = Command::new("uv");
            c.args(["run", "--project"]).arg(base).arg("python");
            c
        };
        if !cmd
            .arg(base.join("final_report.py"))
            .arg(root)
            .status()?
            .success()
        {
            return Err("report failed".into());
        }
        return Ok(());
    }
    let depth = opts
        .remove("--depth")
        .map(|s| s.parse::<u32>())
        .transpose()?;
    let games = opts
        .remove("--games")
        .map(|s| s.parse::<u64>())
        .transpose()?;
    let selection = opts.remove("--evals");
    let cutoff = opts
        .remove("--cutoff")
        .unwrap_or("0.0001".into())
        .parse::<f64>()?;
    if depth.is_some_and(|d| !(1..=8).contains(&d))
        || games == Some(0)
        || !(0.0..=1.0).contains(&cutoff)
    {
        return Err("invalid depth, games or cutoff".into());
    }
    if mode == "train" {
        let d = depth.ok_or("train needs --depth")?;
        let weighted = match selection.as_deref() {
            Some("eval_tuned") => true,
            None | Some("eval_macroxue") if d <= 4 => false,
            _ => return Err("expected eval_tuned or eval_macroxue (D1-D4)".into()),
        };
        let gens = opts
            .remove("--gens")
            .map(|s| s.parse())
            .transpose()?
            .unwrap_or(if weighted { 100 } else { 40 });
        let seed = opts
            .remove("--optimizer-seed")
            .map(|s| s.parse())
            .transpose()?
            .unwrap_or(0x5eed);
        let n = games.unwrap_or(50);
        if !opts.is_empty() || gens == 0 {
            return Err(format!("invalid training options {opts:?}").into());
        }
        let name = if weighted {
            "eval_tuned".into()
        } else {
            format!("macro_d{d}")
        };
        let config =
            format!("strategy={name} depth={d} games={n} cutoff={cutoff} optimizer_seed={seed}");
        let info = format!("{config} generations={gens}");
        println!("{info}");
        if dry {
            return Ok(());
        }
        let _lock = lock(&root)?;
        let path = root.join(format!("{name}.fit"));
        let log = root.join(format!("{name}.training"));
        let pending = root.join(format!("{name}.pending"));
        if root.join(format!("{name}.params")).exists() {
            return Err("strategy already evaluated, use a fresh output directory".into());
        }
        // Keep the previous completed fit until its replacement is ready.
        for previous in [&path, &pending] {
            if previous.exists() {
                let text = fs::read_to_string(previous)?;
                let header = text.lines().next().ok_or("missing training metadata")?;
                let (settings, count) = header
                    .rsplit_once(" generations=")
                    .ok_or("bad training metadata")?;
                if settings != config || gens < count.parse::<u64>()? {
                    return Err(
                        "incompatible training settings or smaller generation target".into(),
                    );
                }
                if previous == &path && !log.exists() {
                    return Err("cannot extend a fit without its training checkpoint".into());
                }
            }
        }
        replace(&pending, &info)?;
        let params = if weighted {
            cmaes::tune_checkpointed(gens, n, d, cutoff, seed, &log)?.to_vec()
        } else {
            cmaes::tune_macroxue_checkpointed(gens, n, d, cutoff, seed, 0.3, &log)?.to_vec()
        };
        let values = params
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        replace(&path, &format!("{info}\n{values}\n"))?;
        fs::remove_file(pending)?;
        println!("Saved {}", path.display());
        return Ok(());
    }
    let cfg = Config {
        root,
        first: opts
            .remove("--seed-start")
            .unwrap_or("100001".into())
            .parse()?,
        cutoff,
        threads: opts
            .remove("--threads")
            .map(|s| s.parse())
            .transpose()?
            .unwrap_or(thread::available_parallelism()?.get()),
    };
    if !opts.is_empty()
        || cfg.threads == 0
        || cfg
            .first
            .checked_add(games.unwrap_or(500))
            .is_none_or(|end| end > 1 << 32)
    {
        return Err(format!("check options, threads and evaluation seed range {opts:?}").into());
    }
    let (depths, defaults) = match mode.as_str() {
        "main" => (1..=6, names()),
        "deep" => (7..=8, DEEP.to_vec()),
        "transfer" => (1..=6, TRANSFER.to_vec()),
        _ => return Err(HELP.into()),
    };
    let strategies = match selection.as_deref() {
        None | Some("all") => defaults,
        Some(s) => s.split(',').collect(),
    };
    let mut seen = HashSet::new();
    for &s in &strategies {
        if !seen.insert(s) || !(names().contains(&s) || TRANSFER.contains(&s)) {
            return Err(format!("unknown or repeated strategy {s}").into());
        }
    }
    let mut total = 0;
    let mut plan = vec![];
    for d in depth.map_or(depths, |d| d..=d) {
        let n = games.unwrap_or(SIZES[d as usize - 1]);
        let count = strategies
            .iter()
            .filter(|&&s| s != "random" || d == 1)
            .count();
        println!(
            "D{d}: {n} games × {count} strategies, first seed {}",
            cfg.first
        );
        total += n * count as u64;
        plan.push((d, n));
    }
    println!(
        "{total} scheduled before resume, {} threads, cutoff {}\n{}",
        cfg.threads,
        cutoff,
        strategies.join(", ")
    );
    if total == 0 {
        return Err("random is depth independent, run at D1".into());
    }
    if dry {
        return Ok(());
    }
    for &name in &strategies {
        if matches!(name, "macro_d1" | "macro_d3" | "macro_d4")
            && !cfg.root.join(format!("{name}.fit")).exists()
        {
            return Err(format!(
                "missing {name}.fit, run train --depth {} in this output directory first",
                &name[7..]
            )
            .into());
        }
    }
    let _lock = lock(&cfg.root)?;
    save(
        &cfg.root.join("settings.txt"),
        &format!(
            "first={} cutoff={} threads={} debug={}\n",
            cfg.first,
            cutoff,
            cfg.threads,
            cfg!(debug_assertions)
        ),
    )?;
    let evaluators = strategies
        .iter()
        .map(|s| evaluator(&cfg.root, s))
        .collect::<Result<Vec<_>>>()?;
    for (d, n) in plan {
        for (&name, eval) in strategies.iter().zip(&evaluators) {
            if name != "random" || d == 1 {
                batch(&cfg, name, eval, d, n)?
            }
        }
    }
    Ok(())
}

fn save(path: &Path, content: &str) -> Result<()> {
    if path.exists() {
        if fs::read_to_string(path)? != content {
            return Err(format!("incompatible {}, choose another --output", path.display()).into());
        }
    } else {
        replace(path, content)?;
    }
    Ok(())
}

fn replace(path: &Path, content: &str) -> Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, content)?;
    fs::rename(tmp, path)?;
    Ok(())
}

fn lock(root: &Path) -> Result<File> {
    fs::create_dir_all(root)?;
    let file = File::options()
        .create(true)
        .append(true)
        .open(root.join("runs.log"))?;
    file.try_lock()
        .map_err(|_| "another sweep is writing here")?;
    let rev = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    writeln!(
        &file,
        "{} {rev} {:?}",
        final_project::expectimax_solver::timestamp(),
        env::args().collect::<Vec<_>>()
    )?;
    for (name, source) in [
        ("game.rs", include_str!("../game.rs")),
        ("eval_functions.rs", include_str!("../eval_functions.rs")),
        (
            "expectimax_solver.rs",
            include_str!("../expectimax_solver.rs"),
        ),
        ("final_sweep.rs", include_str!("final_sweep.rs")),
        ("cmaes.rs", include_str!("../cmaes.rs")),
        ("checkpoint.rs", include_str!("../cmaes/checkpoint.rs")),
        ("Cargo.lock", include_str!("../../Cargo.lock")),
    ] {
        save(&root.join(name), source)?;
    }
    Ok(file)
}

type Eval = Box<dyn Fn(Board) -> f64 + Sync>;
fn fit<const N: usize>(root: &Path, name: &str, default: Option<[f64; N]>) -> Result<[f64; N]> {
    let path = root.join(format!("{name}.fit"));
    if root.join(format!("{name}.pending")).exists() {
        return Err(format!("training incomplete for {name}, resume train first").into());
    }
    if !path.exists() {
        return default
            .ok_or_else(|| format!("missing {}, run train first", path.display()).into());
    }
    let content = fs::read_to_string(path)?;
    let v = content
        .lines()
        .nth(1)
        .ok_or("missing fit values")?
        .split(',')
        .map(str::parse::<f64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if !v.iter().all(|x| x.is_finite()) {
        return Err("nonfinite fit".into());
    }
    v.try_into().map_err(|_| "incorrect fit length".into())
}
fn evaluator(root: &Path, name: &str) -> Result<Eval> {
    let path = root.join(format!("{name}.params"));
    let eval: Eval = match name {
        "random" => Box::new(eval_none),
        "eval_empty_tiles" => Box::new(eval_empty_tiles),
        "eval_equal" | "eval_tuned" => {
            let w = if name == "eval_equal" {
                [1.; 6]
            } else {
                fit(root, name, Some(WEIGHTS))?
            };
            save(&path, &format!("{FEATURE_NAMES:?} {w:?}"))?;
            Box::new(move |b| eval_weighted(b, &w))
        }
        "eval_macroxue" | "macro_d1" | "macro_d2" | "macro_d3" | "macro_d4" => {
            let p = if name == "eval_macroxue" {
                MACROXUE_DEFAULT
            } else {
                fit(root, name, (name == "macro_d2").then_some(D2))?
            };
            let t = macroxue_table(&p);
            if !t.iter().all(|x| x.is_finite()) {
                return Err("invalid Macroxue table".into());
            }
            save(&path, &format!("{MACROXUE_PARAM_NAMES:?} {p:?}"))?;
            Box::new(move |b| eval_macroxue_with(b, &t))
        }
        _ => Box::new(EVALS.iter().find(|e| e.0 == name).ok_or("unknown eval")?.1),
    };
    eval(0x1234); // initialize lazy tables before measuring
    Ok(eval)
}

#[derive(Default)]
struct Stats {
    score: u64,
    tile: u64,
    moves: u64,
    leaves: u64,
    ms: f64,
}

fn play(seed: u64, depth: u32, eval: &Eval, cutoff: f64, random: bool) -> Stats {
    let mut game = Game::new(seed);
    game.spawn_random();
    game.spawn_random();
    let mut rng = seed_state(seed ^ (1 << 48));
    let mut stats = Stats::default();
    loop {
        let start = Instant::now();
        let m = if random {
            let actions = game.actions(game.board);
            if actions.is_empty() {
                break;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            actions[(rng % actions.len() as u64) as usize]
        } else {
            let (Some(m), leaves) = best_move_counted(&game, game.board, depth, eval, cutoff)
            else {
                break;
            };
            stats.leaves += leaves;
            m
        };
        stats.ms += start.elapsed().as_secs_f64() * 1000.;
        stats.moves += 1;
        let (board, score) = game.result(game.board, m);
        game.board = board;
        game.score += score;
        game.spawn_random();
    }
    stats.score = game.score;
    stats.tile = 1 << (0..16).map(|i| (game.board >> (4 * i)) & 15).max().unwrap();
    stats
}

fn resume(path: &Path, name: &str, d: u32, cfg: &Config) -> Result<HashSet<u64>> {
    let mut seen = HashSet::new();
    if !path.exists() {
        save(path, HEADER)?
    }
    let data = fs::read_to_string(path)?;
    let end = data.rfind('\n').ok_or("missing CSV header")? + 1;
    let rows = data[..end]
        .strip_prefix(HEADER)
        .ok_or("unexpected CSV header")?;
    for row in rows.lines() {
        let fields = row.split(',').collect::<Vec<_>>();
        let seed = fields[0].parse::<u64>()?;
        if fields.len() != 9
            || fields[1] != name
            || fields[2].parse::<u32>()? != d
            || fields[3].parse::<f64>()? != cfg.cutoff
            || seed < cfg.first
            || seed >= 1 << 32
            || !seen.insert(seed)
            || fields[4..8].iter().any(|v| v.parse::<u64>().is_err())
            || !fields[8].parse::<f64>()?.is_finite()
        {
            return Err(format!("invalid or duplicate record in {}: {row}", path.display()).into());
        }
    }
    if end < data.len() {
        eprintln!("discarding interrupted last row in {}", path.display());
        File::options()
            .write(true)
            .open(path)?
            .set_len(end as u64)?;
    }
    Ok(seen)
}

fn batch(cfg: &Config, name: &str, eval: &Eval, d: u32, n: u64) -> Result<()> {
    let dir = cfg.root.join(format!("d{d}"));
    fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{name}.csv"));
    let done = resume(&path, name, d, cfg)?;
    let pending: Vec<_> = (cfg.first..cfg.first + n)
        .filter(|s| !done.contains(s))
        .collect();
    let left = pending.len();
    println!("D{d} {name}: {left} remaining of {n}");
    if left == 0 {
        return Ok(());
    }
    let mut file = File::options().append(true).open(path)?;
    let next = AtomicUsize::new(0);
    let start = Instant::now();
    thread::scope(|scope| -> Result<()> {
        let (tx, rx) = std::sync::mpsc::channel();
        for _ in 0..cfg.threads.min(left) {
            let tx = tx.clone();
            let pending = &pending;
            let next = &next;
            scope.spawn(move || {
                while let Some(&seed) = pending.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let stats = play(seed, d, eval, cfg.cutoff, name == "random");
                    if tx.send((seed, stats)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for (i, (seed, s)) in rx.into_iter().enumerate() {
            writeln!(
                file,
                "{seed},{name},{d},{},{},{},{},{},{:.6}",
                cfg.cutoff, s.score, s.tile, s.moves, s.leaves, s.ms
            )?;
            if (i + 1) % 10 == 0 || i + 1 == left {
                eprintln!(
                    "D{d} {name}: {}/{} new games in {:.1}s",
                    i + 1,
                    left,
                    start.elapsed().as_secs_f64()
                )
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    // Independent, uncached search using explicit empty cells and legal moves.
    fn reference(game: &Game, board: Board, d: u32, prob: f64, cutoff: f64) -> (Option<Move>, f64) {
        if d == 0 || prob < cutoff {
            return (None, eval_empty_mono(board));
        }
        let mut best = (None, 0.);
        for m in game.actions(board) {
            let after = game.result(board, m).0;
            let empty = Game::empty_cells(after);
            let n = empty.len() as f64;
            let mut value = 0.;
            for i in empty {
                for (rank, p) in [(1u64, 0.9), (2, 0.1)] {
                    value +=
                        p * reference(game, after | (rank << (4 * i)), d - 1, prob * p / n, cutoff)
                            .1;
                }
            }
            if value / n >= best.1 {
                best = (Some(m), value / n)
            }
        }
        best
    }

    #[test]
    fn compare_uncached_search() {
        let game = Game::new(1);
        for board in [
            0x1234_3456_5678_789a,
            0x1123_2345_4567_6700,
            0x1123_2345_4567_0000,
        ] {
            for cutoff in [0., 1e-4] {
                let expected = reference(&game, board, 3, 1., cutoff).0;
                assert_eq!(
                    best_move_counted(&game, board, 3, eval_empty_mono, cutoff).0,
                    expected
                );
            }
        }
    }

    #[test]
    fn same_as_solver() {
        let eval: Eval = Box::new(eval_empty_mono);
        for seed in [100001, 100002] {
            let s = play(seed, 2, &eval, 1e-4, false);
            assert_eq!(
                (s.score, s.tile),
                final_project::expectimax_solver::play(seed, 2, eval_empty_mono, 1e-4, 0)
            );
            assert!(s.moves > 0 && s.leaves > s.moves);
        }
    }
    #[test]
    fn interrupted_resume_and_duplicates() {
        let root = env::temp_dir().join(format!("sweep-test-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let cfg = Config {
            root,
            first: 100001,
            cutoff: 1e-4,
            threads: 2,
        };
        let path = cfg.root.join("test.csv");
        let row = "100001,random,1,0.0001,100,16,12,0,0.01\n";
        fs::write(&path, format!("{HEADER}{row}1000")).unwrap();
        assert_eq!(resume(&path, "random", 1, &cfg).unwrap().len(), 1);
        assert_eq!(fs::read_to_string(&path).unwrap(), format!("{HEADER}{row}"));
        fs::write(&path, format!("{HEADER}{row}{row}")).unwrap();
        assert!(resume(&path, "random", 1, &cfg).is_err());
        fs::remove_file(path).unwrap();
        fs::remove_dir(cfg.root).unwrap();
    }
}
