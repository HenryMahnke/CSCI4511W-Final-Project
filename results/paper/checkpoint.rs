// Replay objective values rather than serializing private optimizer state.
// Workers finish in arbitrary order. Identify candidates by exact IEEE bits.
use std::{
    collections::HashMap,
    fs::{self, File},
    hash::{DefaultHasher, Hash, Hasher},
    io::{self, Read, Write},
    path::Path,
};

pub(super) struct Journal {
    file: File,
    // Each candidate plays consecutive seeds, starting at game zero.
    saved: HashMap<(u64, String), Vec<u64>>,
    pub count: u64,
    pub failure: Option<io::Error>,
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

impl Journal {
    pub fn open(
        path: &Path,
        settings: &str,
        gens: u64,
        games: u64,
        dim: usize,
    ) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = File::options()
            .create(true)
            .read(true)
            .append(true)
            .open(path)?;
        file.try_lock()
            .map_err(|_| invalid("training checkpoint is already in use"))?;
        let mut hash = DefaultHasher::new();
        for source in [
            include_str!("checkpoint.rs"),
            include_str!("../cmaes.rs"),
            include_str!("../eval_functions.rs"),
            include_str!("../game.rs"),
            include_str!("../expectimax_solver.rs"),
            include_str!("../../Cargo.lock"),
        ] {
            source.hash(&mut hash);
        }
        let header = format!("{} {settings}\n", hash.finish());
        let mut text = String::new();
        file.read_to_string(&mut text)?;
        // Each record is written as one complete line. An interrupted final write
        // can only leave an unterminated suffix.
        let end = text.rfind('\n').map_or(0, |i| i + 1);
        if end < text.len() {
            file.set_len(end as u64)?;
            text.truncate(end);
        }
        if text.is_empty() {
            file.write_all(header.as_bytes())?;
            text = header.clone();
        }
        let rows = text.strip_prefix(&header).ok_or_else(|| {
            invalid("checkpoint settings or source changed, use a new output directory")
        })?;
        let mut saved = HashMap::new();
        let mut count = 0;
        for row in rows.lines() {
            let bad = || invalid("invalid training checkpoint record");
            let mut fields = row.split(',');
            let g: u64 = fields.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
            let candidate = fields.next().ok_or_else(bad)?;
            let seed: u64 = fields.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
            let score: u64 = fields.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
            if g >= gens {
                return Err(invalid("requested generations below checkpoint progress"));
            }
            let scores: &mut Vec<u64> = saved.entry((g, candidate.to_owned())).or_default();
            if fields.next().is_some()
                || candidate.len() != 16 * dim
                || !candidate.bytes().all(|b| b.is_ascii_hexdigit())
                || scores.len() as u64 >= games
                || seed != super::TRAIN_SEEDS + g * games + scores.len() as u64
            {
                return Err(bad());
            }
            scores.push(score);
            count += 1;
        }
        if count > 0 {
            eprintln!("Replaying {count} saved games from {}", path.display());
        }
        Ok(Self {
            file,
            saved,
            count,
            failure: None,
        })
    }

    pub fn take(&mut self, g: u64, candidate: &str) -> Vec<u64> {
        self.saved
            .remove(&(g, candidate.to_owned()))
            .unwrap_or_default()
    }

    pub fn record(&mut self, g: u64, candidate: &str, seed: u64, score: u64) -> bool {
        if self.failure.is_some() {
            return false;
        }
        let line = format!("{g},{candidate},{seed},{score}\n");
        if let Err(e) = self.file.write_all(line.as_bytes()) {
            self.failure = Some(e);
            return false;
        }
        true
    }

    pub fn verify(&mut self, g: u64) -> io::Result<()> {
        if let Some(e) = self.failure.take() {
            return Err(e);
        }
        if self.saved.keys().any(|(generation, _)| *generation <= g) {
            return Err(invalid("optimizer replay diverged from saved candidates"));
        }
        Ok(())
    }
}
