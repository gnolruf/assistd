//! How much text a "read" relay's inputs hold, measured by file size before
//! its sub-agent starts, so work too large for one sub-agent is split instead.

use std::fs::{self, Metadata};
use std::path::{Path, PathBuf};

use assistd_tools::{MountedInput, OpenedInput};

/// Bytes of text per token in the estimate, as the history counts them.
pub(crate) const BYTES_PER_TOKEN: u64 = 4;

/// Bytes one line of text is taken to hold where the model is told a size in lines.
pub(crate) const BYTES_PER_LINE: u64 = 40;

/// Parts named in a refusal, largest first.
const LARGEST_PARTS: usize = 8;

/// Files and directories one measurement visits before it gives up counting.
const MAX_ENTRIES: usize = 200_000;

/// An input to measure: the name its parts are listed under, and a path that opens it.
#[derive(Debug)]
pub(super) struct Measured {
    name: String,
    path: PathBuf,
}

impl Measured {
    /// `input` as `opened` holds it, measured there and named after the path it was
    /// handed over as.
    pub(super) fn held(input: &MountedInput, opened: &OpenedInput) -> Self {
        let name = input.source.file_name().map_or_else(
            || input.source.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );
        Self {
            name,
            path: opened.held_path(),
        }
    }

    /// The entries of the input named under it when it is a directory, else the input
    /// itself.
    fn parts(&self) -> Vec<(String, PathBuf)> {
        let Ok(entries) = fs::read_dir(&self.path) else {
            return vec![(self.name.clone(), self.path.clone())];
        };
        entries
            .flatten()
            .map(|entry| {
                let part = format!("{}/{}", self.name, entry.file_name().to_string_lossy());
                (part, entry.path())
            })
            .collect()
    }
}

/// An estimate of the tokens in an input; `capped` when counting stopped
/// at the limit, so the input holds at least that many.
#[derive(Debug, Clone, Copy)]
struct Estimate {
    tokens: u64,
    capped: bool,
}

/// A running count of bytes and entries, stopped at a byte limit.
struct Tally {
    bytes: u64,
    limit: u64,
    entries: usize,
}

/// Refuse `inputs` when they hold more than `limit` tokens of files, with a
/// message naming their largest parts so the caller can split them.
pub(super) fn check_inputs(inputs: &[Measured], limit: u64, target: u64) -> Result<(), String> {
    let paths: Vec<&Path> = inputs.iter().map(|input| input.path.as_path()).collect();
    let total = estimate(&paths, limit);
    if !total.capped && total.tokens <= limit {
        return Ok(());
    }
    let parts = largest_parts(inputs, limit)
        .iter()
        .map(|(name, size)| format!("{name} {}", size.render()))
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "its inputs hold {} of text, more than one sub-agent can get through (the limit is \
         about {}). Split the work into steps of one plan, of about {} or less each, \
         with a last step that joins their reports. Largest parts: {parts}. Leave \
         out build output and dependencies. If the task only searches the inputs instead of \
         reading them through, set \"search_only\": true on this step.",
        total.render(),
        thousands(limit),
        thousands(target)
    ))
}

impl Estimate {
    fn render(self) -> String {
        match (self.capped, self.tokens < 1000) {
            (true, _) => format!("over {}", thousands(self.tokens)),
            (false, true) => "under 1k tokens".to_string(),
            (false, false) => format!("about {}", thousands(self.tokens)),
        }
    }
}

impl Tally {
    fn new(limit_tokens: u64) -> Self {
        Self {
            bytes: 0,
            limit: limit_tokens.saturating_mul(BYTES_PER_TOKEN),
            entries: 0,
        }
    }

    /// Whether counting may go on: under the byte limit and the entry cap.
    fn open(&self) -> bool {
        self.bytes <= self.limit && self.entries < MAX_ENTRIES
    }

    /// Count the file or directory tree at `path`, described by `meta`,
    /// without following symlinks inside it.
    fn count(&mut self, path: &Path, meta: &Metadata) {
        self.entries += 1;
        if meta.is_file() {
            self.bytes = self.bytes.saturating_add(meta.len());
            return;
        }
        if !meta.is_dir() {
            return;
        }
        let Ok(entries) = fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            if !self.open() {
                return;
            }
            if let Ok(meta) = entry.metadata() {
                self.count(&entry.path(), &meta);
            }
        }
    }

    fn estimate(&self) -> Estimate {
        Estimate {
            tokens: text_tokens(self.bytes),
            capped: !self.open(),
        }
    }
}

/// The tokens `bytes` of file are estimated to hold as text.
pub(crate) fn text_tokens(bytes: u64) -> u64 {
    bytes / BYTES_PER_TOKEN
}

/// Tokens in all of `inputs`, counted up to just past `limit`.
fn estimate(inputs: &[&Path], limit: u64) -> Estimate {
    let mut tally = Tally::new(limit);
    for input in inputs {
        if let Ok(meta) = fs::metadata(input) {
            tally.count(input, &meta);
        }
    }
    tally.estimate()
}

/// Each input, or each entry of an input directory, with its estimate,
/// largest first.
fn largest_parts(inputs: &[Measured], limit: u64) -> Vec<(String, Estimate)> {
    let mut parts: Vec<(String, Estimate)> = inputs
        .iter()
        .flat_map(Measured::parts)
        .map(|(name, path)| (name, estimate(&[&path], limit)))
        .collect();
    parts.sort_by_key(|(_, size)| std::cmp::Reverse(size.tokens));
    parts.truncate(LARGEST_PARTS);
    parts
}

/// `tokens` rounded to the nearest thousand, as `12k tokens`.
fn thousands(tokens: u64) -> String {
    format!("{}k tokens", (tokens + 500) / 1000)
}
