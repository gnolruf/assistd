//! Where relays save a sub-agent's answer and the files it left, and deleting those no
//! stored sub-agent run names any more: the startup sweep, and the files a deleted turn,
//! run or task releases.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use tracing::{info, warn};
use uuid::Uuid;

use assistd_memory::SessionId;
use assistd_tools::policy::on_blocking_pool;

const ANSWER_EXTENSION: &str = "txt";

/// The extension of the directory beside an answer file that holds the files kept of
/// the same run's `out`.
const KEPT_OUT_EXTENSION: &str = "out";

const SAVED_DIR_MODE: u32 = 0o700;
const SAVED_FILE_MODE: u32 = 0o600;

/// The two directories relays save into, each in a subdirectory per session.
#[derive(Debug, Clone)]
pub struct AnswerDirs {
    /// For a relay whose history, or the history that called it, read this machine.
    pub read_host: PathBuf,
    /// For a relay that holds nothing read from this machine. Canonical.
    pub host_free: PathBuf,
}

impl AnswerDirs {
    /// A new answer file for `session`'s relay, among those that read this machine when
    /// `read_host`.
    pub(super) fn new_answer_file(&self, session: SessionId, read_host: bool) -> PathBuf {
        let dir = if read_host {
            &self.read_host
        } else {
            &self.host_free
        };
        dir.join(session.to_string())
            .join(format!("relay-{}.{ANSWER_EXTENSION}", Uuid::new_v4()))
    }

    /// Delete every answer and kept directory under either directory that `kept` names no
    /// answer of, then each session directory left empty. Must run before any relay saves.
    pub fn sweep(&self, kept: &HashSet<PathBuf>) {
        sweep_relay_answers(&self.read_host, kept);
        sweep_relay_answers(&self.host_free, kept);
    }
}

/// Where the files kept of a run's `out` are, given where its answer was saved.
pub(super) fn kept_out_dir(answer_file: &Path) -> PathBuf {
    answer_file.with_extension(KEPT_OUT_EXTENSION)
}

/// Create the new owner-only file `path` for writing, and its directories.
pub(super) fn create_saved_file(path: &Path) -> io::Result<File> {
    if let Some(dir) = path.parent() {
        DirBuilder::new()
            .recursive(true)
            .mode(SAVED_DIR_MODE)
            .create(dir)?;
    }
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(SAVED_FILE_MODE)
        .open(path)
}

fn sweep_relay_answers(answers_dir: &Path, kept: &HashSet<PathBuf>) {
    let sessions = match std::fs::read_dir(answers_dir) {
        Ok(sessions) => sessions,
        Err(error) if error.kind() == ErrorKind::NotFound => return,
        Err(error) => {
            warn!(
                "cannot sweep saved relay answers in {}: {error}",
                answers_dir.display()
            );
            return;
        }
    };
    let mut removed = 0;
    for session in sessions.flatten() {
        let session_dir = session.path();
        removed += sweep_session(&session_dir, kept);
        remove_if_empty(&session_dir);
    }
    if removed > 0 {
        info!(removed, "deleted saved relay answers no stored relay names");
    }
}

/// Delete the answers in `session_dir` that `kept` does not name, and the kept
/// directories of answers it does not name, returning how many entries that was.
fn sweep_session(session_dir: &Path, kept: &HashSet<PathBuf>) -> usize {
    let Ok(saved) = std::fs::read_dir(session_dir) else {
        return 0;
    };
    saved
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| !is_kept(path, kept))
        .filter(|path| {
            remove_saved(path)
                .inspect_err(|error| {
                    warn!(
                        "cannot delete saved relay files {}: {error}",
                        path.display()
                    );
                })
                .is_ok()
        })
        .count()
}

/// Whether `path` is an answer `kept` names, or the directory kept beside one.
fn is_kept(path: &Path, kept: &HashSet<PathBuf>) -> bool {
    kept.contains(path)
        || (path.extension() == Some(OsStr::new(KEPT_OUT_EXTENSION))
            && kept.contains(&path.with_extension(ANSWER_EXTENSION)))
}

/// Remove the answer file or kept directory at `path`, without following a symlink.
fn remove_saved(path: &Path) -> io::Result<()> {
    if std::fs::symlink_metadata(path)?.is_dir() {
        std::fs::remove_dir_all(path)
    } else {
        std::fs::remove_file(path)
    }
}

/// `remove_dir` refuses a directory that still holds anything.
fn remove_if_empty(dir: &Path) {
    let _ = std::fs::remove_dir(dir);
}

/// Delete saved relay answers no stored run names any more, each with the files kept
/// beside it; one already gone is fine.
pub(crate) async fn delete_answer_files(files: Vec<PathBuf>) {
    if files.is_empty() {
        return;
    }
    on_blocking_pool(move || {
        for file in &files {
            let deleted = [
                std::fs::remove_file(file),
                std::fs::remove_dir_all(kept_out_dir(file)),
            ];
            for error in deleted.into_iter().filter_map(Result::err) {
                if error.kind() != ErrorKind::NotFound {
                    warn!(
                        target: "assistd::relay",
                        file = %file.display(),
                        %error,
                        "cannot delete a saved relay answer or the files kept with it"
                    );
                }
            }
        }
    })
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweep_keeps_named_answers_with_their_kept_files_and_removes_the_rest() {
        let answers_dir = tempfile::tempdir().unwrap();
        let live = answers_dir.path().join("live");
        let gone = answers_dir.path().join("gone");
        std::fs::create_dir(&live).unwrap();
        std::fs::create_dir(&gone).unwrap();
        let kept = live.join("relay-kept.txt");
        for answer in [
            &kept,
            &live.join("relay-orphan.txt"),
            &gone.join("relay-old.txt"),
        ] {
            std::fs::write(answer, "answer").unwrap();
            let out = kept_out_dir(answer);
            std::fs::create_dir(&out).unwrap();
            std::fs::write(out.join("table.csv"), "a,b").unwrap();
        }

        sweep_relay_answers(answers_dir.path(), &HashSet::from([kept.clone()]));

        let mut left: Vec<_> = std::fs::read_dir(&live)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        left.sort();
        assert_eq!(left, [kept_out_dir(&kept), kept.clone()]);
        assert!(kept_out_dir(&kept).join("table.csv").exists());
        assert!(!gone.exists());
    }
}
