//! The restore token of the user's last yes to the desktop's dialog, in an owner-only file
//! of its own.

use std::fs::{self, DirBuilder};
use std::io::{self, ErrorKind};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

use tokio::task::spawn_blocking;

use assistd_utils::fs::replace_private_file;

const FILE_NAME: &str = "remote-desktop-token";

/// Mode of the directory the token file is created in.
const TOKEN_DIR_MODE: u32 = 0o700;

#[derive(Debug)]
pub(super) struct TokenFile {
    path: PathBuf,
}

impl TokenFile {
    /// `$XDG_STATE_HOME/assistd/remote-desktop-token`; `None` when there is no state
    /// directory.
    pub(super) fn in_state_dir() -> Option<Self> {
        let path = dirs::state_dir()?.join("assistd").join(FILE_NAME);
        Some(Self { path })
    }

    /// The token kept; `None` when there is none, or the file cannot be read.
    pub(super) async fn read(&self) -> Option<String> {
        let path = self.path.clone();
        let read = spawn_blocking(move || fs::read_to_string(path)).await;
        match read {
            Ok(Ok(token)) => Some(token.trim().to_owned()).filter(|token| !token.is_empty()),
            Ok(Err(error)) if error.kind() == ErrorKind::NotFound => None,
            Ok(Err(error)) => {
                tracing::warn!(target: "assistd::wm", "restore token not read: {error}");
                None
            }
            Err(_) => None,
        }
    }

    /// Keep `token` in place of the one kept, or none when it is `None`. A failure is
    /// logged, and costs the user the desktop's dialog once more.
    pub(super) async fn replace(&self, token: Option<String>) {
        let path = self.path.clone();
        let replaced = spawn_blocking(move || match token {
            Some(token) => write(&path, &token),
            None => remove(&path),
        });
        if let Ok(Err(error)) = replaced.await {
            tracing::warn!(target: "assistd::wm", "restore token not kept: {error}");
        }
    }
}

fn write(path: &Path, token: &str) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        DirBuilder::new()
            .recursive(true)
            .mode(TOKEN_DIR_MODE)
            .create(parent)?;
    }
    replace_private_file(path, token.as_bytes())
}

fn remove(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}
