//! Running a session's own query tool, such as `hyprctl`, to completion.

use std::path::Path;
use std::process::Stdio;

use assistd_utils::program::find_program;
use tokio::process::Command;

use crate::{Ability, WM_IPC_TIMEOUT, WmError, WmResult};

/// Whether `binary` is on `PATH` for this user to run. Logs why when it is not, and
/// that the session has no `ability` without it.
pub(crate) fn installed(binary: &'static str, ability: Ability) -> bool {
    let path = std::env::var_os("PATH").unwrap_or_default();
    match find_program(Path::new(binary), &path) {
        Ok(_) => true,
        Err(e) => {
            tracing::info!(
                target: "assistd::wm",
                "{binary}: {e}; the session has no {ability} without it"
            );
            false
        }
    }
}

/// What `binary args` prints, given [`WM_IPC_TIMEOUT`] to finish. Fails
/// with [`WmError::Ipc`] when `binary` cannot be started, and with
/// [`WmError::Rejected`] and its stderr when it exits non-zero.
pub(crate) async fn run(binary: &'static str, args: &[&str]) -> WmResult<Vec<u8>> {
    let mut command = Command::new(binary);
    command.args(args).stdin(Stdio::null()).kill_on_drop(true);
    let output = tokio::time::timeout(WM_IPC_TIMEOUT, command.output())
        .await
        .map_err(|_| WmError::Timeout(WM_IPC_TIMEOUT))?
        .map_err(|e| WmError::ipc(binary, e))?;
    if output.status.success() {
        Ok(output.stdout)
    } else {
        Err(WmError::Rejected(format!(
            "{binary}: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )))
    }
}
