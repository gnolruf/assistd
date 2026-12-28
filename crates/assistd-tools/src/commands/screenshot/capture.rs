//! Running the capture binaries and mapping their failures to output.

use std::io;
use std::time::Duration;

use assistd_ipc::attachment::MAX_IMAGE_BYTES;
use assistd_utils::text::human_size;
use assistd_wm::{Abilities, Ability, DisplayServer, Rect, WmError};
use tokio::process::Command as ProcCommand;

use super::Target;
use super::geometry::{grim_region, maim_region, parse_xrandr_monitor_geom};
use crate::command::{CommandError, Hint};
use crate::exec::{SPAWN_FAILED_EXIT, TIMEOUT_EXIT, WaitOutcome, capture, exit_code};

const STDERR_TAIL_LINES: usize = 20;

#[derive(Debug)]
pub(crate) enum CaptureError {
    BinaryMissing {
        binary: String,
    },
    Spawn {
        binary: String,
        msg: String,
    },
    Timeout,
    NonZero {
        binary: String,
        status: i32,
        stderr_tail: String,
    },
    EmptyOutput {
        binary: String,
    },
    TooLarge {
        size: usize,
    },
    NoFocusReport {
        compositor: &'static str,
    },
    FocusReport(WmError),
    NothingFocused,
    Parse {
        what: String,
    },
}

impl CaptureError {
    fn exit_code(&self) -> i32 {
        match self {
            Self::BinaryMissing { .. } => SPAWN_FAILED_EXIT,
            Self::Timeout => TIMEOUT_EXIT,
            Self::NoFocusReport { .. } => 2,
            Self::Spawn { .. }
            | Self::FocusReport(_)
            | Self::NothingFocused
            | Self::NonZero { .. }
            | Self::EmptyOutput { .. }
            | Self::TooLarge { .. }
            | Self::Parse { .. } => 1,
        }
    }

    fn recovery(&self) -> (String, Hint, String) {
        match self {
            Self::BinaryMissing { binary } => (
                format!("backend binary not found: {binary}"),
                Hint::Install,
                install_hint(binary).into(),
            ),
            Self::Spawn { binary, msg } => (
                format!("spawn failed: {binary}: {msg}"),
                Hint::Check,
                format!("{binary} runs from your shell"),
            ),
            Self::Timeout => (
                "capture timed out".into(),
                Hint::Try,
                "screenshot again or check the compositor is responsive".into(),
            ),
            Self::NonZero {
                binary,
                status,
                stderr_tail,
            } => {
                let what = if stderr_tail.is_empty() {
                    format!("{binary} exited {status}")
                } else {
                    format!("{binary} exited {status}: {stderr_tail}")
                };
                (what, Hint::Try, "a different target or backend".into())
            }
            Self::EmptyOutput { binary } => (
                format!("{binary} produced no image bytes"),
                Hint::Try,
                "screenshot --full".into(),
            ),
            Self::TooLarge { size } => (
                format!(
                    "captured PNG too large ({} > {} max)",
                    human_size(*size as u64),
                    human_size(MAX_IMAGE_BYTES),
                ),
                Hint::Try,
                "--focused, or capture a single monitor".into(),
            ),
            Self::NoFocusReport { compositor } => (
                format!("--focused: {compositor} has no {}", Ability::FocusReport),
                Hint::Use,
                "screenshot --full".into(),
            ),
            Self::FocusReport(error) => (
                format!("--focused: the focused window was not reported: {error}"),
                Hint::Try,
                "screenshot --full".into(),
            ),
            Self::NothingFocused => (
                "--focused: no window has focus".into(),
                Hint::Try,
                "screenshot --full".into(),
            ),
            Self::Parse { what } => (
                format!("failed to parse: {what}"),
                Hint::Try,
                "screenshot --full".into(),
            ),
        }
    }
}

impl From<CaptureError> for CommandError {
    fn from(error: CaptureError) -> Self {
        let (what, hint, recovery) = error.recovery();
        Self {
            exit: error.exit_code(),
            what,
            hint,
            recovery,
        }
    }
}

/// Capture `target` as PNG bytes with the capture tool of `display`.
pub(super) async fn capture_target(
    display: DisplayServer,
    abilities: &Abilities,
    target: &Target,
    deadline: Duration,
) -> Result<Vec<u8>, CaptureError> {
    match (display, target) {
        (DisplayServer::X11, Target::Full) => run_capture("maim", &[], deadline).await,
        (DisplayServer::X11, Target::Focused) => {
            let region = maim_region(focused_rect(abilities).await?);
            run_capture("maim", &["-g", &region], deadline).await
        }
        (DisplayServer::X11, Target::Monitor(name)) => capture_x11_monitor(name, deadline).await,
        (DisplayServer::Wayland, Target::Full) => run_capture("grim", &["-"], deadline).await,
        (DisplayServer::Wayland, Target::Focused) => {
            capture_rect(display, focused_rect(abilities).await?, deadline).await
        }
        (DisplayServer::Wayland, Target::Monitor(name)) => {
            run_capture("grim", &["-o", name, "-"], deadline).await
        }
    }
}

/// Capture `rect` of the layout of `display` as PNG bytes, without the pointer drawn
/// over it.
pub(crate) async fn capture_rect(
    display: DisplayServer,
    rect: Rect,
    deadline: Duration,
) -> Result<Vec<u8>, CaptureError> {
    match display {
        DisplayServer::X11 => {
            run_capture("maim", &["-u", "-g", &maim_region(rect)], deadline).await
        }
        DisplayServer::Wayland => {
            run_capture("grim", &["-g", &grim_region(rect), "-"], deadline).await
        }
    }
}

async fn capture_x11_monitor(monitor: &str, deadline: Duration) -> Result<Vec<u8>, CaptureError> {
    let raw = run_capture("xrandr", &["--listmonitors"], deadline).await?;
    let listing = String::from_utf8_lossy(&raw);
    let geom = parse_xrandr_monitor_geom(&listing, monitor).ok_or_else(|| CaptureError::Parse {
        what: format!("monitor `{monitor}` not found in xrandr output"),
    })?;
    run_capture("maim", &["-g", &geom], deadline).await
}

async fn focused_rect(abilities: &Abilities) -> Result<Rect, CaptureError> {
    let focus = abilities
        .focus
        .as_deref()
        .ok_or(CaptureError::NoFocusReport {
            compositor: abilities.name,
        })?;
    focus
        .focused_rect()
        .await
        .map_err(CaptureError::FocusReport)?
        .ok_or(CaptureError::NothingFocused)
}

/// Run `binary` and return its stdout, which must be non-empty and within
/// [`MAX_IMAGE_BYTES`].
async fn run_capture(
    binary: &str,
    args: &[&str],
    deadline: Duration,
) -> Result<Vec<u8>, CaptureError> {
    let mut cmd = ProcCommand::new(binary);
    cmd.args(args);
    let max_output = usize::try_from(MAX_IMAGE_BYTES).unwrap_or(usize::MAX);
    let captured = capture(cmd, None, &[], deadline, max_output)
        .await
        .map_err(|e| spawn_error(binary, &e))?;
    match captured.outcome {
        WaitOutcome::Exited(status) if status.success() => {}
        WaitOutcome::Exited(status) => {
            return Err(CaptureError::NonZero {
                binary: binary.to_string(),
                status: exit_code(status),
                stderr_tail: stderr_tail(&captured.stderr),
            });
        }
        WaitOutcome::WaitErr(e) => {
            return Err(CaptureError::Spawn {
                binary: binary.to_string(),
                msg: format!("wait: {e}"),
            });
        }
        WaitOutcome::Timeout => return Err(CaptureError::Timeout),
        WaitOutcome::Overflow => {
            return Err(CaptureError::TooLarge {
                size: captured.stdout.len(),
            });
        }
    }
    if captured.stdout.is_empty() {
        return Err(CaptureError::EmptyOutput {
            binary: binary.to_string(),
        });
    }
    Ok(captured.stdout)
}

fn spawn_error(binary: &str, err: &io::Error) -> CaptureError {
    if err.kind() == io::ErrorKind::NotFound {
        CaptureError::BinaryMissing {
            binary: binary.to_string(),
        }
    } else {
        CaptureError::Spawn {
            binary: binary.to_string(),
            msg: err.to_string(),
        }
    }
}

fn stderr_tail(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr);
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(STDERR_TAIL_LINES)..].join("\n")
}

fn install_hint(binary: &str) -> &'static str {
    match binary {
        "maim" => "pacman -S maim or apt install maim",
        "grim" => "pacman -S grim or apt install grim",
        _ => "the appropriate package for your distro",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn missing_binary_returns_127_with_install_hint() {
        let err = run_capture(
            "assistd-screenshot-not-a-real-bin-xyz",
            &[],
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, CaptureError::BinaryMissing { .. }), "{err:?}");
        let error = CommandError::from(err);
        assert_eq!(error.exit, 127);
        assert_eq!(
            error.line("screenshot"),
            "[error] screenshot: backend binary not found: assistd-screenshot-not-a-real-bin-xyz. \
             Install: the appropriate package for your distro\n"
        );
    }
}
