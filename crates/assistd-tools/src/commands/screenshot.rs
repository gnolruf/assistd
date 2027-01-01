//! `screenshot [--full|--focused|--monitor=NAME]`: capture the screen
//! through `maim` (X11) or `grim` (Wayland) and attach the PNG in memory.

use std::sync::Arc;
use std::time::Duration;

use assistd_ipc::{Attachment, ImageMime};
use assistd_utils::text::human_size;
use assistd_wm::{Abilities, Ability, DisplayServer};
use async_trait::async_trait;

use crate::chain::Word;
use crate::command::{Command, CommandError, CommandInput, CommandOutput, Hint, Usage};
use crate::vision::VisionGate;

use capture::capture_target;

mod capture;
mod geometry;

pub(crate) use capture::{CaptureError, capture_rect};

const CAPTURE_TIMEOUT: Duration = Duration::from_secs(5);

const FOCUSED_USAGE: &str = " Pass --focused to capture only the currently focused window.";

const X11_TOOLS: &str = "Captures run maim. --monitor=<name> also runs xrandr, and \
    `xrandr --listmonitors` lists the names.\n\n";

const WAYLAND_TOOLS: &str = "Captures run grim, which takes --monitor=<name> as an output name.";

#[derive(Debug, Clone, PartialEq, Eq)]
enum Target {
    Full,
    Focused,
    Monitor(String),
}

impl Target {
    fn label(&self) -> &'static str {
        match self {
            Self::Full => "full-screen",
            Self::Focused => "focused-window",
            Self::Monitor(_) => "monitor",
        }
    }
}

/// `screenshot [--full|--focused|--monitor=NAME]`: capture the screen as a PNG
/// and attach it as a vision input for the next LLM turn.
#[derive(Debug)]
pub struct ScreenshotCommand {
    abilities: Abilities,
    gate: Arc<VisionGate>,
}

impl ScreenshotCommand {
    /// A `screenshot` command for the session `abilities` describes, offering `--focused`
    /// when it has a focus report, that refuses to run while `gate` reports no vision support.
    pub fn new(abilities: Abilities, gate: Arc<VisionGate>) -> Self {
        Self { abilities, gate }
    }

    /// The capture tools of the session's display server, and how to list its monitors.
    fn tools_usage(&self) -> String {
        match self.abilities.display {
            Some(DisplayServer::X11) => X11_TOOLS.to_string(),
            Some(DisplayServer::Wayland) if self.abilities.has(Ability::WindowControl) => {
                format!("{WAYLAND_TOOLS} `wm outputs` lists the names.\n\n")
            }
            Some(DisplayServer::Wayland) => format!("{WAYLAND_TOOLS}\n\n"),
            None => String::new(),
        }
    }
}

#[async_trait]
impl Command for ScreenshotCommand {
    fn name(&self) -> &'static str {
        "screenshot"
    }

    fn summary(&self) -> &'static str {
        if self.gate.supported() {
            "capture the screen as a PNG and attach it for the next LLM turn"
        } else {
            "(unavailable: model has no vision encoder)"
        }
    }

    fn usage(&self) -> Usage {
        let (synopsis, focused) = if self.abilities.has(Ability::FocusReport) {
            ("[--full|--focused|--monitor=<name>]", FOCUSED_USAGE)
        } else {
            ("[--full|--monitor=<name>]", "")
        };
        Usage::new(
            synopsis,
            format!(
                "Capture the screen and attach it as a vision input for the next \
                 LLM turn (kept in memory; never written to disk by default).\n\
                 \n\
                 Without arguments, captures the full screen (which on multi-head \
                 setups means the bounding box across all monitors; pass \
                 --monitor=<name> to capture a single output).{focused}\n\
                 \n\
                 {tools}\
                 Exit codes:\n  \
                   0   success (image attached)\n  \
                   1   capture backend exited non-zero\n  \
                   2   no display server, a target this session cannot capture, or bad args\n  \
                   127 capture binary not found (Install: hint follows)\n  \
                   137 capture timed out\n\
                 \n\
                 Privacy: the captured pixels are sent to the LLM as part of its \
                 next turn. Only enable this command in environments where that \
                 is acceptable.\n",
                tools = self.tools_usage(),
            ),
        )
    }

    async fn run(&self, input: CommandInput) -> Result<CommandOutput, CommandError> {
        if !self.gate.supported() {
            return Err(CommandError::failed(
                "vision not available: model does not support images",
                Hint::Use,
                "a model with mmproj loaded",
            ));
        }
        let target = parse_target(&input.args)
            .map_err(|what| CommandError::usage(what, "screenshot --full"))?;
        let display = self.abilities.display.ok_or_else(|| {
            CommandError::new(
                2,
                "the daemon sees no display server (no WAYLAND_DISPLAY or DISPLAY)",
                Hint::Try,
                "starting the daemon from a graphical session",
            )
        })?;
        let png = capture_target(display, &self.abilities, &target, CAPTURE_TIMEOUT).await?;
        Ok(attach_png(png, &target, display))
    }
}

fn attach_png(png: Vec<u8>, target: &Target, display: DisplayServer) -> CommandOutput {
    let stdout = format!(
        "captured PNG ({}, {}, backend={}); attached to next turn\n",
        human_size(png.len() as u64),
        target.label(),
        match display {
            DisplayServer::X11 => "x11",
            DisplayServer::Wayland => "wayland",
        },
    );
    CommandOutput {
        attachments: vec![Attachment::Image {
            mime: ImageMime::Png,
            bytes: png,
        }],
        ..CommandOutput::ok(stdout.into_bytes())
    }
}

fn parse_target(args: &[Word]) -> Result<Target, String> {
    let args: Vec<&str> = args.iter().map(Word::as_str).collect();
    match args.as_slice() {
        [] | ["--full"] => Ok(Target::Full),
        ["--focused"] => Ok(Target::Focused),
        ["--monitor"] => {
            Err("--monitor requires a value: --monitor=<name> (e.g. --monitor=DP-1)".into())
        }
        [flag] => match flag.strip_prefix("--monitor=") {
            Some("") => {
                Err("--monitor requires a name: --monitor=<name> (e.g. --monitor=DP-1)".into())
            }
            Some(name) => Ok(Target::Monitor(name.to_string())),
            None => Err(format!("unknown flag: {flag}")),
        },
        ["--monitor", ""] => Err("--monitor requires a non-empty name".into()),
        ["--monitor", name] => Ok(Target::Monitor((*name).to_string())),
        _ => Err("expects at most one flag (--full, --focused, or --monitor=<name>)".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TurnContext;
    use crate::chain::EntryBudget;
    use crate::command::run_rendered;

    fn args(raw: &[&str]) -> Vec<Word> {
        raw.iter().copied().map(Word::bare).collect()
    }

    #[test]
    fn parse_target_accepts_each_form() {
        let cases: [(&[&str], Target); 5] = [
            (&[], Target::Full),
            (&["--full"], Target::Full),
            (&["--focused"], Target::Focused),
            (&["--monitor=DP-1"], Target::Monitor("DP-1".into())),
            (&["--monitor", "HDMI-1"], Target::Monitor("HDMI-1".into())),
        ];
        for (raw, expected) in cases {
            assert_eq!(parse_target(&args(raw)), Ok(expected), "{raw:?}");
        }
    }

    #[tokio::test]
    async fn vision_disabled_returns_exact_error() {
        let cmd = ScreenshotCommand::new(Abilities::none(), VisionGate::new(false));
        let input = CommandInput {
            args: args(&["--full"]),
            stdin: None,
            scope: crate::FileScope::Host,
            turn: TurnContext::default(),
            entries: EntryBudget::default(),
        };
        let out = run_rendered(&cmd, input).await;
        assert_eq!(out.exit_code, 1);
        assert!(out.stdout.is_empty());
        assert_eq!(
            String::from_utf8_lossy(&out.stderr),
            "[error] screenshot: vision not available: model does not support images. \
             Use: a model with mmproj loaded\n"
        );
        assert!(out.attachments.is_empty());
    }
}
