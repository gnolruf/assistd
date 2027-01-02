//! Why a window has no tree to read, and what `ui setup` says the session and each
//! such window need before it has one.

use std::fmt::{self, Write};
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use assistd_accessibility::{AccessibilityClient, Node, WalkLimits};

use super::lines::{MAX_NAME_CHARS, untrusted_line};
use super::never::NeverTarget;
use super::windows::WindowRow;
use crate::policy::on_blocking_pool;

const RENDERER_FLAG: &str = "--force-renderer-accessibility";

/// A file every Chromium-based app, an Electron one too, keeps beside its executable.
const CHROMIUM_RESOURCES: &str = "chrome_100_percent.pak";

/// More nodes than a Chromium window has while its pages publish nothing.
const BARE_FRAME_LIMITS: WalkLimits = WalkLimits {
    max_nodes: 16,
    deadline: Duration::from_secs(1),
};

const PUBLISHING: &str = "An app publishes what its windows show only if accessibility was on, \
    for the session or for the app itself, when the app started.";

pub(super) const SWITCH_ON: &str =
    "busctl --user set-property org.a11y.Bus /org/a11y/bus org.a11y.Status IsEnabled b true";

pub(super) const SWITCH_COST: &str = "while it is on, any program the user runs can read what \
    every app shows, over the accessibility bus";

const SESSION_CHANGE_BY_OPEN: &str = "  or: once the user has closed such an app, `ui open \
    <app>` starts it with accessibility on for that app alone, and the session stays as it \
    is.\n";

const RESTART_CHANGE: &str = "  change: the user closes the app and starts it again.\n  \
    cost: what the app has open and has not saved.\n  \
    An app that still publishes nothing after that has none to offer, as a game has not, and \
    cannot be read.\n";

const RENDERER_CHANGE: &str = "  change: a line `--force-renderer-accessibility` in the app's \
    flags file, then the user closes the app and starts it again. Chrome on Arch reads \
    ~/.config/chrome-flags.conf and Chromium ~/.config/chromium-flags.conf; an app with no \
    such file is started with the flag as an argument. The app publishes only when \
    accessibility is also on, for the session or because `ui open` started it.\n  \
    cost: the app builds a tree of every page it shows, which takes some of its speed and \
    memory.\n";

const UNLISTED_NOTE: &str = "  No setup changes this: the app has several windows and none \
    it lists has this title. Read `ui windows` again once the title has settled.\n";

const NEVER_NOTE: &str = "  No setup changes this.\n";

const HOLDS_TERMINAL_NOTE: &str = "  No setup changes this. An app that is no terminal itself \
    can be read once the user has closed every terminal inside it.\n";

const NOT_THE_AGENTS: &str = "\nNone of these changes is yours to make or to offer to make";

const NO_WAY_IN: &str = ", and no other command gets into a window that cannot be read. Stop \
    working in such a window";

const ONLY_BY_SIGHT: &str = ". Until one is made, `ui look` shows such a window as an image, \
    and `ui click` and `ui scroll`, where `ui` has them, act at a position in it; nothing \
    reads its text and no key reaches it. When the task needs more than that, stop working \
    in the window";

const HAND_OVER: &str = ", read no other in its place, and tell whoever set your task which \
    window it is and, as the lines above say them, what is missing, every change that fixes \
    it and what each change costs. A question is too short to hold that: write it out as \
    plain text before you call `raise`, or as your answer. The user decides. Never close or \
    restart an app of the user's.\n";

/// Why a window has no tree that can be read, by the most likely cause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NoTree {
    Never(NeverTarget),
    /// A Chromium-based app that was started without [`RENDERER_FLAG`].
    RendererOff,
    /// Its app is not on the bus, and the session tells apps to stay off it.
    SessionOff,
    /// Its app is not on the bus though the session tells apps to be there.
    NotOnBus,
    /// Its app is on the bus and lists no frame that is this window.
    Unlisted,
}

impl NoTree {
    /// In the order `ui setup` prints them.
    const ALL: [Self; 6] = [
        Self::SessionOff,
        Self::NotOnBus,
        Self::RendererOff,
        Self::Unlisted,
        Self::Never(NeverTarget::Terminal),
        Self::Never(NeverTarget::SecretPrompt),
    ];

    /// Whether a change to the user's setup would give the window a tree.
    pub(super) fn needs_setup(self) -> bool {
        matches!(self, Self::RendererOff | Self::SessionOff | Self::NotOnBus)
    }

    /// What `ui setup` says under the windows of this cause, `open` telling whether the
    /// agent can launch an app itself.
    fn change(self, open: bool) -> String {
        match self {
            Self::SessionOff if open => format!("{}{SESSION_CHANGE_BY_OPEN}", session_change()),
            Self::SessionOff => session_change(),
            Self::NotOnBus => RESTART_CHANGE.to_owned(),
            Self::RendererOff => RENDERER_CHANGE.to_owned(),
            Self::Unlisted => UNLISTED_NOTE.to_owned(),
            Self::Never(NeverTarget::Terminal) => HOLDS_TERMINAL_NOTE.to_owned(),
            Self::Never(NeverTarget::SecretPrompt) => NEVER_NOTE.to_owned(),
        }
    }
}

impl fmt::Display for NoTree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Never(never) => write!(f, "{never}, which ui never reads"),
            Self::RendererOff => write!(f, "started without {RENDERER_FLAG}"),
            Self::SessionOff => f.write_str("accessibility is off for the session"),
            Self::NotOnBus => f.write_str("started before accessibility was on, or has none"),
            Self::Unlisted => f.write_str("its app lists no window with this title"),
        }
    }
}

/// The subcommands of `ui` that a setup report may point the agent to.
#[derive(Debug, Clone, Copy)]
pub(super) struct Offered {
    /// Whether the agent can launch an app itself.
    pub(super) open: bool,
    /// Whether the agent can look at a window that has no tree.
    pub(super) look: bool,
}

/// What the session tells apps to publish, and what each of some windows lacks.
#[derive(Debug)]
pub(super) struct Survey {
    session_enabled: Option<bool>,
    /// Per window, in the order they were given: `None` for one that can be read.
    pub(super) no_trees: Vec<Option<NoTree>>,
}

impl Survey {
    /// Reads the session's switch, and for each of `rows` why it cannot be read, if it
    /// cannot.
    pub(super) async fn of(client: &AccessibilityClient, rows: &[WindowRow]) -> Self {
        let session_enabled = session_enabled(client).await;
        let mut no_trees = Vec::with_capacity(rows.len());
        for row in rows {
            no_trees.push(frame_or_cause(client, row, session_enabled).await.err());
        }
        Self {
            session_enabled,
            no_trees,
        }
    }

    pub(super) fn session_is_off(&self) -> bool {
        self.session_enabled == Some(false)
    }

    /// How many of the windows a change to the user's setup would make readable.
    pub(super) fn needing_setup(&self) -> usize {
        let causes = self.no_trees.iter().flatten();
        causes.filter(|cause| cause.needs_setup()).count()
    }

    /// What `ui setup` prints of `rows`, the windows this survey is of. `every_window`
    /// says whether the rows hold the windows that publish nothing too.
    pub(super) fn report(
        &self,
        rows: &[WindowRow],
        every_window: bool,
        offered: Offered,
    ) -> String {
        let Offered { open, look } = offered;
        let readable = self.no_trees.iter().filter(|cause| cause.is_none()).count();
        let mut out = format!(
            "accessibility for the session: {}\nwindows that can be read: {readable} of {}\n\
             {PUBLISHING}\n",
            match self.session_enabled {
                Some(true) => "on",
                Some(false) => "off",
                None => "unknown, its switch could not be read",
            },
            rows.len()
        );
        for cause in NoTree::ALL {
            let of_cause = rows.iter().zip(&self.no_trees);
            let of_cause: Vec<&WindowRow> = of_cause
                .filter(|(_, no_tree)| **no_tree == Some(cause))
                .map(|(row, _)| row)
                .collect();
            if !of_cause.is_empty() {
                let _ = writeln!(out, "\n{cause}:");
                of_cause.into_iter().for_each(|row| push_row(&mut out, row));
                out.push_str(&cause.change(open));
            }
        }
        if !every_window {
            out.push_str(&self.unlisted_windows(open));
        }
        if self.needing_setup() > 0 || !every_window {
            let way_in = if look { ONLY_BY_SIGHT } else { NO_WAY_IN };
            let _ = write!(out, "{NOT_THE_AGENTS}{way_in}{HAND_OVER}");
        }
        out
    }

    /// What is said of the windows `ui windows` cannot list, where it lists only those
    /// the apps publish.
    fn unlisted_windows(&self, open: bool) -> String {
        let cause = if self.session_is_off() {
            NoTree::SessionOff
        } else {
            NoTree::NotOnBus
        };
        format!(
            "\nThe compositor does not say which process a window belongs to, so `ui windows` \
             lists only the windows apps publish. A window missing from it most likely has \
             this cause: {cause}.\n{}",
            cause.change(open)
        )
    }
}

fn session_change() -> String {
    format!(
        "  change: the user turns accessibility on for the session, then closes each app that is \
         to be read and starts it again, because an app reads the switch only as it starts. \
         This command turns it on until they log out:\n    {SWITCH_ON}\n  cost: {SWITCH_COST}.\n"
    )
}

fn push_row(out: &mut String, row: &WindowRow) {
    let _ = writeln!(
        out,
        "  {}\t{}\t{}",
        row.target,
        untrusted_line(&row.app, MAX_NAME_CHARS),
        untrusted_line(&row.title, MAX_NAME_CHARS)
    );
}

/// The root of the tree of `row`, or why it has none that can be read.
pub(super) async fn readable_frame<'a>(
    client: &AccessibilityClient,
    row: &'a WindowRow,
) -> Result<&'a Node, NoTree> {
    frame_or_cause(client, row, session_enabled(client).await).await
}

/// [`readable_frame`] with the session's switch as `session_enabled` has it.
async fn frame_or_cause<'a>(
    client: &AccessibilityClient,
    row: &'a WindowRow,
    session_enabled: Option<bool>,
) -> Result<&'a Node, NoTree> {
    if let Some(never) = NeverTarget::of_window(row).await {
        return Err(NoTree::Never(never));
    }
    if renderer_is_off(client, row).await {
        return Err(NoTree::RendererOff);
    }
    row.frame.own().ok_or(match (row.on_bus, session_enabled) {
        (true, _) => NoTree::Unlisted,
        (false, Some(false)) => NoTree::SessionOff,
        (false, _) => NoTree::NotOnBus,
    })
}

/// `org.a11y.Status IsEnabled`; `None` when it could not be read.
pub(super) async fn session_enabled(client: &AccessibilityClient) -> Option<bool> {
    match client.session_enabled().await {
        Ok(enabled) => Some(enabled),
        Err(error) => {
            tracing::debug!(target: "assistd::tools", "ui: no session switch: {error}");
            None
        }
    }
}

/// Whether `row` belongs to a Chromium-based app started without [`RENDERER_FLAG`] and
/// shows next to nothing: it has no frame, or a walk of its frame ends within
/// [`BARE_FRAME_LIMITS`].
async fn renderer_is_off(client: &AccessibilityClient, row: &WindowRow) -> bool {
    let Some(pid) = row.pid else {
        return false;
    };
    if !on_blocking_pool(move || is_flagless_chromium(pid)).await {
        return false;
    }
    match row.frame.own() {
        Some(frame) => {
            let walked = client.tree(&frame.reference, BARE_FRAME_LIMITS).await;
            walked.is_ok_and(|tree| tree.stopped.is_none())
        }
        None => true,
    }
}

/// Whether the process is a Chromium-based app started without [`RENDERER_FLAG`]. Reads
/// `/proc` and the app's directory, so it blocks.
fn is_flagless_chromium(pid: u32) -> bool {
    let process = PathBuf::from(format!("/proc/{pid}"));
    let is_chromium = fs::read_link(process.join("exe")).is_ok_and(|executable| {
        let beside = executable.parent();
        beside.is_some_and(|directory| directory.join(CHROMIUM_RESOURCES).is_file())
    });
    is_chromium
        && fs::read(process.join("cmdline")).is_ok_and(|arguments| !forces_renderer(&arguments))
}

/// Whether `arguments`, a process's command line as `/proc` holds it, has [`RENDERER_FLAG`].
fn forces_renderer(arguments: &[u8]) -> bool {
    arguments.split(|byte| *byte == 0).any(|argument| {
        let value = argument.strip_prefix(RENDERER_FLAG.as_bytes());
        value.is_some_and(|value| value.is_empty() || value.starts_with(b"="))
    })
}
