//! The launch `wm open` and `ui open` share: the desktop entry their arguments name,
//! and the user's yes before it runs.

use std::path::Path;
use std::sync::Arc;

use assistd_ipc::{ConfirmSource, PlannedAction};
use assistd_wm::ExecCommand;

use super::desktop_entry::Executable;
use super::open::{LaunchEnv, OpenArgs, OpenError, PreparedLaunch, Subject};
use crate::TurnContext;
use crate::command::{CommandError, Hint};
use crate::exec::POLICY_DENIED_EXIT;
use crate::policy::{
    Approval, ApprovalGate, Approvals, ConfirmationGate, ConfirmationRequest, GrantNeed,
    JudgeContext, JudgedClass, Risk, Summary, Unattended, on_blocking_pool,
};

/// The command that asks for a launch, and where the window is to open.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LaunchSite<'a> {
    pub(crate) tool: &'static str,
    /// As a prompt says it, e.g. `"on workspace 2"`.
    pub(crate) place: &'a str,
}

/// A launch the user let run.
#[derive(Debug)]
pub(crate) struct ConfirmedLaunch {
    /// The application's name, from its desktop entry.
    pub(crate) app: String,
    pub(crate) command: ExecCommand,
}

/// Launches of installed applications as the user, each confirmed first.
#[derive(Debug)]
pub(crate) struct Launches {
    gate: Arc<dyn ConfirmationGate>,
    /// Desktop entries, each with the program it runs, that are launched without asking.
    apps: ApprovalGate,
    env: LaunchEnv,
}

impl Launches {
    /// Launches in `env` that ask `gate` for an application `approved_apps` lacks.
    pub(crate) fn new(
        gate: Arc<dyn ConfirmationGate>,
        approved_apps: Arc<Approvals>,
        env: LaunchEnv,
    ) -> Self {
        let apps = ApprovalGate::new(Arc::clone(&gate), approved_apps);
        Self { gate, apps, env }
    }

    /// The launch `args` name, once it is found and the user has let it run. The error is
    /// what `open` ends with when the application cannot be launched or the user says no.
    pub(crate) async fn confirmed_launch(
        &self,
        turn: &TurnContext,
        site: LaunchSite<'_>,
        args: OpenArgs,
    ) -> Result<ConfirmedLaunch, CommandError> {
        let env = self.env;
        let (args, prepared) = on_blocking_pool(move || {
            let prepared = PreparedLaunch::find(&args, env);
            (args, prepared)
        })
        .await;
        let launch = prepared.map_err(|e| open_failed(&e))?;
        if !self.confirmed(turn, site, &args, &launch).await {
            return Err(open_cancelled());
        }
        Ok(ConfirmedLaunch {
            app: launch.entry.name,
            command: launch.command,
        })
    }

    /// Whether the user, or in auto mode the safety judge, lets `launch` run. Approvals cover a
    /// launch with no files, URLs, or `--cwd` of an entry while it runs the program it was
    /// approved with; one that opens a URL or runs what sandboxed commands can write always asks.
    pub(super) async fn confirmed(
        &self,
        turn: &TurnContext,
        site: LaunchSite<'_>,
        args: &OpenArgs,
        launch: &PreparedLaunch,
    ) -> bool {
        let entry = &launch.entry;
        let approval = approval_key(launch, args);
        let caution = launch.executable.caution();
        let request = || ConfirmationRequest {
            tool: site.tool.to_string(),
            terms: Vec::new(),
            script: launch.command.as_str().to_string(),
            matched_pattern: format!(
                "opens {} ({}) {} as you, outside the sandbox{}",
                entry.name,
                entry.path.display(),
                site.place,
                caution
                    .as_deref()
                    .map_or_default(|caution| format!(". {caution}"))
            ),
            summary: launch_summary(launch, args),
            always_allow: approval.iter().cloned().collect(),
            risk: if approval.is_some() {
                Risk::Routine
            } else {
                Risk::Elevated
            },
            unattended: unattended_launch(launch, args),
            source: ConfirmSource::Main,
        };
        match &approval {
            Some(key) => self.apps.confirm(turn, key, request).await,
            None => self.gate.confirm(turn, request()).await != Approval::Deny,
        }
    }
}

/// The name `launch` is approved for good under: its entry and the program the entry runs.
/// None for a launch handed files, URLs or `--cwd`, or whose program cannot be pinned.
fn approval_key(launch: &PreparedLaunch, args: &OpenArgs) -> Option<String> {
    let program = launch.executable.pinned()?;
    (!args.has_targets_or_cwd())
        .then(|| format!("{} -> {}", launch.entry.path.display(), program.display()))
}

/// Opening a URL is egress, and a program sandboxed commands can write may have been replaced,
/// so no mode approves either; the safety judge may settle any other launch.
fn unattended_launch(launch: &PreparedLaunch, args: &OpenArgs) -> Unattended {
    if launch.opens_url || matches!(launch.executable, Executable::Writable(_)) {
        return Unattended::Never;
    }
    let grantable = match &args.subject {
        Subject::App(id) if approval_key(launch, args).is_some() => {
            vec![GrantNeed::Action(PlannedAction::App {
                desktop_entry: id.clone(),
            })]
        }
        _ => Vec::new(),
    };
    Unattended::Judged(JudgeContext {
        class: JudgedClass::Launch,
        cwd: None,
        why: format!(
            "it launches {} ({}) as the user, outside the sandbox, and the launch is not yet \
             approved",
            launch.entry.name,
            launch.entry.path.display()
        ),
        grantable,
    })
}

/// `launch` as `args` asks, in a sentence that names the file it is to show, with why its
/// program cannot be pinned, or else that it is handed files, URLs or a working directory.
fn launch_summary(launch: &PreparedLaunch, args: &OpenArgs) -> Summary {
    let name = &launch.entry.name;
    let shown = match &args.subject {
        Subject::File(file) => Path::new(file).file_name(),
        Subject::App(_) => None,
    };
    let what = match shown {
        Some(file) => format!("opening {} in {name}", file.to_string_lossy()),
        None => format!("opening {name}"),
    };
    let handed_targets = (shown.is_none() && args.has_targets_or_cwd())
        .then(|| "It is handed files, addresses or a folder to open.".to_string());
    Summary {
        what,
        why: launch.executable.caution().or(handed_targets),
    }
}

fn open_failed(err: &OpenError) -> CommandError {
    let (hint, recovery) = err.recovery();
    CommandError::failed(format_args!("open: {err}"), hint, recovery)
}

fn open_cancelled() -> CommandError {
    CommandError::new(
        POLICY_DENIED_EXIT,
        "open cancelled by user",
        Hint::Try,
        "a different approach",
    )
}
