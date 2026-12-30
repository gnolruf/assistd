//! The user's grant of an app before `ui` reads or acts in its windows.

use std::collections::BTreeSet;
use std::sync::Arc;

use assistd_ipc::ConfirmSource;
use parking_lot::Mutex;

use crate::TurnContext;
use crate::policy::{
    ApprovalGate, Approvals, ConfirmationGate, ConfirmationRequest, Risk, Summary, Unattended,
};

const TOOL: &str = "ui";

/// The apps one agent may read and act in until its turn ends. Clones share them.
#[derive(Debug, Clone, Default)]
pub(crate) struct GrantedApps(Arc<Mutex<BTreeSet<String>>>);

impl GrantedApps {
    fn holds(&self, app: &str) -> bool {
        self.0.lock().contains(app)
    }

    fn grant(&self, app: &str) {
        self.0.lock().insert(app.to_owned());
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct AskedWindow<'a> {
    /// The subcommand that named the window.
    pub(super) op: &'a str,
    /// The id it was given.
    pub(super) id: &'a str,
    /// The app as `ui windows` names it; `None` for an app that gives no name.
    pub(super) app: Option<&'a str>,
    pub(super) title: &'a str,
}

/// Asks the user for each app before its windows are read, and keeps the grants.
#[derive(Debug)]
pub(super) struct AppGrants {
    approved: ApprovalGate,
}

impl AppGrants {
    /// Grants asked of `gate`, except for the apps in `approved`, which an "always"
    /// answer joins.
    pub(super) fn new(gate: Arc<dyn ConfirmationGate>, approved: Arc<Approvals>) -> Self {
        Self {
            approved: ApprovalGate::new(gate, approved),
        }
    }

    /// Whether the agent of `turn` may read and act in `asked`: its app was granted to it
    /// earlier in the turn or approved for good, or the user grants it now, for every window
    /// of the app until the turn ends. An app with no name is asked about every time. In
    /// a task run an approval for good does not count, only what the task allows.
    pub(super) async fn granted(&self, turn: &TurnContext, asked: AskedWindow<'_>) -> bool {
        let Some(app) = asked.app else {
            return self.approved.confirm_once(turn, request(asked)).await;
        };
        if turn.granted_apps().holds(app) {
            return true;
        }
        let granted = if turn.task_run().is_some() {
            self.approved.confirm_once(turn, request(asked)).await
        } else {
            self.approved.confirm(turn, app, || request(asked)).await
        };
        if granted {
            turn.granted_apps().grant(app);
        }
        granted
    }
}

fn request(asked: AskedWindow<'_>) -> ConfirmationRequest {
    let AskedWindow { op, id, app, title } = asked;
    let (reach, what, unattended) = match app {
        Some(app) => (
            format!("every window of {app}, until this turn ends"),
            format!("reading and acting in the windows of {app}"),
            Unattended::AppWindows(app.to_owned()),
        ),
        None => (
            "this window of an app that gives no name".to_owned(),
            "reading and acting in a window of an app that gives no name".to_owned(),
            Unattended::Never,
        ),
    };
    ConfirmationRequest {
        tool: TOOL.to_owned(),
        script: format!("{TOOL} {op} {id}"),
        matched_pattern: format!(
            "reads \"{title}\" and acts in it as you, outside the sandbox; a yes covers {reach}"
        ),
        summary: Summary::of(what),
        always_allow: app.map(str::to_owned).into_iter().collect(),
        risk: Risk::Elevated,
        unattended,
        source: ConfirmSource::Main,
    }
}

#[cfg(test)]
mod tests {
    use assistd_ipc::{PermissionMode, TaskAllowance, TaskId, TaskRunId};

    use super::*;
    use crate::commands::RecordingGate;
    use crate::commands::test_support::RecordingParking;
    use crate::policy::{Approval, ConfirmRouter, IpcConfirmationGate, OpenPrompts};

    fn asked<'a>(app: Option<&'a str>, title: &'a str) -> AskedWindow<'a> {
        AskedWindow {
            op: "tree",
            id: "6",
            app,
            title,
        }
    }

    #[tokio::test]
    async fn an_app_is_asked_about_once_for_all_its_windows_in_a_turn() {
        let gate = RecordingGate::new(true);
        let grants = AppGrants::new(gate.clone(), Arc::new(Approvals::unsaved()));
        let turn = TurnContext::default();

        assert!(
            grants
                .granted(&turn, asked(Some("firefox"), "Order form"))
                .await
        );
        assert!(grants.granted(&turn, asked(Some("firefox"), "Inbox")).await);
        let [request] = gate.requests().try_into().expect("one prompt for the app");
        assert_eq!(request.always_allow, ["firefox"]);
        assert_eq!(request.unattended, Unattended::AppWindows("firefox".into()));

        assert!(
            grants
                .granted(&turn, asked(Some("thunderbird"), "Inbox"))
                .await
        );
        assert_eq!(gate.requests().len(), 2, "another app asks");
        let later_turn = turn.clone().for_agent();
        assert!(
            grants
                .granted(&later_turn, asked(Some("firefox"), "Inbox"))
                .await
        );
        assert_eq!(
            gate.requests().len(),
            3,
            "a grant ends with its agent's turn"
        );

        assert!(grants.granted(&turn, asked(None, "untitled")).await);
        assert!(grants.granted(&turn, asked(None, "untitled")).await);
        let nameless = gate.requests().split_off(3);
        assert_eq!(nameless.len(), 2, "an app with no name asks every time");
        assert!(nameless[0].always_allow.is_empty());
        assert_eq!(nameless[0].unattended, Unattended::Never);
    }

    #[tokio::test]
    async fn an_app_approved_for_good_is_not_asked_about_and_a_denied_one_is_not_read() {
        let approved = Arc::new(Approvals::unsaved());
        approved.approve("firefox").await.expect("unsaved");
        let gate = RecordingGate::new(false);
        let grants = AppGrants::new(gate.clone(), approved);
        let turn = TurnContext::default();

        assert!(grants.granted(&turn, asked(Some("firefox"), "Inbox")).await);
        assert!(gate.requests().is_empty(), "{:?}", gate.requests());
        assert!(!grants.granted(&turn, asked(Some("Firefox"), "Inbox")).await);
        assert!(!grants.granted(&turn, asked(Some("Firefox"), "Inbox")).await);
        assert_eq!(gate.requests().len(), 2, "a denial grants nothing");
    }

    #[tokio::test]
    async fn a_task_run_works_only_in_apps_its_task_allows_whatever_is_approved_for_good() {
        let approved = Arc::new(Approvals::unsaved());
        approved.approve("firefox").await.expect("unsaved");
        let grants = AppGrants::new(Arc::new(IpcConfirmationGate), approved);
        let parking = Arc::new(RecordingParking {
            parked: Mutex::new(Vec::new()),
            answer: Approval::Once,
        });
        let router = ConfirmRouter::for_task_run(
            "r".into(),
            ConfirmSource::Task {
                task: TaskId(1),
                run: TaskRunId(1),
            },
            PermissionMode::AcceptEdits,
            None,
            Vec::from_iter(TaskAllowance::app_windows("thunderbird")),
            parking.clone(),
            OpenPrompts::default(),
        );
        let sub_agent = TurnContext::answered_by(router).for_agent();

        for app in ["thunderbird", "firefox", "firefox"] {
            assert!(grants.granted(&sub_agent, asked(Some(app), "Inbox")).await);
        }
        assert_eq!(
            *parking.parked.lock(),
            ["ui tree 6"],
            "only firefox asks, and its answer lasts until the agent's turn ends"
        );
    }
}
