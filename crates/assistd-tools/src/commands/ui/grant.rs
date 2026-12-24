//! The user's grant of an app before `ui` reads or acts in its windows, and the
//! windows it never reads or acts in, whatever was granted.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use assistd_ipc::ConfirmSource;
use assistd_wm::is_terminal_class;
use parking_lot::Mutex;

use crate::TurnContext;
use crate::policy::{
    ApprovalGate, Approvals, ConfirmationGate, ConfirmationRequest, Risk, Summary, Unattended,
};

const TOOL: &str = "ui";

/// What the name of an app that asks the user for a secret holds, in lower case: a
/// polkit agent, a pinentry, the prompter of a keyring or a wallet, an askpass.
const SECRET_PROMPT_MARKS: &[&str] = &[
    "polkit",
    "policykit",
    "pinentry",
    "gcr-prompter",
    "keyring",
    "kwalletd",
    "askpass",
];

/// Why the windows of an app are never read or acted in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NeverTarget {
    Terminal,
    SecretPrompt,
}

impl NeverTarget {
    /// What keeps `ui` out of the windows of the app named `app`, if anything does.
    pub(super) fn of_app(app: &str) -> Option<Self> {
        let lowered = app.to_lowercase();
        if is_terminal_class(app) {
            Some(Self::Terminal)
        } else if SECRET_PROMPT_MARKS
            .iter()
            .any(|mark| lowered.contains(mark))
        {
            Some(Self::SecretPrompt)
        } else {
            None
        }
    }
}

impl fmt::Display for NeverTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Terminal => "a terminal",
            Self::SecretPrompt => "a prompt for one of the user's secrets",
        })
    }
}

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

/// The window a grant is asked for.
#[derive(Debug, Clone, Copy)]
pub(super) struct AskedWindow<'a> {
    /// The id `ui tree` was given.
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

    /// Whether the agent of `turn` may read and act in `asked`: its app was granted to
    /// that agent earlier in the turn or approved for good, or the user grants it now,
    /// for every window of the app until the turn ends. A window of an app with no name
    /// is asked about every time.
    pub(super) async fn granted(&self, turn: &TurnContext, asked: AskedWindow<'_>) -> bool {
        let Some(app) = asked.app else {
            return self.approved.confirm_once(turn, request(asked)).await;
        };
        if turn.granted_apps().holds(app) {
            return true;
        }
        let granted = self.approved.confirm(turn, app, || request(asked)).await;
        if granted {
            turn.granted_apps().grant(app);
        }
        granted
    }
}

fn request(asked: AskedWindow<'_>) -> ConfirmationRequest {
    let AskedWindow { id, app, title } = asked;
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
        script: format!("{TOOL} tree {id}"),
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
    use super::*;
    use crate::commands::RecordingGate;

    fn asked<'a>(app: Option<&'a str>, title: &'a str) -> AskedWindow<'a> {
        AskedWindow {
            id: "6",
            app,
            title,
        }
    }

    #[test]
    fn terminals_and_prompts_for_secrets_are_never_targets() {
        for terminal in ["kitty", "foot", "org.kde.konsole", "com.mitchellh.ghostty"] {
            assert_eq!(
                NeverTarget::of_app(terminal),
                Some(NeverTarget::Terminal),
                "{terminal}"
            );
        }
        for prompt in [
            "polkit-gnome-authentication-agent-1",
            "org.kde.polkit-kde-authentication-agent-1",
            "hyprpolkitagent",
            "lxqt-policykit-agent",
            "Pinentry-gtk-2",
            "org.gnupg.pinentry-qt",
            "gcr-prompter",
            "org.gnome.keyring.SystemPrompter",
            "kwalletd6",
            "org.kde.ksshaskpass",
        ] {
            assert_eq!(
                NeverTarget::of_app(prompt),
                Some(NeverTarget::SecretPrompt),
                "{prompt}"
            );
        }
        for target in ["firefox", "org.gnome.Nautilus", "zenity", ""] {
            assert_eq!(NeverTarget::of_app(target), None, "{target}");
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
        assert_eq!(request.script, "ui tree 6");
        assert_eq!(
            request.matched_pattern,
            "reads \"Order form\" and acts in it as you, outside the sandbox; a yes covers \
             every window of firefox, until this turn ends"
        );
        assert_eq!(request.always_allow, ["firefox"]);
        assert_eq!(request.risk, Risk::Elevated);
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
        assert_eq!(gate.requests().len(), 2, "a denial is not remembered");
    }
}
