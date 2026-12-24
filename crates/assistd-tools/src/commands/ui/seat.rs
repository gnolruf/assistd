//! The keyboard `ui` types with on the user's own seat: the user's yes to it, the check
//! that its target has the focus before every send, and what goes back when the
//! agent's run ends.

use std::sync::Arc;
use std::time::Duration;

use assistd_accessibility::{AccessibilityClient, AccessibilityError, NodeRef, State};
use assistd_ipc::ConfirmSource;
use assistd_wm::{
    Abilities, Chord, FocusReport, FocusedWindowContext, Input, InputError, Keyboard, SendCheck,
    WindowControl, WindowId, WmError,
};
use async_trait::async_trait;
use tokio::sync::Mutex;
use tokio::time::{Instant, sleep};

use super::elements::ViewedWindow;
use super::once_no_prompt_is_open;
use super::windows::WindowTarget;
use crate::TurnContext;
use crate::policy::{
    Approval, ConfirmationGate, ConfirmationRequest, OpenPrompts, Risk, Summary, Unattended,
};

const TOOL: &str = "ui";

const CUT_OFF_WHILE_SENDING: &str = "ui was cut off while it sent keys, and some of them may \
    have arrived. Read the window again before sending more.";

const FOCUS_POLL: Duration = Duration::from_millis(50);

/// How long a window has to take the focus the compositor was told to give it.
const FOCUS_SETTLE: Duration = Duration::from_secs(2);

/// How long the user has to give a window the focus where the compositor cannot be told to.
const FOCUS_BY_USER: Duration = Duration::from_secs(15);

/// The window that had the focus before the agent's first send moved it.
#[derive(Debug)]
struct TakenFocus {
    windows: Arc<dyn WindowControl>,
    from: WindowId,
}

/// A keyboard on the user's seat, and the focus to give back with it.
#[derive(Debug)]
struct SeatUse {
    keyboard: Box<dyn Keyboard>,
    taken: Option<TakenFocus>,
}

/// One agent's use of the user's seat in one turn: none until the user allows it.
/// Clones share it.
#[derive(Debug, Clone, Default)]
pub(crate) struct SharedSeat(Arc<Mutex<Option<SeatUse>>>);

impl SharedSeat {
    /// Take the agent's keyboard off the seat, then give the focus back to the window
    /// it was taken from.
    pub(crate) async fn give_back(&self) {
        let Some(SeatUse { keyboard, taken }) = self.0.lock().await.take() else {
            return;
        };
        drop(keyboard);
        if let Some(TakenFocus { windows, from }) = taken
            && let Err(error) = windows.focus(&from).await
        {
            tracing::debug!(target: "assistd::tools", "ui: focus not given back to {from}: {error}");
        }
    }
}

/// The keys of one send.
#[derive(Debug, Clone, Copy)]
pub(super) enum Keys<'a> {
    Text(&'a str),
    Chord(Chord),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Sent<'a> {
    /// The command, as the user is shown it.
    pub(super) script: &'a str,
    pub(super) window: &'a ViewedWindow,
    /// What takes the focus inside the window before the keys are sent.
    pub(super) element: Option<&'a NodeRef>,
    pub(super) keys: Keys<'a>,
}

/// Why keys were not sent, or not all of them.
#[derive(Debug)]
pub(super) enum SendError {
    /// The user did not allow a keyboard on their seat.
    Declined,
    NoKeyboard(WmError),
    FocusRefused(WmError),
    /// The window did not have the focus in time; `told_compositor` when the
    /// compositor was told to give it.
    Unfocused {
        told_compositor: bool,
    },
    /// The element did not take the focus inside its window.
    Element(AccessibilityError),
    /// The window lost the focus once `typed` characters had been sent.
    LostFocus {
        typed: usize,
    },
    Keys(InputError),
}

/// Lets keys be sent for as long as a window has the focus.
struct WhileFocused<'a> {
    keys: &'a SeatKeys,
    window: &'a ViewedWindow,
}

#[async_trait]
impl SendCheck for WhileFocused<'_> {
    async fn may_send(&self) -> bool {
        self.keys.has_focus(self.window).await
    }
}

/// What a compositor's focus report says of a window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reported {
    Focused,
    /// Another window has the focus, or none has.
    Elsewhere,
    /// The focus is in a window the report does not tell from this one: a window of the
    /// same process, or one whose process it does not name.
    InItsProcess,
}

impl Reported {
    fn of(target: WindowTarget, focused: Option<&FocusedWindowContext>) -> Self {
        match (target, focused) {
            (_, None) => Self::Elsewhere,
            (WindowTarget::Compositor(id), Some(focused)) if focused.id == Some(id) => {
                Self::Focused
            }
            (WindowTarget::Compositor(_), Some(_)) => Self::Elsewhere,
            (WindowTarget::OfApp { pid, .. }, Some(focused)) => {
                if focused.pid.is_none_or(|owner| owner == pid) {
                    Self::InItsProcess
                } else {
                    Self::Elsewhere
                }
            }
        }
    }
}

/// What sends keys for `ui`: the compositor's keyboards, and its ways to tell which
/// window has the focus and to move it.
#[derive(Debug)]
pub(super) struct SeatKeys {
    input: Arc<dyn Input>,
    windows: Option<Arc<dyn WindowControl>>,
    focus: Option<Arc<dyn FocusReport>>,
    client: Arc<AccessibilityClient>,
    gate: Arc<dyn ConfirmationGate>,
    open_prompts: OpenPrompts,
}

impl SeatKeys {
    /// `None` when `compositor` has no input ability.
    pub(super) fn new(
        compositor: &Abilities,
        client: Arc<AccessibilityClient>,
        gate: Arc<dyn ConfirmationGate>,
        open_prompts: OpenPrompts,
    ) -> Option<Self> {
        Some(Self {
            input: compositor.input.clone()?,
            windows: compositor.windows.clone(),
            focus: compositor.focus.clone(),
            client,
            gate,
            open_prompts,
        })
    }

    /// Whether the compositor gives a window the focus when told to, or only the user can.
    pub(super) fn moves_focus(&self) -> bool {
        self.windows.is_some()
    }

    /// Send the keys of `sent` to its window from the keyboard of `turn`'s agent, which
    /// the user is asked for when the agent has none yet. Nothing is sent while a prompt
    /// is open, or while another window has the focus.
    pub(super) async fn send(&self, turn: &TurnContext, sent: Sent<'_>) -> Result<(), SendError> {
        let mut seat = turn.shared_seat().0.lock().await;
        let used = match &mut *seat {
            Some(used) => used,
            None => seat.insert(self.allowed(turn, sent).await?),
        };
        once_no_prompt_is_open(&self.open_prompts, turn).await;
        turn.say_if_cut_off(Some(CUT_OFF_WHILE_SENDING.to_owned()));
        let outcome = self.send_focused(used, sent).await;
        turn.say_if_cut_off(None);
        outcome
    }

    async fn send_focused(&self, used: &mut SeatUse, sent: Sent<'_>) -> Result<(), SendError> {
        self.bring_focus(used, sent.window).await?;
        if let Some(element) = sent.element {
            self.client
                .grab_focus(element)
                .await
                .map_err(SendError::Element)?;
        }
        let while_focused = WhileFocused {
            keys: self,
            window: sent.window,
        };
        let (typed, wanted) = match sent.keys {
            Keys::Text(text) => {
                let typed = used.keyboard.type_text(text, &while_focused).await;
                (typed.map_err(SendError::Keys)?, text.chars().count())
            }
            Keys::Chord(_) if !while_focused.may_send().await => (0, 1),
            Keys::Chord(chord) => {
                let struck = used.keyboard.strike(chord).await;
                struck.map_err(SendError::Keys)?;
                (1, 1)
            }
        };
        if typed < wanted {
            Err(SendError::LostFocus { typed })
        } else {
            Ok(())
        }
    }

    async fn allowed(&self, turn: &TurnContext, sent: Sent<'_>) -> Result<SeatUse, SendError> {
        let request = seat_request(sent, self.moves_window(sent.window).is_some());
        if self.gate.confirm(turn, request).await == Approval::Deny {
            return Err(SendError::Declined);
        }
        let keyboard = self.input.keyboard().await;
        Ok(SeatUse {
            keyboard: keyboard.map_err(SendError::NoKeyboard)?,
            taken: None,
        })
    }

    /// What tells the compositor to focus `window`, with the id it knows the window by.
    fn moves_window(&self, window: &ViewedWindow) -> Option<(&Arc<dyn WindowControl>, WindowId)> {
        match (window.target, &self.windows) {
            (WindowTarget::Compositor(id), Some(windows)) => Some((windows, id)),
            _ => None,
        }
    }

    /// Have `window` focused: by the compositor where it can be told to, and by the user,
    /// who is waited for, where it cannot.
    async fn bring_focus(
        &self,
        used: &mut SeatUse,
        window: &ViewedWindow,
    ) -> Result<(), SendError> {
        if self.has_focus(window).await {
            return Ok(());
        }
        let moved = self.moves_window(window);
        if let Some((windows, id)) = moved {
            let from = self.focused_window().await;
            windows.focus(&id).await.map_err(SendError::FocusRefused)?;
            if used.taken.is_none() {
                used.taken = from.map(|from| TakenFocus {
                    windows: Arc::clone(windows),
                    from,
                });
            }
        }
        let told_compositor = moved.is_some();
        let wait = if told_compositor {
            FOCUS_SETTLE
        } else {
            FOCUS_BY_USER
        };
        let deadline = Instant::now() + wait;
        while !self.has_focus(window).await {
            if Instant::now() >= deadline {
                return Err(SendError::Unfocused { told_compositor });
            }
            sleep(FOCUS_POLL).await;
        }
        Ok(())
    }

    /// Whether `window` has the keyboard focus: by the compositor's report where there
    /// is one, and by the window's own `active` state where there is none, or it cannot
    /// tell the windows of a process apart.
    async fn has_focus(&self, window: &ViewedWindow) -> bool {
        let Some(report) = &self.focus else {
            return self.is_active(window).await;
        };
        let focused = report.focused_context().await.unwrap_or_else(|error| {
            tracing::debug!(target: "assistd::tools", "ui: no focus report: {error}");
            None
        });
        match Reported::of(window.target, focused.as_ref()) {
            Reported::Focused => true,
            Reported::Elsewhere => false,
            Reported::InItsProcess => self.is_active(window).await,
        }
    }

    async fn is_active(&self, window: &ViewedWindow) -> bool {
        let states = self.client.states(&window.frame).await;
        states.is_ok_and(|states| states.contains(State::Active))
    }

    async fn focused_window(&self) -> Option<WindowId> {
        let report = self.focus.as_ref()?;
        report.focused_context().await.ok().flatten()?.id
    }
}

fn seat_request(sent: Sent<'_>, compositor_moves_focus: bool) -> ConfirmationRequest {
    let ViewedWindow { app, title, .. } = sent.window;
    let focus = if compositor_moves_focus {
        "the window is given the focus for each send, and the window that had it gets it \
         back when the agent is done"
    } else {
        "nothing is sent until you give the window the focus"
    };
    ConfirmationRequest {
        tool: TOOL.to_owned(),
        script: sent.script.to_owned(),
        matched_pattern: format!(
            "types into \"{title}\" with a keyboard on your own seat, where keys go to \
             whichever window has the focus: {focus}, and nothing is sent while another \
             window has it; a yes covers this turn"
        ),
        summary: Summary::of(format!("typing into {app} with a keyboard on your seat")),
        always_allow: Vec::new(),
        risk: Risk::Elevated,
        unattended: Unattended::Never,
        source: ConfirmSource::Main,
    }
}

#[cfg(test)]
mod tests {
    use assistd_accessibility::test_support::node_ref;

    use super::*;

    #[test]
    fn only_the_window_the_compositor_reports_focused_has_the_focus() {
        let listed = WindowTarget::Compositor(WindowId::new(6).expect("an id"));
        let of_app = WindowTarget::OfApp { pid: 200, index: 1 };
        let focused = |id: u64, pid: Option<u32>| FocusedWindowContext {
            id: WindowId::new(id),
            pid,
            ..FocusedWindowContext::default()
        };

        assert_eq!(Reported::of(listed, None), Reported::Elsewhere);
        assert_eq!(Reported::of(of_app, None), Reported::Elsewhere);
        for (target, report, expected) in [
            (listed, focused(6, None), Reported::Focused),
            (listed, focused(7, Some(200)), Reported::Elsewhere),
            (of_app, focused(7, Some(200)), Reported::InItsProcess),
            (of_app, focused(7, Some(201)), Reported::Elsewhere),
            (of_app, focused(7, None), Reported::InItsProcess),
        ] {
            assert_eq!(Reported::of(target, Some(&report)), expected, "{report:?}");
        }
    }

    #[test]
    fn the_seat_is_asked_for_every_turn_and_no_mode_answers_for_the_user() {
        let window = ViewedWindow {
            target: WindowTarget::OfApp { pid: 200, index: 1 },
            frame: node_ref(":1.7", "/inbox"),
            app: "firefox".into(),
            title: "Inbox".into(),
        };
        let sent = Sent {
            script: "ui type 3 hello",
            window: &window,
            element: None,
            keys: Keys::Text("hello"),
        };

        let request = seat_request(sent, false);

        assert!(request.always_allow.is_empty());
        assert_eq!(request.unattended, Unattended::Never);
        assert_eq!(request.script, "ui type 3 hello");
        assert!(request.matched_pattern.contains("\"Inbox\""));
    }
}
