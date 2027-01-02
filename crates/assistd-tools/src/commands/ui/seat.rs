//! The keyboard `ui` types with and the pointer it clicks with on the user's own seat:
//! the user's yes to each and to each chord the compositor may have bound, the check
//! that a key's target has the focus, and what goes back when the agent's run ends.

use std::sync::Arc;
use std::time::Duration;

use assistd_accessibility::{AccessibilityClient, AccessibilityError, App, NodeRef, State};
use assistd_ipc::ConfirmSource;
use assistd_wm::{
    Abilities, Chord, CompositorProcess, FocusReport, FocusedWindowContext, InputError, Keyboard,
    Keyboards, LayoutPoint, Pointer, PointerAction, Pointers, SendCheck, WindowControl, WindowId,
    WmError,
};
use async_trait::async_trait;
use tokio::sync::Mutex;
use tokio::time::{Instant, sleep};

use super::elements::ViewedWindow;
use super::never::{KeysRefused, keys_miss_terminals};
use super::once_no_prompt_is_open;
use super::setup::session_enabled;
use super::windows::WindowTarget;
use crate::TurnContext;
use crate::policy::{
    Approval, ConfirmationGate, ConfirmationRequest, OpenPrompts, Risk, Summary, Unattended,
};

const TOOL: &str = "ui";

pub(super) const CUT_OFF_WHILE_SENDING: &str = "ui was cut off while it sent keys, and some of them may \
    have arrived. Read the window again before sending more.";

pub(super) const SHORTCUT_REACH: &str = "if your compositor or desktop has bound it, the binding runs, \
    outside the sandbox, and the window never gets the key";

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

#[derive(Debug, Default)]
struct SeatUse {
    /// `None` until the user allows one.
    keyboard: Option<Box<dyn Keyboard>>,
    /// `None` until the user allows one.
    pointer: Option<Box<dyn Pointer>>,
    taken: Option<TakenFocus>,
    /// The shortcuts the user has let the agent strike.
    shortcuts: Vec<Chord>,
}

/// One agent's use of the user's seat in one turn: no device until the user allows it.
/// Clones share it.
#[derive(Debug, Clone, Default)]
pub(crate) struct SharedSeat(Arc<Mutex<SeatUse>>);

impl SharedSeat {
    /// Take the agent's keyboard and pointer off the seat, then give the focus back to
    /// the window it was taken from.
    pub(crate) async fn give_back(&self) {
        let SeatUse {
            keyboard,
            pointer,
            taken,
            ..
        } = std::mem::take(&mut *self.0.lock().await);
        drop((keyboard, pointer));
        if let Some(TakenFocus { windows, from }) = taken
            && let Err(error) = windows.focus(&from).await
        {
            tracing::debug!(target: "assistd::tools", "ui: focus not given back to {from}: {error}");
        }
    }
}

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

impl Sent<'_> {
    /// The chord of the send, when the compositor may have bound it to a command.
    pub(super) fn shortcut(&self) -> Option<Chord> {
        match self.keys {
            Keys::Chord(chord) if chord.is_shortcut() => Some(chord),
            Keys::Chord(_) | Keys::Text(_) => None,
        }
    }
}

/// A window the agent's pointer is sent into, and the command that sends it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pointed<'a> {
    /// The command, as the user is shown it.
    pub(super) script: &'a str,
    pub(super) app: &'a str,
    pub(super) title: &'a str,
}

/// Why the pointer on the user's seat did not act.
#[derive(Debug)]
pub(super) enum PointError {
    /// The user has not allowed a pointer on their seat.
    Declined,
    NoPointer(WmError),
    Stopped(WmError),
}

/// Why keys were not sent, or not all of them.
#[derive(Debug)]
pub(super) enum SendError {
    /// The user did not allow a keyboard on their seat, or the shortcut.
    Declined,
    NoKeyboard(WmError),
    FocusRefused(WmError),
    CompositorOffBus {
        session_enabled: Option<bool>,
    },
    CompositorUnidentified,
    /// The accessibility bus did not say whether the compositor is on it.
    CompositorUnknown(AccessibilityError),
    /// The window did not have the focus in time; `told_compositor` when the
    /// compositor was told to give it.
    Unfocused {
        told_compositor: bool,
    },
    /// The element did not take the focus inside its window.
    Element(AccessibilityError),
    Refused(KeysRefused),
    /// The window lost the focus once `typed` characters had been sent.
    LostFocus {
        typed: usize,
    },
    Keys(InputError),
}

struct WhileFocused<'a> {
    keys: &'a SeatInput,
    window: &'a ViewedWindow,
    compositor: Option<&'a App>,
}

#[async_trait]
impl SendCheck for WhileFocused<'_> {
    async fn may_send(&self) -> bool {
        self.keys.has_focus(self.window, self.compositor).await
    }
}

/// Whether `focused`, the window a compositor reports the keyboard focus in, can be
/// `target`: it is that window, or one the report does not tell from it, of the same
/// process or of a process it does not name. No window is `target` when none is focused.
fn can_be_focused(target: WindowTarget, focused: Option<&FocusedWindowContext>) -> bool {
    match (target, focused) {
        (_, None) => false,
        (WindowTarget::Compositor(id), Some(focused)) => focused.id == Some(id),
        (WindowTarget::OfApp { pid, .. }, Some(focused)) => {
            focused.pid.is_none_or(|owner| owner == pid)
        }
    }
}

/// What sends keys and clicks for `ui` on the user's seat: the compositor's keyboards,
/// and its ways to tell which window has the focus and to move it.
#[derive(Debug)]
pub(super) struct SeatInput {
    keyboards: Arc<dyn Keyboards>,
    windows: Option<Arc<dyn WindowControl>>,
    focus: Option<Arc<dyn FocusReport>>,
    client: Arc<AccessibilityClient>,
    gate: Arc<dyn ConfirmationGate>,
    open_prompts: OpenPrompts,
}

impl SeatInput {
    /// `None` when `compositor` makes no keyboards.
    pub(super) fn new(
        compositor: &Abilities,
        client: Arc<AccessibilityClient>,
        gate: Arc<dyn ConfirmationGate>,
        open_prompts: OpenPrompts,
    ) -> Option<Self> {
        Some(Self {
            keyboards: compositor.keyboards.clone()?,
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

    /// Send the keys of `sent` from the keyboard of `turn`'s agent, asking first for a keyboard
    /// it lacks and a shortcut new to the turn. Nothing is sent while a prompt is open, another
    /// window has the focus or the window holds a terminal.
    pub(super) async fn send(&self, turn: &TurnContext, sent: Sent<'_>) -> Result<(), SendError> {
        let mut used = turn.shared_seat().0.lock().await;
        let SeatUse {
            keyboard,
            taken,
            shortcuts,
            ..
        } = &mut *used;
        let keyboard = match keyboard {
            Some(keyboard) => keyboard,
            None => {
                let allowed = self.allowed_keyboard(turn, sent).await?;
                shortcuts.extend(sent.shortcut());
                keyboard.insert(allowed)
            }
        };
        self.shortcut_allowed(turn, shortcuts, sent).await?;
        once_no_prompt_is_open(&self.open_prompts, turn).await;
        turn.say_if_cut_off(Some(CUT_OFF_WHILE_SENDING.to_owned()));
        let outcome = self.send_focused(keyboard.as_ref(), taken, sent).await;
        turn.say_if_cut_off(None);
        outcome
    }

    /// Have the user allow the agent of `turn` a pointer on their seat, which `pointers`
    /// then makes, unless they have in this turn.
    pub(super) async fn pointer_allowed(
        &self,
        turn: &TurnContext,
        pointers: &dyn Pointers,
        pointed: Pointed<'_>,
    ) -> Result<(), PointError> {
        let mut used = turn.shared_seat().0.lock().await;
        if used.pointer.is_some() {
            return Ok(());
        }
        let request = pointer_request(pointed, self.windows.is_some());
        if self.gate.confirm(turn, request).await == Approval::Deny {
            return Err(PointError::Declined);
        }
        let pointer = pointers.pointer().await;
        used.pointer = Some(pointer.map_err(PointError::NoPointer)?);
        Ok(())
    }

    /// Do `action` at `at`, a position in `window`, with the pointer the user allowed
    /// the agent of `turn`: the user's own pointer goes there.
    pub(super) async fn point(
        &self,
        turn: &TurnContext,
        window: WindowId,
        at: LayoutPoint,
        action: PointerAction,
    ) -> Result<(), PointError> {
        let mut used = turn.shared_seat().0.lock().await;
        let SeatUse { pointer, taken, .. } = &mut *used;
        let Some(pointer) = pointer else {
            return Err(PointError::Declined);
        };
        if let (None, Some(windows)) = (&taken, &self.windows) {
            let from = self.focused_window().await.filter(|from| *from != window);
            *taken = from.map(|from| TakenFocus {
                windows: Arc::clone(windows),
                from,
            });
        }
        pointer.act(at, action).await.map_err(PointError::Stopped)
    }

    async fn send_focused(
        &self,
        keyboard: &dyn Keyboard,
        taken: &mut Option<TakenFocus>,
        sent: Sent<'_>,
    ) -> Result<(), SendError> {
        let compositor = self.compositor_app(keyboard).await?;
        let while_focused = WhileFocused {
            keys: self,
            window: sent.window,
            compositor: compositor.as_ref(),
        };
        self.bring_focus(taken, &while_focused).await?;
        keys_miss_terminals(&self.client, sent)
            .await
            .map_err(SendError::Refused)?;
        if let Some(element) = sent.element {
            self.client
                .grab_focus(element)
                .await
                .map_err(SendError::Element)?;
        }
        let (typed, wanted) = match sent.keys {
            Keys::Text(text) => {
                let typed = keyboard.type_text(text, &while_focused).await;
                (typed.map_err(SendError::Keys)?, text.chars().count())
            }
            Keys::Chord(_) if !while_focused.may_send().await => (0, 1),
            Keys::Chord(chord) => {
                let struck = keyboard.strike(chord).await;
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

    async fn allowed_keyboard(
        &self,
        turn: &TurnContext,
        sent: Sent<'_>,
    ) -> Result<Box<dyn Keyboard>, SendError> {
        let request = seat_request(sent, self.moves_window(sent.window).is_some());
        if self.gate.confirm(turn, request).await == Approval::Deny {
            return Err(SendError::Declined);
        }
        let keyboard = self.keyboards.keyboard().await;
        keyboard.map_err(SendError::NoKeyboard)
    }

    async fn shortcut_allowed(
        &self,
        turn: &TurnContext,
        allowed: &mut Vec<Chord>,
        sent: Sent<'_>,
    ) -> Result<(), SendError> {
        let Some(shortcut) = sent.shortcut().filter(|chord| !allowed.contains(chord)) else {
            return Ok(());
        };
        let request = shortcut_request(sent, shortcut);
        if self.gate.confirm(turn, request).await == Approval::Deny {
            return Err(SendError::Declined);
        }
        allowed.push(shortcut);
        Ok(())
    }

    /// What tells the compositor to focus `window`, with the id it knows the window by.
    fn moves_window(&self, window: &ViewedWindow) -> Option<(&Arc<dyn WindowControl>, WindowId)> {
        match (window.target, &self.windows) {
            (WindowTarget::Compositor(id), Some(windows)) => Some((windows, id)),
            _ => None,
        }
    }

    /// Have the window of `focused` focused: by the compositor where it can be told to,
    /// and by the user, who is waited for, where it cannot.
    async fn bring_focus(
        &self,
        taken: &mut Option<TakenFocus>,
        focused: &WhileFocused<'_>,
    ) -> Result<(), SendError> {
        let window = focused.window;
        if focused.may_send().await {
            return Ok(());
        }
        let moved = self.moves_window(window);
        if let Some((windows, id)) = moved {
            let from = self.focused_window().await.filter(|from| *from != id);
            windows.focus(&id).await.map_err(SendError::FocusRefused)?;
            if taken.is_none() {
                *taken = from.map(|from| TakenFocus {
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
        while !focused.may_send().await {
            if Instant::now() >= deadline {
                return Err(SendError::Unfocused { told_compositor });
            }
            sleep(FOCUS_POLL).await;
        }
        Ok(())
    }

    /// Whether `window` has the keyboard focus: its own `active` state says so, so does
    /// the compositor where it reports the focus, and `compositor` has no other window
    /// active. A launcher that takes the keyboard and is no window fails one of them.
    async fn has_focus(&self, window: &ViewedWindow, compositor: Option<&App>) -> bool {
        self.compositor_agrees(window).await
            && self.is_active(window).await
            && match compositor {
                Some(compositor) => !self.has_other_active_window(compositor, window).await,
                None => true,
            }
    }

    /// The app on the accessibility bus that is the process `keyboard`'s keys reach
    /// before any window; `None` where they reach no compositor first. Fails where they
    /// reach one that cannot be asked whether it takes them.
    async fn compositor_app(&self, keyboard: &dyn Keyboard) -> Result<Option<App>, SendError> {
        let process = match keyboard.compositor_process() {
            CompositorProcess::NotFirst => return Ok(None),
            CompositorProcess::Known(process) => process,
            CompositorProcess::Unidentified => return Err(SendError::CompositorUnidentified),
        };
        let apps = self.client.apps().await;
        let mut apps = apps.map_err(SendError::CompositorUnknown)?.into_iter();
        match apps.find(|app| app.pid == process) {
            Some(compositor) => Ok(Some(compositor)),
            None => Err(SendError::CompositorOffBus {
                session_enabled: session_enabled(&self.client).await,
            }),
        }
    }

    /// Whether `app` has an active window that is not `window`, as a compositor has while
    /// its overview is open. A list that cannot be read counts as one.
    async fn has_other_active_window(&self, app: &App, window: &ViewedWindow) -> bool {
        let Ok(windows) = self.client.windows(app).await else {
            return true;
        };
        windows
            .iter()
            .any(|other| other.reference != window.frame && other.states.contains(State::Active))
    }

    /// Whether the compositor's report of the keyboard focus can mean `window`, as it
    /// always can where the compositor reports none. A report that fails means no window.
    async fn compositor_agrees(&self, window: &ViewedWindow) -> bool {
        let Some(report) = &self.focus else {
            return true;
        };
        let focused = report.keyboard_focus().await.unwrap_or_else(|error| {
            tracing::debug!(target: "assistd::tools", "ui: no focus report: {error}");
            None
        });
        can_be_focused(window.target, focused.as_ref())
    }

    async fn is_active(&self, window: &ViewedWindow) -> bool {
        let states = self.client.states(&window.frame).await;
        states.is_ok_and(|states| states.contains(State::Active))
    }

    async fn focused_window(&self) -> Option<WindowId> {
        let report = self.focus.as_ref()?;
        report.keyboard_focus().await.ok().flatten()?.id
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
    let shortcut = sent.shortcut().map_or_else(String::new, |shortcut| {
        format!("; this send strikes {shortcut}: {SHORTCUT_REACH}")
    });
    let why = format!(
        "types into \"{title}\" with a keyboard on your own seat, where keys go to whichever \
         window has the focus: {focus}, and nothing is sent while another window has it; a \
         yes covers everything the agent types into the apps you granted until this turn \
         ends, with no prompt for each send; only a chord that holds ctrl or alt or strikes \
         a function key is asked about by itself{shortcut}"
    );
    let what = format!("typing into {app} with a keyboard on your seat");
    on_the_seat(sent.script, why, what)
}

fn pointer_request(pointed: Pointed<'_>, compositor_moves_focus: bool) -> ConfirmationRequest {
    let Pointed { script, app, title } = pointed;
    let focus = if compositor_moves_focus {
        ", and the window that had the focus gets it back when the agent is done"
    } else {
        ""
    };
    let why = format!(
        "clicks and scrolls in \"{title}\" with a pointer on your own seat: your pointer jumps to \
         where the agent points, and the window under it takes the focus{focus}; nothing is \
         clicked while another window lies over that one; a yes covers every click and scroll \
         in the apps you granted until this turn ends, with no prompt for each"
    );
    let what = format!("clicking in {app} with a pointer on your seat");
    on_the_seat(script, why, what)
}

fn shortcut_request(sent: Sent<'_>, shortcut: Chord) -> ConfirmationRequest {
    let why = format!(
        "strikes {shortcut} with the keyboard on your own seat: {SHORTCUT_REACH}; a yes \
         covers {shortcut} until this turn ends"
    );
    let what = format!("striking {shortcut} with a keyboard on your seat");
    on_the_seat(sent.script, why, what)
}

/// A request to do `what` by running `script`, asked because of `why`. No permission
/// mode answers it, and no yes to it outlasts the turn.
pub(super) fn on_the_seat(script: &str, why: String, what: String) -> ConfirmationRequest {
    ConfirmationRequest {
        tool: TOOL.to_owned(),
        terms: Vec::new(),
        script: script.to_owned(),
        matched_pattern: why,
        summary: Summary::of(what),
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
    fn only_a_window_the_compositor_can_mean_by_its_report_has_the_focus() {
        let listed = WindowTarget::Compositor(WindowId::new(6).expect("an id"));
        let of_app = WindowTarget::OfApp { pid: 200, index: 1 };
        let focused = |id: u64, pid: Option<u32>| FocusedWindowContext {
            id: WindowId::new(id),
            pid,
            ..FocusedWindowContext::default()
        };

        assert!(!can_be_focused(listed, None), "no window has the focus");
        assert!(!can_be_focused(of_app, None), "no window has the focus");
        for (target, report, expected) in [
            (listed, focused(6, None), true),
            (listed, focused(7, Some(200)), false),
            (of_app, focused(7, Some(200)), true),
            (of_app, focused(7, Some(201)), false),
            (of_app, focused(7, None), true),
        ] {
            assert_eq!(
                can_be_focused(target, Some(&report)),
                expected,
                "{report:?}"
            );
        }
    }

    #[test]
    fn no_mode_answers_for_the_seat_or_a_shortcut_and_the_shortcut_is_shown() {
        let window = ViewedWindow {
            target: WindowTarget::OfApp { pid: 200, index: 1 },
            frame: node_ref(":1.7", "/inbox"),
            pid: Some(200),
            app: "firefox".into(),
            title: "Inbox".into(),
        };
        let alt_d: Chord = "alt+d".parse().expect("a chord");
        let strikes_alt_d = Sent {
            script: "ui key 200:1 alt+d",
            window: &window,
            element: None,
            keys: Keys::Chord(alt_d),
        };

        assert_eq!(strikes_alt_d.shortcut(), Some(alt_d));
        for asked in [
            seat_request(strikes_alt_d, true),
            shortcut_request(strikes_alt_d, alt_d),
        ] {
            assert!(asked.always_allow.is_empty(), "{asked:?}");
            assert_eq!(asked.unattended, Unattended::Never);
            assert!(asked.matched_pattern.contains("strikes alt+d"), "{asked:?}");
        }
    }
}
