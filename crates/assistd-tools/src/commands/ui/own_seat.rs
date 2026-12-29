//! The keyboard `ui` types with and the pointer it clicks with on a seat of the agent's
//! own: the seat's devices for one agent in one turn, the user's yes to each chord the
//! compositor may have bound, and the read of a field after typing, which shows whether
//! its app took the keys.

use std::sync::Arc;
use std::time::Duration;

use assistd_accessibility::{AccessibilityClient, AccessibilityError, NodeRef, NodeText};
use assistd_wm::{Chord, LayoutPoint, OwnSeat, PointerAction, SeatDevices, SeatError, WindowId};
use tokio::sync::Mutex;
use tokio::time::{Instant, sleep};

use super::never::{KeysRefused, keys_miss_terminals};
use super::once_no_prompt_is_open;
use super::seat::{CUT_OFF_WHILE_SENDING, Keys, SHORTCUT_REACH, Sent, on_the_seat};
use super::windows::WindowTarget;
use crate::TurnContext;
use crate::policy::{Approval, ConfirmationGate, ConfirmationRequest, OpenPrompts};

/// How much of a field is read to see whether typing changed it.
const READ_BACK_CHARS: usize = 4096;

const READ_BACK_POLL: Duration = Duration::from_millis(50);

/// How long an app has to show what was typed into one of its fields.
const READ_BACK_WAIT: Duration = Duration::from_secs(1);

#[derive(Debug)]
struct OwnUse {
    devices: Box<dyn SeatDevices>,
    /// The shortcuts the user has let the agent strike.
    shortcuts: Vec<Chord>,
}

/// One agent's use of its own seat in one turn: none until its first send. Clones
/// share it.
#[derive(Debug, Clone, Default)]
pub(crate) struct OwnSeatUse(Arc<Mutex<Option<OwnUse>>>);

impl OwnSeatUse {
    /// Take the agent's keyboard and pointer off the seat, which is then free for
    /// another agent.
    pub(crate) async fn leave(&self) {
        self.0.lock().await.take();
    }
}

/// Why keys were not sent from the agent's seat, or not all of them.
#[derive(Debug)]
pub(super) enum OwnSendError {
    /// The user did not allow the shortcut.
    Declined,
    /// The window is not one the compositor lists, so its seats cannot focus it.
    Unlisted,
    Seat(SeatError),
    /// The element did not take the focus inside its window.
    Element(AccessibilityError),
    Refused(KeysRefused),
    /// The field held after the typing what it held before: its app took no key from
    /// the seat.
    NotTaken,
}

impl From<SeatError> for OwnSendError {
    fn from(error: SeatError) -> Self {
        Self::Seat(error)
    }
}

/// What sends keys and clicks for `ui` from the agent's own seat.
#[derive(Debug)]
pub(super) struct OwnSeatInput {
    seat: Arc<dyn OwnSeat>,
    client: Arc<AccessibilityClient>,
    gate: Arc<dyn ConfirmationGate>,
    open_prompts: OpenPrompts,
}

impl OwnSeatInput {
    pub(super) fn new(
        seat: Arc<dyn OwnSeat>,
        client: Arc<AccessibilityClient>,
        gate: Arc<dyn ConfirmationGate>,
        open_prompts: OpenPrompts,
    ) -> Self {
        Self {
            seat,
            client,
            gate,
            open_prompts,
        }
    }

    /// Send the keys of `sent` to its window from the seat of `turn`'s agent, asking the
    /// user first for a shortcut new to the turn. Nothing is sent while a prompt is open, the
    /// window lacks the seat's focus or it holds a terminal; devices the compositor moved are
    /// given up.
    pub(super) async fn send(
        &self,
        turn: &TurnContext,
        sent: Sent<'_>,
    ) -> Result<(), OwnSendError> {
        let WindowTarget::Compositor(window) = sent.window.target else {
            return Err(OwnSendError::Unlisted);
        };
        let mut held = turn.own_seat().0.lock().await;
        let used = self.used(&mut held).await?;
        self.shortcut_allowed(turn, used, sent).await?;
        once_no_prompt_is_open(&self.open_prompts, turn).await;
        turn.say_if_cut_off(Some(CUT_OFF_WHILE_SENDING.to_owned()));
        let outcome = self.send_focused(used.devices.as_ref(), window, sent).await;
        turn.say_if_cut_off(None);
        if matches!(outcome, Err(OwnSendError::Seat(SeatError::DevicesMoved))) {
            *held = None;
        }
        outcome
    }

    /// Do `action` at `at` with the pointer on the seat of `turn`'s agent, which the
    /// user's own pointer does not follow. Devices the compositor moved are given up.
    pub(super) async fn point(
        &self,
        turn: &TurnContext,
        at: LayoutPoint,
        action: PointerAction,
    ) -> Result<(), SeatError> {
        let mut held = turn.own_seat().0.lock().await;
        let used = self.used(&mut held).await?;
        let outcome = used.devices.point(at, action).await;
        if matches!(outcome, Err(SeatError::DevicesMoved)) {
            *held = None;
        }
        outcome
    }

    /// The agent's use of the seat in `held`, begun with the seat's devices when it has
    /// none yet.
    async fn used<'a>(&self, held: &'a mut Option<OwnUse>) -> Result<&'a mut OwnUse, SeatError> {
        match held {
            Some(used) => Ok(used),
            None => Ok(held.insert(OwnUse {
                devices: self.seat.devices().await?,
                shortcuts: Vec::new(),
            })),
        }
    }

    async fn shortcut_allowed(
        &self,
        turn: &TurnContext,
        used: &mut OwnUse,
        sent: Sent<'_>,
    ) -> Result<(), OwnSendError> {
        let Some(shortcut) = sent
            .shortcut()
            .filter(|chord| !used.shortcuts.contains(chord))
        else {
            return Ok(());
        };
        let request = shortcut_request(sent, shortcut);
        if self.gate.confirm(turn, request).await == Approval::Deny {
            return Err(OwnSendError::Declined);
        }
        used.shortcuts.push(shortcut);
        Ok(())
    }

    async fn send_focused(
        &self,
        devices: &dyn SeatDevices,
        window: WindowId,
        sent: Sent<'_>,
    ) -> Result<(), OwnSendError> {
        devices.focus(window).await?;
        keys_miss_terminals(&self.client, sent)
            .await
            .map_err(OwnSendError::Refused)?;
        if let Some(element) = sent.element {
            self.client
                .grab_focus(element)
                .await
                .map_err(OwnSendError::Element)?;
        }
        match (sent.keys, sent.element) {
            (Keys::Chord(chord), _) => Ok(devices.strike(window, chord).await?),
            (Keys::Text(text), Some(field)) => self.type_into(devices, window, field, text).await,
            (Keys::Text(text), None) => Ok(devices.type_text(window, text).await?),
        }
    }

    /// Type `text` into `field`, and after its first characters check that the field
    /// changed: Enter or Tab may empty a field or leave it, so the check comes before
    /// the first of them.
    async fn type_into(
        &self,
        devices: &dyn SeatDevices,
        window: WindowId,
        field: &NodeRef,
        text: &str,
    ) -> Result<(), OwnSendError> {
        let (characters, rest) = text.split_at(text.find(['\n', '\t']).unwrap_or(text.len()));
        if !characters.is_empty() {
            let before = self.held(field).await;
            devices.type_text(window, characters).await?;
            if let Some(before) = before
                && !self.changes_from(field, &before).await
            {
                return Err(OwnSendError::NotTaken);
            }
        }
        Ok(devices.type_text(window, rest).await?)
    }

    /// What `field` holds; `None` when it cannot be read, as when it has gone.
    async fn held(&self, field: &NodeRef) -> Option<NodeText> {
        self.client.text(field, READ_BACK_CHARS).await.ok()
    }

    /// Whether `field` comes to hold something other than `before`, or can no longer
    /// be read, within [`READ_BACK_WAIT`].
    async fn changes_from(&self, field: &NodeRef, before: &NodeText) -> bool {
        let deadline = Instant::now() + READ_BACK_WAIT;
        loop {
            if self.held(field).await.as_ref() != Some(before) {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            sleep(READ_BACK_POLL).await;
        }
    }
}

fn shortcut_request(sent: Sent<'_>, shortcut: Chord) -> ConfirmationRequest {
    let why = format!(
        "strikes {shortcut} with a keyboard on the agent's own seat: {SHORTCUT_REACH}; a yes \
         covers {shortcut} until this turn ends"
    );
    let what = format!("striking {shortcut} with a keyboard on the agent's seat");
    on_the_seat(sent.script, why, what)
}
