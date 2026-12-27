//! A seat and an output of the agent's own: the two abilities, and what each hands out.

use std::fmt;

use async_trait::async_trait;

use crate::{
    Chord, ExecCommand, InputError, LayoutPoint, PointerAction, WindowId, WmError, WmResult,
};

/// Why the agent's seat did not send what it was given.
#[derive(Debug, thiserror::Error)]
pub enum SeatError {
    #[error("another agent is using the seat")]
    InUse,
    /// A seat holds other input devices than when the agent's were made, so the agent's
    /// may be on the user's seat; nothing is sent.
    #[error("an input device has changed seat since the agent's devices were made")]
    DevicesMoved,
    #[error("the compositor lists no such window")]
    NoWindow,
    /// The window is on a workspace no output shows, where the seat's pointer cannot
    /// reach it.
    #[error("the window is not shown on any output")]
    Hidden,
    #[error("the window did not take the seat's focus")]
    Unfocused,
    #[error("the window lost the seat's focus after {typed} characters")]
    LostFocus { typed: usize },
    /// The text holds a character no key types; nothing was sent.
    #[error("{0:?} is a character no key types")]
    Untypable(char),
    /// The keyboard's layout has no key for this chord; nothing was sent.
    #[error("the keyboard layout has no key for {0}")]
    NoKey(Chord),
    #[error(transparent)]
    Compositor(#[from] WmError),
}

impl From<InputError> for SeatError {
    fn from(error: InputError) -> Self {
        match error {
            InputError::Untypable(character) => Self::Untypable(character),
            InputError::NoKey(chord) => Self::NoKey(chord),
            InputError::Compositor(error) => Self::Compositor(error),
        }
    }
}

/// Giving the agent a seat of its own, whose focus and pointer the user's seat does
/// not share.
#[async_trait]
pub trait OwnSeat: fmt::Debug + Send + Sync + 'static {
    /// Make the seat where the session has none yet. An app takes keys from the seat
    /// only if the seat was there when the app started, so the sooner the better.
    async fn make(&self) -> WmResult<()>;

    /// A keyboard and a pointer on the seat, which is made first where the session has
    /// none yet. One holder at a time: [`SeatError::InUse`] until the last is dropped.
    async fn devices(&self) -> Result<Box<dyn SeatDevices>, SeatError>;
}

/// The keyboard and the pointer on the agent's seat. Every send first checks that each
/// seat holds the devices it held when these were made, and fails with
/// [`SeatError::DevicesMoved`] otherwise. Dropping them takes both off the seat.
#[async_trait]
pub trait SeatDevices: fmt::Debug + Send + Sync + 'static {
    /// Give `window` the seat's keyboard focus, with the seat's pointer. A window no
    /// output shows is [`SeatError::Hidden`], whether or not it has the focus.
    async fn focus(&self, window: WindowId) -> Result<(), SeatError>;

    /// Type `text` key by key while `window` has the seat's focus; a line feed is
    /// Enter and a tab is Tab.
    async fn type_text(&self, window: WindowId, text: &str) -> Result<(), SeatError>;

    /// Strike `chord` if `window` has the seat's focus.
    async fn strike(&self, window: WindowId, chord: Chord) -> Result<(), SeatError>;

    /// Move the seat's pointer to `at`, then do `action` there.
    async fn point(&self, at: LayoutPoint, action: PointerAction) -> Result<(), SeatError>;
}

/// Adding outputs that no monitor shows.
#[async_trait]
pub trait HeadlessOutputs: fmt::Debug + Send + Sync + 'static {
    /// A new output, placed where the compositor puts it.
    async fn create(&self) -> WmResult<Box<dyn HeadlessOutput>>;
}

/// An output no monitor shows. It stays until [`unplug`](Self::unplug).
#[async_trait]
pub trait HeadlessOutput: fmt::Debug + Send + Sync + 'static {
    /// The output as the compositor names it, e.g. `"HEADLESS-1"`.
    fn name(&self) -> &str;

    /// Run `command` through the compositor's shell, detached from this process, with
    /// the windows of the process it starts opened on this output.
    async fn exec(&self, command: &ExecCommand) -> WmResult<()>;

    /// Remove the output. The compositor moves its windows to another one.
    async fn unplug(&self) -> WmResult<()>;
}
