//! Typed error for the calls on a compositor's abilities.

use std::time::Duration;

/// Why a call on one of a compositor's abilities failed.
#[derive(thiserror::Error, Debug)]
pub enum WmError {
    /// The initial connect failed, or the reconnection supervisor is
    /// mid-backoff.
    #[error("compositor IPC disconnected")]
    Disconnected,

    /// The compositor accepted the IPC frame but rejected the command, or
    /// its query tool exited with an error.
    #[error("compositor rejected command: {0}")]
    Rejected(String),

    /// The IPC call exceeded its timeout.
    #[error("IPC timed out after {0:?}")]
    Timeout(Duration),

    /// The user's own keyboard was in use where a key sent would share its state: a key
    /// stayed down on it, or a lock or its layout changed while keys were being sent.
    #[error("the user's keyboard is in use")]
    KeyboardInUse,

    /// The user's own pointer was in use where a click sent would share its state: a
    /// button of it or a modifier key stayed down.
    #[error("the user's pointer is in use")]
    PointerInUse,

    /// The user said no in the desktop's own dialog, which a session through its portal
    /// opens with, or left it unanswered.
    #[error("the user did not allow it in the desktop's dialog")]
    Declined,

    /// The IPC exchange named by `op` failed in transport.
    #[error("{op}: {source}")]
    Ipc {
        op: &'static str,
        #[source]
        source: TransportError,
    },
}

/// Underlying failure of a compositor IPC exchange.
#[derive(thiserror::Error, Debug)]
pub enum TransportError {
    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[cfg(feature = "portal")]
    #[error(transparent)]
    Portal(#[from] crate::portal::PortalFailure),

    #[cfg(feature = "sway")]
    #[error(transparent)]
    Sway(#[from] swayipc_async::Error),

    #[cfg(feature = "wayland")]
    #[error(transparent)]
    Wayland(#[from] crate::wayland::WaylandFailure),

    #[cfg(feature = "x11")]
    #[error(transparent)]
    X11(#[from] crate::x11::X11Failure),
}

impl WmError {
    pub(crate) fn ipc(op: &'static str, source: impl Into<TransportError>) -> Self {
        Self::Ipc {
            op,
            source: source.into(),
        }
    }
}

pub type WmResult<T> = Result<T, WmError>;
