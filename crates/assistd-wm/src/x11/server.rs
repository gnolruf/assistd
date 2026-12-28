//! One connection to the X server the environment names, and the thread its round trips
//! run on.

use std::time::Duration;

use x11rb::connection::{Connection, RequestConnection};
use x11rb::errors::{ConnectError, ConnectionError, ReplyError};
use x11rb::protocol::xkb::{self, ConnectionExt as _};
use x11rb::protocol::xproto::{ModMask, Window};
use x11rb::protocol::xtest;
use x11rb::rust_connection::RustConnection;

use crate::{WM_IPC_TIMEOUT, WmError, WmResult};

pub(super) const IN_USE_POLL: Duration = Duration::from_millis(20);

/// How long the user's keyboard or pointer may stay in use before a send gives up.
pub(super) const IN_USE_WAIT: Duration = Duration::from_secs(2);

/// Why an exchange with the X server failed.
#[derive(thiserror::Error, Debug)]
pub enum X11Failure {
    #[error(transparent)]
    Connect(#[from] ConnectError),
    #[error(transparent)]
    Connection(#[from] ConnectionError),
    #[error(transparent)]
    Reply(#[from] ReplyError),
    #[error("the server's keymap does not compile")]
    NoKeymap,
    #[error("the X11 thread stopped")]
    ThreadStopped,
}

#[derive(Debug)]
pub(super) struct Server {
    pub(super) connection: RustConnection,
    pub(super) root: Window,
}

impl Server {
    pub(super) fn connect() -> Result<Self, X11Failure> {
        let (connection, screen) = x11rb::connect(None)?;
        let root = connection.setup().roots[screen].root;
        Ok(Self { connection, root })
    }

    /// A connection that may ask for the state of the keyboard and of the pointer's
    /// buttons.
    pub(super) fn with_keyboard_state() -> Result<Self, X11Failure> {
        let server = Self::connect()?;
        server.connection.xkb_use_extension(1, 0)?.reply()?;
        Ok(server)
    }

    /// Whether the server takes keys and clicks over XTEST and answers for the state
    /// they would be sent into.
    pub(super) fn takes_test_input(&self) -> Result<bool, X11Failure> {
        let has = |extension| self.connection.extension_information(extension);
        Ok(has(xtest::X11_EXTENSION_NAME)?.is_some() && has(xkb::X11_EXTENSION_NAME)?.is_some())
    }
}

/// Run `exchange`, which waits on the server's answers, off the async threads and for
/// no longer than a compositor call may take.
pub(super) async fn on_x_thread<T: Send + 'static>(
    op: &'static str,
    exchange: impl FnOnce() -> Result<T, X11Failure> + Send + 'static,
) -> WmResult<T> {
    let done = tokio::time::timeout(WM_IPC_TIMEOUT, tokio::task::spawn_blocking(exchange))
        .await
        .map_err(|_| WmError::Timeout(WM_IPC_TIMEOUT))?;
    done.unwrap_or(Err(X11Failure::ThreadStopped))
        .map_err(|failure| WmError::ipc(op, failure))
}

/// The core modifiers of `mask`, without the pointer buttons a state mask also holds.
pub(super) fn core_modifiers(mask: ModMask) -> u8 {
    u16::from(mask).to_le_bytes()[0]
}
