//! One connection to the X server the environment names, and the thread its round trips
//! run on.

use x11rb::connection::Connection;
use x11rb::errors::{ConnectError, ConnectionError, ReplyError};
use x11rb::protocol::xproto::Window;
use x11rb::rust_connection::RustConnection;

use crate::{WM_IPC_TIMEOUT, WmError, WmResult};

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
