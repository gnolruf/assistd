//! A `RemoteDesktop` session on the desktop portal: the calls that open one for a keyboard,
//! the user's answer in the desktop's own dialog, and the socket the session's keys go over.

use std::collections::HashMap;
use std::future::Future;
use std::os::fd::OwnedFd;
use std::time::Duration;

use futures_util::StreamExt;
use tokio::time::timeout;
use zbus::{Connection, ObjectPath, OwnedObjectPath, OwnedVariant, Variant};

use super::PortalFailure;
use crate::{TransportError, WM_IPC_TIMEOUT, WmError, WmResult};

const REQUESTS: &str = "/org/freedesktop/portal/desktop/request";

/// The first version of the interface that hands out an input socket.
const WITH_INPUT_SOCKET: u32 = 2;

/// The bit for a keyboard in the portal's sets of device types.
const KEYBOARD: u32 = 1;

/// The grant lasts until the user takes it back.
const PERSIST_UNTIL_REVOKED: u32 = 2;

/// How long the user has to answer the desktop's dialog.
const CONSENT_WAIT: Duration = Duration::from_secs(120);

/// No window of this process is the dialog's parent.
const NO_PARENT: &str = "";

/// The error the portal answers a restore token with that it cannot read as one.
const INVALID_ARGUMENT: &str = "org.freedesktop.portal.Error.InvalidArgument";

const PROBE: &str = "ask the desktop portal what it offers";
const OPEN: &str = "open a session on the desktop portal";
const START: &str = "start the session on the desktop portal";
const SOCKET: &str = "take the session's input socket";

type Options<'a> = HashMap<&'static str, Variant<'a>>;

type Results = HashMap<String, OwnedVariant>;

#[zbus::proxy(
    interface = "org.freedesktop.portal.RemoteDesktop",
    default_service = "org.freedesktop.portal.Desktop",
    default_path = "/org/freedesktop/portal/desktop"
)]
trait RemoteDesktop {
    fn create_session(&self, options: Options<'_>) -> zbus::Result<OwnedObjectPath>;

    fn select_devices(
        &self,
        session: &ObjectPath<'_>,
        options: Options<'_>,
    ) -> zbus::Result<OwnedObjectPath>;

    fn start(
        &self,
        session: &ObjectPath<'_>,
        parent_window: &str,
        options: Options<'_>,
    ) -> zbus::Result<OwnedObjectPath>;

    #[zbus(name = "ConnectToEIS")]
    fn connect_to_eis(
        &self,
        session: &ObjectPath<'_>,
        options: Options<'_>,
    ) -> zbus::Result<zbus::OwnedFd>;

    #[zbus(property)]
    fn available_device_types(&self) -> zbus::Result<u32>;

    #[zbus(property, name = "version")]
    fn version(&self) -> zbus::Result<u32>;
}

#[zbus::proxy(
    interface = "org.freedesktop.portal.Request",
    default_service = "org.freedesktop.portal.Desktop"
)]
trait Request {
    #[zbus(signal)]
    fn response(&self, response: u32, results: Results) -> zbus::Result<()>;
}

/// A session the user allowed a keyboard.
pub(super) struct Session {
    /// The connection the session was opened on. The portal ends the session when it closes.
    pub(super) bus: Connection,
    /// The libei socket the session's keys are sent over.
    pub(super) socket: OwnedFd,
    /// What opens the next session without the dialog; `None` when the user allowed this
    /// one alone.
    pub(super) restore_token: Option<String>,
}

/// Whether the session bus has a portal that hands out a keyboard over an input socket.
pub(super) async fn offers_keyboard() -> WmResult<bool> {
    let probed = async {
        let bus = Connection::session().await?;
        let portal = RemoteDesktopProxy::new(&bus).await?;
        let version = portal.version().await?;
        let devices = portal.available_device_types().await?;
        Ok::<_, zbus::Error>(version >= WITH_INPUT_SOCKET && devices & KEYBOARD != 0)
    };
    match timeout(WM_IPC_TIMEOUT, probed).await {
        Ok(offered) => offered.map_err(|error| WmError::ipc(PROBE, PortalFailure::Bus(error))),
        Err(_) => Err(WmError::Timeout(WM_IPC_TIMEOUT)),
    }
}

/// Open a session with a keyboard on a connection of its own. The desktop asks the user
/// in its dialog unless `restore_token` is one it still honours; their no, or no answer
/// in two minutes, is [`WmError::Declined`].
pub(super) async fn open(restore_token: Option<&str>) -> WmResult<Session> {
    let bus = Connection::session().await.map_err(failed(OPEN))?;
    let portal = RemoteDesktopProxy::new(&bus).await.map_err(failed(OPEN))?;
    let creation = Options::from([
        ("handle_token", "create".into()),
        ("session_handle_token", "keyboard".into()),
    ]);
    let created = answered(&bus, "create", OPEN, WM_IPC_TIMEOUT, || {
        portal.create_session(creation)
    })
    .await?;
    let session = session_path(&created).map_err(|failure| WmError::ipc(OPEN, failure))?;
    answered(&bus, "select", OPEN, WM_IPC_TIMEOUT, || {
        portal.select_devices(&session, selection(restore_token))
    })
    .await?;
    let started = answered(&bus, "start", START, CONSENT_WAIT, || {
        let options = Options::from([("handle_token", "start".into())]);
        portal.start(&session, NO_PARENT, options)
    })
    .await
    .map_err(unanswered_is_declined)?;
    if unsigned(&started, "devices").unwrap_or(0) & KEYBOARD == 0 {
        return Err(WmError::Declined);
    }
    let socket = timeout(
        WM_IPC_TIMEOUT,
        portal.connect_to_eis(&session, Options::new()),
    )
    .await
    .map_err(|_| WmError::Timeout(WM_IPC_TIMEOUT))?
    .map_err(failed(SOCKET))?;
    Ok(Session {
        bus,
        socket: socket.into(),
        restore_token: text(&started, "restore_token").map(str::to_owned),
    })
}

/// Whether `error` is the portal refusing an argument outright, as it does a restore
/// token of a form it does not know.
pub(super) fn is_invalid_argument(error: &WmError) -> bool {
    let WmError::Ipc { source, .. } = error else {
        return false;
    };
    matches!(
        source,
        TransportError::Portal(PortalFailure::Bus(zbus::Error::MethodError(name, ..)))
            if name.as_str() == INVALID_ARGUMENT
    )
}

fn unanswered_is_declined(error: WmError) -> WmError {
    match error {
        WmError::Timeout(_) => WmError::Declined,
        answered => answered,
    }
}

fn selection(restore_token: Option<&str>) -> Options<'_> {
    let mut options = Options::from([
        ("handle_token", "select".into()),
        ("types", KEYBOARD.into()),
        ("persist_mode", PERSIST_UNTIL_REVOKED.into()),
    ]);
    if let Some(token) = restore_token {
        options.insert("restore_token", token.into());
    }
    options
}

/// The results of the request `call` makes, which names itself with `token`. The answer is
/// listened for before the call is made, so one that comes at once is not missed.
async fn answered<Call>(
    bus: &Connection,
    token: &str,
    op: &'static str,
    wait: Duration,
    call: impl FnOnce() -> Call,
) -> WmResult<Results>
where
    Call: Future<Output = zbus::Result<OwnedObjectPath>>,
{
    let exchange = async {
        let request = RequestProxy::builder(bus)
            .path(request_path(bus, token))
            .build()
            .await?;
        let mut answers = request.receive_response().await?;
        call().await?;
        let answer = answers.next().await.ok_or(zbus::Error::InputOutput(
            std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into(),
        ))?;
        let answer = answer.args()?;
        Ok::<_, zbus::Error>((answer.response, answer.results))
    };
    match timeout(wait, exchange).await {
        Err(_) => Err(WmError::Timeout(wait)),
        Ok(Err(error)) => Err(WmError::ipc(op, PortalFailure::Bus(error))),
        Ok(Ok((0, results))) => Ok(results),
        Ok(Ok((1, _))) => Err(WmError::Declined),
        Ok(Ok(_)) => Err(WmError::ipc(op, PortalFailure::Failed)),
    }
}

/// Where the portal puts the request this connection names `token`.
fn request_path(bus: &Connection, token: &str) -> String {
    let sender = bus
        .unique_name()
        .map_or_default(|name| name.trim_start_matches(':').replace('.', "_"));
    format!("{REQUESTS}/{sender}/{token}")
}

fn session_path(created: &Results) -> Result<OwnedObjectPath, PortalFailure> {
    const FIELD: &str = "session_handle";
    let handle = text(created, FIELD).ok_or(PortalFailure::Answer(FIELD))?;
    let path = ObjectPath::try_from(handle).map_err(|_| PortalFailure::Answer(FIELD))?;
    Ok(path.into())
}

fn text<'a>(results: &'a Results, field: &str) -> Option<&'a str> {
    results.get(field)?.downcast_ref::<&str>().ok()
}

fn unsigned(results: &Results, field: &str) -> Option<u32> {
    results.get(field)?.downcast_ref::<u32>().ok()
}

fn failed(op: &'static str) -> impl FnOnce(zbus::Error) -> WmError {
    move |error| WmError::ipc(op, PortalFailure::Bus(error))
}
