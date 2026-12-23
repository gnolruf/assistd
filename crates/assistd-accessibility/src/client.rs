//! The client: a connection to the accessibility bus kept by a supervisor
//! that reconnects with backoff, and the calls made over it.

use std::sync::Arc;

use assistd_utils::backoff::backoff_delay;
use futures_util::future::join_all;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use zbus::Connection;
use zbus::connection::Builder;
use zbus::fdo::DBusProxy;
use zbus::proxy::Defaults;

use crate::CALL_TIMEOUT;
use crate::error::{AccessibilityError, AccessibilityResult, Failure};
use crate::node::{
    ACTION, COMPONENT, EDITABLE_TEXT, Node, NodeRef, TEXT, offers, read_live_interfaces, read_node,
};
use crate::proxies::{
    AccessibleProxy, ActionProxy, BusProxy, ComponentProxy, EditableTextProxy, StatusProxy,
    TextProxy,
};
use crate::walk::{Tree, WalkLimits, walk};

const REGISTRY: &str = "org.a11y.atspi.Registry";
const ROOT_PATH: &str = "/org/a11y/atspi/accessible/root";

/// The supervisor task of a client [`start`] made.
#[derive(Debug)]
pub struct AccessibilityHandle {
    supervisor_task: JoinHandle<()>,
}

impl AccessibilityHandle {
    /// Awaits the supervisor task. Flip the shutdown watch first or this
    /// blocks for as long as the bus stays up.
    pub async fn shutdown(self) {
        let _ = self.supervisor_task.await;
    }
}

/// An app on the accessibility bus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct App {
    /// The root of its tree, whose children are its windows.
    pub root: NodeRef,
    /// The name the app gave itself; empty when it did not answer.
    pub name: String,
    /// The process that holds the app's bus connection.
    pub pid: u32,
}

/// The text of a node, read up to a limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeText {
    pub text: String,
    /// How many characters the node holds, which `text` may fall short of.
    pub characters: usize,
}

/// The session bus, which says where the accessibility bus is and whether
/// accessibility is on, and the accessibility bus itself.
#[derive(Debug, Clone)]
struct Link {
    session: Connection,
    accessibility: Connection,
}

impl Link {
    async fn closed(&self) {
        tokio::select! {
            () = self.session.closed() => {}
            () = self.accessibility.closed() => {}
        }
    }
}

/// The calls on the accessibility bus. Each fails with
/// [`AccessibilityError::NotConnected`] while the bus cannot be reached.
#[derive(Debug)]
pub struct AccessibilityClient {
    link: parking_lot::RwLock<Option<Link>>,
}

impl AccessibilityClient {
    pub fn is_connected(&self) -> bool {
        self.link.read().is_some()
    }

    /// Whether the session tells apps to publish their trees
    /// (`org.a11y.Status IsEnabled`). Most apps read it once, as they start.
    pub async fn session_enabled(&self) -> AccessibilityResult<bool> {
        const OP: &str = "reading IsEnabled";
        let session = self.link()?.session;
        let status = StatusProxy::new(&session).await.map_err(bus_error(OP))?;
        status.is_enabled().await.map_err(bus_error(OP))
    }

    /// The apps registered on the bus. One that leaves while it is being
    /// read is left out.
    pub async fn apps(&self) -> AccessibilityResult<Vec<App>> {
        const OP: &str = "listing apps";
        let bus = self.bus()?;
        let registry = AccessibleProxy::builder(&bus)
            .destination(REGISTRY)
            .and_then(|builder| builder.path(ROOT_PATH))
            .map_err(bus_error(OP))?
            .build()
            .await
            .map_err(bus_error(OP))?;
        let roots = registry.get_children().await.map_err(bus_error(OP))?;
        let daemon = DBusProxy::new(&bus).await.map_err(bus_error(OP))?;
        let roots = roots.into_iter().filter_map(NodeRef::from_wire);
        let apps = join_all(roots.map(|root| read_app(&bus, &daemon, root))).await;
        Ok(apps.into_iter().flatten().collect())
    }

    /// The top-level windows of `app`, as its root lists them.
    pub async fn windows(&self, app: &App) -> AccessibilityResult<Vec<Node>> {
        let bus = self.bus()?;
        let root = read_node(&bus, &app.root).await?;
        let mut windows = Vec::with_capacity(root.children.len());
        for window in &root.children {
            match read_node(&bus, window).await {
                Ok(read) => windows.push(read.node),
                Err(AccessibilityError::NodeGone) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(windows)
    }

    /// Read `root`, an app's root or one of its windows, and everything
    /// below it within `limits`.
    pub async fn tree(&self, root: &NodeRef, limits: WalkLimits) -> AccessibilityResult<Tree> {
        walk(&self.bus()?, root, limits).await
    }

    /// Do the action at `index` of the node's [`Node::actions`].
    pub async fn do_action(&self, node: &NodeRef, index: usize) -> AccessibilityResult<()> {
        const OP: &str = "DoAction";
        let index = i32::try_from(index).map_err(|_| AccessibilityError::Refused { op: OP })?;
        let done = self
            .call(node, ACTION, OP, async |action: ActionProxy<'_>| {
                action.do_action(index).await
            })
            .await?;
        accepted(done, OP)
    }

    /// Move the keyboard focus of the node's window to the node. GTK 4
    /// refuses.
    pub async fn grab_focus(&self, node: &NodeRef) -> AccessibilityResult<()> {
        const OP: &str = "GrabFocus";
        let done = self
            .call(
                node,
                COMPONENT,
                OP,
                async |component: ComponentProxy<'_>| component.grab_focus().await,
            )
            .await?;
        accepted(done, OP)
    }

    /// Replace the node's text with `text`. Firefox accepts the call and
    /// changes nothing.
    pub async fn set_text(&self, node: &NodeRef, text: &str) -> AccessibilityResult<()> {
        const OP: &str = "SetTextContents";
        let done = self
            .call(
                node,
                EDITABLE_TEXT,
                OP,
                async |editable: EditableTextProxy<'_>| editable.set_text_contents(text).await,
            )
            .await?;
        accepted(done, OP)
    }

    /// The node's text, cut after `max_characters`.
    pub async fn text(
        &self,
        node: &NodeRef,
        max_characters: usize,
    ) -> AccessibilityResult<NodeText> {
        self.call(node, TEXT, "GetText", async |text: TextProxy<'_>| {
            let characters = usize::try_from(text.character_count().await?).unwrap_or(0);
            let end = i32::try_from(characters.min(max_characters)).unwrap_or(i32::MAX);
            let text = text.get_text(0, end).await?;
            Ok(NodeText { text, characters })
        })
        .await
    }

    fn link(&self) -> AccessibilityResult<Link> {
        self.link
            .read()
            .clone()
            .ok_or(AccessibilityError::NotConnected)
    }

    fn bus(&self) -> AccessibilityResult<Connection> {
        Ok(self.link()?.accessibility)
    }

    /// Make one exchange with `interface` of `node`, after asking the node
    /// whether it is still there and has the interface.
    async fn call<'a, P, T>(
        &self,
        node: &'a NodeRef,
        interface: &'static str,
        op: &'static str,
        exchange: impl AsyncFnOnce(P) -> zbus::Result<T>,
    ) -> AccessibilityResult<T>
    where
        P: From<zbus::Proxy<'a>> + Defaults,
    {
        let bus = self.bus()?;
        let interfaces = read_live_interfaces(&bus, node).await?;
        if !offers(&interfaces, interface) {
            return Err(AccessibilityError::NotOffered(interface));
        }
        let answer = match node.proxy(&bus).await {
            Ok(proxy) => exchange(proxy).await,
            Err(error) => Err(error),
        };
        answer.map_err(|error| Failure::of(op, error).on_offered(op))
    }
}

/// Connect to the accessibility bus and spawn the supervisor that
/// reconnects with backoff. When the bus cannot be reached the client
/// starts disconnected and the supervisor keeps trying.
pub async fn start(
    shutdown: watch::Receiver<bool>,
) -> (Arc<AccessibilityClient>, AccessibilityHandle) {
    let link = match connect().await {
        Ok(link) => {
            tracing::info!(target: "assistd::accessibility", "accessibility bus connected");
            Some(link)
        }
        Err(error) => {
            tracing::warn!(
                target: "assistd::accessibility",
                "accessibility bus unavailable ({error}); starting disconnected"
            );
            None
        }
    };
    let client = Arc::new(AccessibilityClient {
        link: parking_lot::RwLock::new(link),
    });
    let supervisor_task = tokio::spawn(supervise(client.clone(), shutdown));
    (client, AccessibilityHandle { supervisor_task })
}

async fn supervise(client: Arc<AccessibilityClient>, mut shutdown: watch::Receiver<bool>) {
    let mut attempt: u32 = 0;
    loop {
        let link = client.link.read().clone();
        let next = tokio::select! {
            _ = shutdown.wait_for(|stop| *stop) => return,
            next = next_link(link, attempt) => next,
        };
        attempt = match &next {
            Ok(Some(_)) => {
                tracing::info!(target: "assistd::accessibility", "accessibility bus connected");
                0
            }
            Ok(None) => {
                tracing::warn!(
                    target: "assistd::accessibility",
                    "accessibility bus disconnected; reconnecting"
                );
                0
            }
            Err(error) => {
                tracing::debug!(
                    target: "assistd::accessibility",
                    "accessibility bus reconnect failed: {error}; will retry after backoff"
                );
                attempt.saturating_add(1)
            }
        };
        *client.link.write() = next.ok().flatten();
    }
}

/// What replaces `link`: nothing once a live one closes, and the result of
/// a connect after the backoff for `attempt` when there is none.
async fn next_link(link: Option<Link>, attempt: u32) -> AccessibilityResult<Option<Link>> {
    match link {
        Some(link) => {
            link.closed().await;
            Ok(None)
        }
        None => {
            tokio::time::sleep(backoff_delay(attempt)).await;
            connect().await.map(Some)
        }
    }
}

/// Ask the session bus for the accessibility bus and connect to it, all
/// under one [`CALL_TIMEOUT`].
async fn connect() -> AccessibilityResult<Link> {
    const OP: &str = "connecting";
    let attempt = async {
        let session = Builder::session()?
            .method_timeout(CALL_TIMEOUT)
            .build()
            .await?;
        let address = BusProxy::new(&session).await?.get_address().await?;
        let accessibility = Builder::address(address.as_str())?
            .method_timeout(CALL_TIMEOUT)
            .build()
            .await?;
        Ok(Link {
            session,
            accessibility,
        })
    };
    match tokio::time::timeout(CALL_TIMEOUT, attempt).await {
        Ok(connected) => connected.map_err(bus_error(OP)),
        Err(_) => Err(AccessibilityError::Timeout {
            op: OP,
            after: CALL_TIMEOUT,
        }),
    }
}

/// `None` when the app left the bus before its process id could be read.
async fn read_app(bus: &Connection, daemon: &DBusProxy<'_>, root: NodeRef) -> Option<App> {
    let pid = daemon
        .get_connection_unix_process_id(root.bus_name())
        .await
        .ok()?;
    let name = match root.proxy::<AccessibleProxy<'_>>(bus).await {
        Ok(accessible) => accessible.name().await.unwrap_or_default(),
        Err(_) => String::new(),
    };
    Some(App { root, name, pid })
}

fn accepted(done: bool, op: &'static str) -> AccessibilityResult<()> {
    if done {
        Ok(())
    } else {
        Err(AccessibilityError::Refused { op })
    }
}

/// The error of a call that is not addressed to a node.
fn bus_error(op: &'static str) -> impl Fn(zbus::Error) -> AccessibilityError {
    move |error| match Failure::of(op, error) {
        Failure::Transport(error) => error,
        Failure::Gone(source) | Failure::Answered(source) => AccessibilityError::Bus { op, source },
    }
}
