//! The client: a connection to the accessibility bus kept by a supervisor
//! that reconnects with backoff, and the calls made over it.

use std::sync::Arc;

use assistd_utils::backoff::backoff_delay;
use futures_util::future::{join_all, try_join_all};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use zbus::Connection;
use zbus::connection::Builder;
use zbus::fdo::DBusProxy;
use zbus::proxy::Defaults;

use crate::CALL_TIMEOUT;
use crate::error::{AccessibilityError, AccessibilityResult, Failure};
use crate::node::{
    ACTION, COMPONENT, EDITABLE_TEXT, HYPERTEXT, Node, NodeRef, TEXT, offers, read_live_interfaces,
    read_live_states, read_node,
};
use crate::proxies::{
    AccessibleProxy, ActionProxy, BusProxy, ComponentProxy, EditableTextProxy, HyperlinkProxy,
    HypertextProxy, StatusProxy, TextProxy,
};
use crate::state::StateSet;
use crate::walk::{Tree, WalkLimits, walk};

const REGISTRY: &str = "org.a11y.atspi.Registry";
const ROOT_PATH: &str = "/org/a11y/atspi/accessible/root";

/// The character that stands in a node's text for each node embedded in it, as a
/// link is in a paragraph.
pub const EMBEDDED_PLACEHOLDER: char = '\u{FFFC}';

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

/// A node embedded in another's text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Embedded {
    pub node: NodeRef,
    /// Where among the text's characters its [`EMBEDDED_PLACEHOLDER`] is.
    pub at: usize,
}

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
            .path(ROOT_PATH)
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

    /// The node's states as they are now.
    pub async fn states(&self, node: &NodeRef) -> AccessibilityResult<StateSet> {
        read_live_states(&self.bus()?, node).await
    }

    /// Do the action at `index` of the node's [`Node::actions`].
    pub async fn do_action(&self, node: &NodeRef, index: usize) -> AccessibilityResult<()> {
        const OP: &str = "DoAction";
        let index = i32::try_from(index).map_err(|_| AccessibilityError::Refused { op: OP })?;
        let action: ActionProxy<'_> = self.offered(node, ACTION, OP).await?;
        let done = action.do_action(index).await.map_err(acting_failed(OP))?;
        accepted(done, OP)
    }

    /// Move the keyboard focus of the node's window to the node. GTK 4
    /// refuses.
    pub async fn grab_focus(&self, node: &NodeRef) -> AccessibilityResult<()> {
        const OP: &str = "GrabFocus";
        let component: ComponentProxy<'_> = self.offered(node, COMPONENT, OP).await?;
        let done = component.grab_focus().await.map_err(call_failed(OP))?;
        accepted(done, OP)
    }

    /// Replace the node's text with `text`. Firefox accepts the call and
    /// changes nothing.
    pub async fn set_text(&self, node: &NodeRef, text: &str) -> AccessibilityResult<()> {
        const OP: &str = "SetTextContents";
        let editable: EditableTextProxy<'_> = self.offered(node, EDITABLE_TEXT, OP).await?;
        let done = editable
            .set_text_contents(text)
            .await
            .map_err(acting_failed(OP))?;
        accepted(done, OP)
    }

    /// The node's text, cut after `max_characters`.
    pub async fn text(
        &self,
        node: &NodeRef,
        max_characters: usize,
    ) -> AccessibilityResult<NodeText> {
        const OP: &str = "GetText";
        let held: TextProxy<'_> = self.offered(node, TEXT, OP).await?;
        let count = held.character_count().await.map_err(call_failed(OP))?;
        let characters = usize::try_from(count).unwrap_or(0);
        let end = i32::try_from(characters.min(max_characters)).unwrap_or(i32::MAX);
        let text = held.get_text(0, end).await.map_err(call_failed(OP))?;
        Ok(NodeText { text, characters })
    }

    /// The first `max` of the nodes embedded in the node's text, in the order of
    /// their placeholders, as the node's `Hypertext` interface names them.
    pub async fn embedded(&self, node: &NodeRef, max: usize) -> AccessibilityResult<Vec<Embedded>> {
        const OP: &str = "GetLink";
        let hypertext: HypertextProxy<'_> = self.offered(node, HYPERTEXT, OP).await?;
        let bus = self.bus()?;
        let count = hypertext.link_count().await.map_err(call_failed(OP))?;
        let wanted = count.clamp(0, i32::try_from(max).unwrap_or(i32::MAX));
        let links = try_join_all((0..wanted).map(|index| hypertext.get_link(index)))
            .await
            .map_err(call_failed(OP))?;
        let links: Vec<NodeRef> = links.into_iter().filter_map(NodeRef::from_wire).collect();
        let embedded = try_join_all(links.iter().map(|link| read_embedded(&bus, link))).await?;
        Ok(embedded.into_iter().flatten().collect())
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

    /// A proxy for `interface` of `node`, once the node is known to be
    /// alive and to offer it.
    async fn offered<'a, P>(
        &self,
        node: &'a NodeRef,
        interface: &'static str,
        op: &'static str,
    ) -> AccessibilityResult<P>
    where
        P: From<zbus::Proxy<'a>> + Defaults,
    {
        let bus = self.bus()?;
        let interfaces = read_live_interfaces(&bus, node).await?;
        if !offers(&interfaces, interface) {
            return Err(AccessibilityError::NotOffered(interface));
        }
        node.proxy(&bus).await.map_err(call_failed(op))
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

async fn connect() -> AccessibilityResult<Link> {
    const OP: &str = "connecting";
    let attempt = async {
        let session = Builder::session()
            .method_timeout(CALL_TIMEOUT)
            .build()
            .await?;
        let address = BusProxy::new(&session).await?.get_address().await?;
        let accessibility = Builder::address(address.as_str())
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

/// The node `link` stands for and where its placeholder is; `None` when the app
/// names no node or no place for it.
async fn read_embedded(bus: &Connection, link: &NodeRef) -> AccessibilityResult<Option<Embedded>> {
    const OP: &str = "GetObject";
    let hyperlink: HyperlinkProxy<'_> = link.proxy(bus).await.map_err(call_failed(OP))?;
    let (node, at) = tokio::try_join!(hyperlink.get_object(0), hyperlink.start_index())
        .map_err(call_failed(OP))?;
    let embedded = NodeRef::from_wire(node)
        .zip(usize::try_from(at).ok())
        .map(|(node, at)| Embedded { node, at });
    Ok(embedded)
}

fn accepted(done: bool, op: &'static str) -> AccessibilityResult<()> {
    if done {
        Ok(())
    } else {
        Err(AccessibilityError::Refused { op })
    }
}

/// The error of a call on an interface its node offers.
fn call_failed(op: &'static str) -> impl Fn(zbus::Error) -> AccessibilityError {
    move |error| Failure::of(op, error).on_offered(op)
}

fn acting_failed(op: &'static str) -> impl Fn(zbus::Error) -> AccessibilityError {
    move |error| Failure::of(op, error).on_acting(op)
}

/// The error of a call that is not addressed to a node.
fn bus_error(op: &'static str) -> impl Fn(zbus::Error) -> AccessibilityError {
    move |error| match Failure::of(op, error) {
        Failure::Transport(error) => error,
        Failure::Gone(source) | Failure::Answered(source) => AccessibilityError::Bus { op, source },
    }
}
