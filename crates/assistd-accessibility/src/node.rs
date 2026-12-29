//! A node of an app's accessibility tree: its address on the bus and what
//! one read of it returns.

use std::collections::HashMap;

use futures_util::future::try_join_all;
use zbus::names::{BusName, OwnedUniqueName};
use zbus::proxy::{Builder, CacheProperties, Defaults};
use zbus::{Connection, OwnedObjectPath};

use crate::error::{AccessibilityError, AccessibilityResult, Failure};
use crate::proxies::{AccessibleProxy, ActionProxy};
use crate::role::Role;
use crate::state::{State, StateSet};

pub(crate) const ACTION: &str = "Action";
pub(crate) const COMPONENT: &str = "Component";
pub(crate) const EDITABLE_TEXT: &str = "EditableText";
pub(crate) const HYPERTEXT: &str = "Hypertext";
pub(crate) const TEXT: &str = "Text";
const VALUE: &str = "Value";

const INTERFACE_PREFIX: &str = "org.a11y.atspi.";

const MAX_ACTIONS: i32 = 32;

/// The class of the field that takes the keys of xterm.js, the terminal of web pages and
/// Electron apps.
const WEB_TERMINAL_CLASS: &str = "xterm-helper-textarea";

/// The address of a node: its app's connection and its object path there.
/// It names the node only while the app keeps it; a call on one that has
/// gone fails with [`AccessibilityError::NodeGone`](crate::AccessibilityError::NodeGone).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NodeRef {
    bus_name: OwnedUniqueName,
    path: OwnedObjectPath,
}

impl NodeRef {
    /// `None` for AT-SPI's null reference, whose bus name is empty.
    pub(crate) fn from_wire((bus_name, path): (String, OwnedObjectPath)) -> Option<Self> {
        let bus_name = OwnedUniqueName::try_from(bus_name).ok()?;
        Some(Self { bus_name, path })
    }

    pub(crate) fn bus_name(&self) -> BusName<'_> {
        BusName::Unique(self.bus_name.as_ref())
    }

    /// A proxy for one interface of this node. Building it sends nothing.
    pub(crate) async fn proxy<'a, P>(&'a self, bus: &Connection) -> zbus::Result<P>
    where
        P: From<zbus::Proxy<'a>> + Defaults,
    {
        Builder::new(bus)
            .destination(self.bus_name())
            .path(&self.path)
            .cache_properties(CacheProperties::No)
            .build()
            .await
    }
}

/// Which of the content interfaces a node implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Offers {
    pub text: bool,
    pub editable_text: bool,
    pub value: bool,
}

/// What a node said about itself when it was read. `name` is text the app
/// chose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    pub reference: NodeRef,
    /// The role its app gives it, or [`Role::Terminal`] for the input of a terminal that a
    /// web page draws.
    pub role: Role,
    pub name: String,
    pub states: StateSet,
    /// The names of its actions; an action is done by its index here.
    pub actions: Vec<String>,
    pub offers: Offers,
}

pub(crate) struct NodeRead {
    pub node: Node,
    pub children: Vec<NodeRef>,
}

/// Read `reference` with its calls sent together, so the wait is one round
/// trip, with one more for a text field and two for a node with actions.
pub(crate) async fn read_node(
    bus: &Connection,
    reference: &NodeRef,
) -> AccessibilityResult<NodeRead> {
    let accessible: AccessibleProxy<'_> = reference.proxy(bus).await.map_err(read_failed)?;
    let (role, name, states, interfaces, children) = tokio::try_join!(
        accessible.get_role(),
        accessible.name(),
        accessible.get_state(),
        accessible.get_interfaces(),
        accessible.get_children(),
    )
    .map_err(read_failed)?;
    let states = live(StateSet::from_wire(&states))?;
    let actions = if offers(&interfaces, ACTION) {
        read_action_names(bus, reference).await?
    } else {
        Vec::new()
    };
    let role = match Role::from_wire(role).unwrap_or(Role::Unknown) {
        role if is_text_field(role, states) && is_web_terminal(&accessible).await? => {
            Role::Terminal
        }
        role => role,
    };
    let node = Node {
        reference: reference.clone(),
        role,
        name,
        states,
        actions,
        offers: Offers {
            text: offers(&interfaces, TEXT),
            editable_text: offers(&interfaces, EDITABLE_TEXT),
            value: offers(&interfaces, VALUE),
        },
    };
    let children = children
        .into_iter()
        .filter_map(NodeRef::from_wire)
        .collect();
    Ok(NodeRead { node, children })
}

/// Whether a node can take the focus as a field of text does, read-only ones included.
fn is_text_field(role: Role, states: StateSet) -> bool {
    states.contains(State::Editable)
        || (states.contains(State::Focusable) && matches!(role, Role::Entry | Role::Text))
}

/// Whether the node is the input of an xterm.js terminal.
async fn is_web_terminal(accessible: &AccessibleProxy<'_>) -> AccessibilityResult<bool> {
    let attributes = read_attributes(accessible).await?;
    Ok(attributes.get("class").is_some_and(|classes| {
        classes
            .split_whitespace()
            .any(|class| class == WEB_TERMINAL_CLASS)
    }))
}

/// The node's attributes; none when its app does not implement the call.
async fn read_attributes(
    accessible: &AccessibleProxy<'_>,
) -> AccessibilityResult<HashMap<String, String>> {
    const OP: &str = "reading an element's attributes";
    match accessible.get_attributes().await {
        Ok(attributes) => Ok(attributes),
        Err(error) => match Failure::of(OP, error) {
            failure if failure.is_unknown_call() => Ok(HashMap::new()),
            failure => Err(failure.on_offered(OP)),
        },
    }
}

/// The names of the node's first [`MAX_ACTIONS`] actions, asked for one by
/// one: Firefox answers `GetActions`, the call for all of them, with
/// placeholders.
async fn read_action_names(
    bus: &Connection,
    reference: &NodeRef,
) -> AccessibilityResult<Vec<String>> {
    let action: ActionProxy<'_> = reference.proxy(bus).await.map_err(read_failed)?;
    let count = action.n_actions().await.map_err(read_failed)?;
    let names = (0..count.clamp(0, MAX_ACTIONS)).map(|index| action.get_name(index));
    try_join_all(names).await.map_err(read_failed)
}

pub(crate) async fn read_live_interfaces(
    bus: &Connection,
    reference: &NodeRef,
) -> AccessibilityResult<Vec<String>> {
    let accessible: AccessibleProxy<'_> = reference.proxy(bus).await.map_err(read_failed)?;
    let (states, interfaces) =
        tokio::try_join!(accessible.get_state(), accessible.get_interfaces())
            .map_err(read_failed)?;
    live(StateSet::from_wire(&states))?;
    Ok(interfaces)
}

pub(crate) async fn read_live_states(
    bus: &Connection,
    reference: &NodeRef,
) -> AccessibilityResult<StateSet> {
    let accessible: AccessibleProxy<'_> = reference.proxy(bus).await.map_err(read_failed)?;
    let states = accessible.get_state().await.map_err(read_failed)?;
    live(StateSet::from_wire(&states))
}

/// Firefox keeps answering for an element its page has removed, and
/// accepts actions on it; only the `defunct` state says it is gone.
fn live(states: StateSet) -> AccessibilityResult<StateSet> {
    if states.contains(State::Defunct) {
        Err(AccessibilityError::NodeGone)
    } else {
        Ok(states)
    }
}

fn read_failed(error: zbus::Error) -> AccessibilityError {
    const OP: &str = "reading an element";
    Failure::of(OP, error).on_offered(OP)
}

pub(crate) fn offers(interfaces: &[String], interface: &str) -> bool {
    interfaces
        .iter()
        .any(|offered| offered.strip_prefix(INTERFACE_PREFIX) == Some(interface))
}
