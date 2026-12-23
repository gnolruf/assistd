//! Fixtures for tests of what is built on this crate's types.

use zbus::zvariant::OwnedObjectPath;

use crate::node::NodeRef;

/// The address of a node at object path `path` of the app on connection
/// `bus_name`. Panics unless both are well formed.
pub fn node_ref(bus_name: &str, path: &str) -> NodeRef {
    let path = OwnedObjectPath::try_from(path).expect("a valid object path");
    NodeRef::from_wire((bus_name.to_owned(), path)).expect("a unique bus name")
}
