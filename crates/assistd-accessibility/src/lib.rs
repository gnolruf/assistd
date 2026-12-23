//! A client of the AT-SPI accessibility bus: the apps on it, a bounded read
//! of a window's tree, and the calls that act on a node.

use std::time::Duration;

mod client;
mod error;
mod named;
mod node;
mod proxies;
mod role;
mod state;
#[cfg(feature = "test-support")]
pub mod test_support;
mod walk;

pub use client::{
    AccessibilityClient, AccessibilityHandle, App, EMBEDDED_PLACEHOLDER, Embedded, NodeText, start,
};
pub use error::{AccessibilityError, AccessibilityResult};
pub use node::{Node, NodeRef, Offers};
pub use role::Role;
pub use state::{State, StateSet};
pub use walk::{Tree, TreeNode, WalkLimits, WalkStop};

pub(crate) const CALL_TIMEOUT: Duration = Duration::from_secs(5);
