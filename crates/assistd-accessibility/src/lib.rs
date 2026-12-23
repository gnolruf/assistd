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
mod walk;

pub use client::{AccessibilityClient, AccessibilityHandle, App, NodeText, start};
pub use error::{AccessibilityError, AccessibilityResult};
pub use node::{Node, NodeRef, Offers};
pub use role::Role;
pub use state::{State, StateSet};
pub use walk::{Tree, TreeNode, WalkLimits, WalkStop};

/// How long one call waits for its answer, so an app that has stopped
/// responding cannot hold a caller.
pub(crate) const CALL_TIMEOUT: Duration = Duration::from_secs(5);
