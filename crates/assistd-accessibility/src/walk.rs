//! The bounded walk that reads a tree.

use std::time::Duration;

use tokio::time::{Instant, timeout_at};
use zbus::Connection;

use crate::error::{AccessibilityError, AccessibilityResult};
use crate::node::{Node, NodeRef, read_node};

/// The bounds of one walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkLimits {
    /// The most nodes a tree holds.
    pub max_nodes: usize,
    /// The longest a walk reads for.
    pub deadline: Duration,
}

/// The bound that ended a walk before it had read every node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkStop {
    NodeCap,
    Deadline,
}

/// A node of a [`Tree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeNode {
    pub node: Node,
    /// Index of its parent in [`Tree::nodes`]; `None` for the root.
    pub parent: Option<usize>,
}

/// What a walk read, in document order: every node comes after its parent
/// and before its parent's next sibling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tree {
    pub nodes: Vec<TreeNode>,
    /// `None` when the walk read every node it found.
    pub stopped: Option<WalkStop>,
    /// Nodes left out, with all below them, because reading them failed.
    pub unreadable: usize,
}

/// Read `root` and everything below it, depth first, within `limits`.
///
/// # Errors
/// Any failure to read `root` itself, and a lost connection.
pub(crate) async fn walk(
    bus: &Connection,
    root: &NodeRef,
    limits: WalkLimits,
) -> AccessibilityResult<Tree> {
    let deadline = Instant::now() + limits.deadline;
    let mut tree = Tree {
        nodes: Vec::new(),
        stopped: None,
        unreadable: 0,
    };
    let mut unread = vec![(root.clone(), None)];
    while let Some((reference, parent)) = unread.pop() {
        if tree.nodes.len() >= limits.max_nodes {
            tree.stopped = Some(WalkStop::NodeCap);
            break;
        }
        let read = match timeout_at(deadline, read_node(bus, &reference)).await {
            Ok(Ok(read)) => read,
            Ok(Err(error)) if is_skippable(&error, parent) => {
                tracing::debug!(target: "assistd::accessibility", "leaving out a node: {error}");
                tree.unreadable += 1;
                continue;
            }
            Ok(Err(error)) => return Err(error),
            Err(_) => {
                tree.stopped = Some(WalkStop::Deadline);
                break;
            }
        };
        let index = tree.nodes.len();
        let room = limits.max_nodes - index;
        let children = read.children.into_iter().take(room).rev();
        unread.extend(children.map(|child| (child, Some(index))));
        tree.nodes.push(TreeNode {
            node: read.node,
            parent,
        });
    }
    Ok(tree)
}

/// Whether a failed read costs the walk one node rather than the whole
/// tree: any failure below the root that leaves the connection up.
fn is_skippable(error: &AccessibilityError, parent: Option<usize>) -> bool {
    parent.is_some() && !matches!(error, AccessibilityError::NotConnected)
}
