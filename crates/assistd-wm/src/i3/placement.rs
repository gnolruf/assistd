//! Where a window is on i3: its rectangle from i3's tree, and whether it shows whole
//! from the X server, since the tree lists no menu or notification and gives the tab
//! behind another the rectangle of the one in front.

use std::sync::Arc;

use async_trait::async_trait;
use tokio_i3ipc::reply::Node;

use super::I3Ipc;
use crate::ipc_backend::{IpcBackend, IpcProtocol};
use crate::x11::{self, Shown};
use crate::{Placement, PlacementError, Rect, WindowId, WindowPlacement};

#[derive(Debug)]
pub(super) struct I3Placement {
    backend: Arc<IpcBackend<I3Ipc>>,
}

impl I3Placement {
    pub(super) fn new(backend: Arc<IpcBackend<I3Ipc>>) -> Self {
        Self { backend }
    }
}

#[async_trait]
impl WindowPlacement for I3Placement {
    async fn placement(&self, window: WindowId) -> Result<Placement, PlacementError> {
        let tree = self
            .backend
            .with_conn(I3Ipc::OPS.get_tree, async |conn| conn.get_tree().await)
            .await?;
        let mut clients = Vec::new();
        collect_clients(&tree, &mut clients);
        let listed = |x_window: u32| {
            let holds = clients.iter().find(|(held, _)| *held == x_window);
            holds.and_then(|(_, node)| I3Ipc::identity(node).id)
        };
        let (x_window, node) = clients
            .iter()
            .find(|(_, node)| I3Ipc::identity(node).id == Some(window))
            .ok_or(PlacementError::NoWindow)?;
        let content = I3Ipc::rect(node)
            .filter(|content| content.width > 0 && content.height > 0)
            .ok_or(PlacementError::Hidden)?;
        let layout = I3Ipc::rect(&tree).ok_or(PlacementError::NoWindow)?;
        let x_windows = clients.iter().map(|(x_window, _)| *x_window).collect();
        match x11::shown(*x_window, content, x_windows).await? {
            Shown::Unmapped => Err(PlacementError::Hidden),
            Shown::Under(over) => Err(over
                .and_then(listed)
                .map_or(PlacementError::CoveredByUnlisted, PlacementError::Covered)),
            Shown::Whole if !holds(layout, content) => Err(PlacementError::OffScreen),
            Shown::Whole => Ok(Placement { content, layout }),
        }
    }
}

/// Each container below `node` that holds a window, after the id the X server knows
/// the window by.
fn collect_clients<'a>(node: &'a Node, clients: &mut Vec<(u32, &'a Node)>) {
    if let Some(x_window) = node.window.and_then(|window| u32::try_from(window).ok()) {
        clients.push((x_window, node));
    }
    for child in I3Ipc::children(node) {
        collect_clients(child, clients);
    }
}

/// Whether every pixel of `inner` is one of `outer`.
fn holds(outer: Rect, inner: Rect) -> bool {
    let end = |from: i32, length: u32| i64::from(from) + i64::from(length);
    outer.x <= inner.x
        && outer.y <= inner.y
        && end(inner.x, inner.width) <= end(outer.x, outer.width)
        && end(inner.y, inner.height) <= end(outer.y, outer.height)
}
