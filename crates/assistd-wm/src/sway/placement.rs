//! Where a window is on Sway: the windows of its tree, and the rectangle of one that
//! shows whole.

use std::sync::Arc;

use async_trait::async_trait;
use swayipc_async::Node;

use super::{SwayIpc, is_view, sway_id};
use crate::ipc_backend::{IpcBackend, IpcProtocol};
use crate::{Placement, PlacementError, Rect, WindowId, WindowPlacement};

/// A window of the tree.
#[derive(Debug, Clone, Copy)]
pub(super) struct View<'a> {
    pub(super) node: &'a Node,
    /// Whether it floats, and so lies over the tiled windows of its workspace.
    floats: bool,
}

impl View<'_> {
    pub(super) fn is_shown(&self) -> bool {
        self.node.visible == Some(true)
    }

    /// Whether its frame, borders and all, holds `point`.
    #[cfg(feature = "wayland")]
    pub(super) fn holds(&self, (x, y): (i32, i32)) -> bool {
        let frame = &self.node.rect;
        (frame.x..frame.x + frame.width).contains(&x)
            && (frame.y..frame.y + frame.height).contains(&y)
    }

    /// Whether its frame, borders and all, shares a pixel with `rect`.
    fn overlaps(&self, rect: Rect) -> bool {
        let frame = &self.node.rect;
        let (right, bottom) = far_corner(rect);
        frame.x < right
            && rect.x < frame.x + frame.width
            && frame.y < bottom
            && rect.y < frame.y + frame.height
    }

    /// What its app draws: the frame without the border and title bar. `None` for a
    /// window with no area.
    fn content(&self) -> Option<Rect> {
        let (frame, content) = (&self.node.rect, &self.node.window_rect);
        Some(Rect {
            x: frame.x + content.x,
            y: frame.y + content.y,
            width: u32::try_from(content.width)
                .ok()
                .filter(|width| *width > 0)?,
            height: u32::try_from(content.height)
                .ok()
                .filter(|height| *height > 0)?,
        })
    }
}

#[derive(Debug)]
pub(super) struct SwayPlacement {
    backend: Arc<IpcBackend<SwayIpc>>,
}

impl SwayPlacement {
    pub(super) fn new(backend: Arc<IpcBackend<SwayIpc>>) -> Self {
        Self { backend }
    }
}

#[async_trait]
impl WindowPlacement for SwayPlacement {
    async fn placement(&self, window: WindowId) -> Result<Placement, PlacementError> {
        let tree = self
            .backend
            .with_conn(SwayIpc::OPS.get_tree, async |conn| conn.get_tree().await)
            .await?;
        placement_in(&tree, window)
    }
}

/// Every window of `tree`, shown or not.
pub(super) fn views(tree: &Node) -> Vec<View<'_>> {
    let mut views = Vec::new();
    collect_views(tree, false, &mut views);
    views
}

fn collect_views<'a>(node: &'a Node, floats: bool, views: &mut Vec<View<'a>>) {
    if is_view(node) {
        views.push(View { node, floats });
    }
    for child in &node.nodes {
        collect_views(child, floats, views);
    }
    for child in &node.floating_nodes {
        collect_views(child, true, views);
    }
}

/// Where `window` is in `tree`. A window lies over another when both are shown, their
/// rectangles overlap, and it floats or neither does: which of two floating windows is
/// on top the tree does not say.
fn placement_in(tree: &Node, window: WindowId) -> Result<Placement, PlacementError> {
    let views = views(tree);
    let target = views
        .iter()
        .find(|view| sway_id(view.node.id) == Some(window))
        .ok_or(PlacementError::NoWindow)?;
    let content = target
        .content()
        .filter(|_| target.is_shown())
        .ok_or(PlacementError::Hidden)?;
    let layout = SwayIpc::rect(tree).ok_or(PlacementError::NoWindow)?;
    let over = views.iter().find(|other| {
        other.node.id != target.node.id
            && other.is_shown()
            && (other.floats || !target.floats)
            && other.overlaps(content)
    });
    match over.and_then(|other| sway_id(other.node.id)) {
        Some(other) => Err(PlacementError::Covered(other)),
        None => Ok(Placement { content, layout }),
    }
}

/// The corner of `rect` opposite its origin, one past its last pixel each way.
fn far_corner(rect: Rect) -> (i32, i32) {
    let reach = |from: i32, length: u32| from.saturating_add_unsigned(length);
    (reach(rect.x, rect.width), reach(rect.y, rect.height))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::sway::fixture::{node, view};

    const BORDER: i32 = 2;

    fn framed(id: i64, [x, y, width, height]: [i32; 4], is_shown: bool) -> Value {
        let mut framed = view(id, "app", "window");
        framed["rect"] = json!({ "x": x, "y": y, "width": width, "height": height });
        framed["window_rect"] = json!({
            "x": BORDER,
            "y": BORDER,
            "width": width - 2 * BORDER,
            "height": height - 2 * BORDER,
        });
        framed["visible"] = json!(is_shown);
        framed
    }

    fn tree(tiled: &[Value], floating: &[Value]) -> Node {
        let mut workspace = node(2, "workspace", "1", tiled);
        workspace["floating_nodes"] = json!(floating);
        let mut root = node(1, "root", "root", &[workspace]);
        root["rect"] = json!({ "x": 0, "y": 0, "width": 2560, "height": 800 });
        serde_json::from_value(root).expect("tree fixture deserializes")
    }

    fn id(raw: u64) -> WindowId {
        WindowId::new(raw).expect("test ids are non-zero")
    }

    #[test]
    fn a_window_has_a_rectangle_only_while_all_of_it_shows() {
        let left = [0, 0, 1280, 800];
        let right = [1280, 0, 1280, 800];
        let over_both = [1200, 300, 200, 200];
        let over_the_left = [100, 100, 200, 200];
        let placed = |tiled: &[Value], floating: &[Value], window| {
            placement_in(&tree(tiled, floating), id(window))
        };

        let beside_another = placed(&[framed(4, left, true), framed(5, right, true)], &[], 5);
        assert_eq!(
            beside_another.expect("tiled windows do not overlap"),
            Placement {
                content: Rect {
                    x: 1282,
                    y: 2,
                    width: 1276,
                    height: 796
                },
                layout: Rect {
                    x: 0,
                    y: 0,
                    width: 2560,
                    height: 800
                },
            }
        );

        let tiled = [framed(4, left, true), framed(5, right, true)];
        let under_a_floating_window = placed(&tiled, &[framed(6, over_both, true)], 5);
        assert!(
            matches!(under_a_floating_window, Err(PlacementError::Covered(over)) if over == id(6)),
            "{under_a_floating_window:?}"
        );
        assert!(
            placed(&tiled, &[framed(6, over_both, false)], 5).is_ok(),
            "a window no output shows covers nothing"
        );
        assert!(
            placed(&tiled, &[framed(6, over_the_left, true)], 5).is_ok(),
            "a floating window elsewhere covers nothing"
        );
        assert!(
            placed(&tiled, &[framed(6, over_both, true)], 6).is_ok(),
            "a floating window lies over the tiled ones"
        );
        let floating = [framed(6, over_both, true), framed(7, over_both, true)];
        assert!(
            matches!(
                placed(&tiled, &floating, 6),
                Err(PlacementError::Covered(_))
            ),
            "either of two floating windows may be on top"
        );
        assert!(matches!(
            placed(&[framed(4, left, false)], &[], 4),
            Err(PlacementError::Hidden)
        ));
        assert!(matches!(
            placed(&[framed(4, left, true)], &[], 9),
            Err(PlacementError::NoWindow)
        ));
    }
}
