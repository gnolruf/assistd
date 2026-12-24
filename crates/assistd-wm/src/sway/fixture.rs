//! Nodes of a Sway tree as its IPC sends them, for tests.

use serde_json::{Value, json};

/// A node of `node_type` with the fields every node has, holding `nodes`.
pub(super) fn node(id: i64, node_type: &str, name: &str, nodes: &[Value]) -> Value {
    let rect = json!({ "x": 0, "y": 0, "width": 0, "height": 0 });
    json!({
        "id": id,
        "name": name,
        "type": node_type,
        "border": "none",
        "current_border_width": 0,
        "layout": "splith",
        "orientation": "horizontal",
        "rect": rect,
        "window_rect": rect,
        "deco_rect": rect,
        "geometry": rect,
        "urgent": false,
        "focused": false,
        "focus": [],
        "nodes": nodes,
        "floating_nodes": [],
        "sticky": false,
    })
}

/// A window of the app `app_id`, owned by the process numbered as the node.
pub(super) fn view(id: i64, app_id: &str, title: &str) -> Value {
    let mut view = node(id, "con", title, &[]);
    view["app_id"] = json!(app_id);
    view["pid"] = json!(id);
    view
}
