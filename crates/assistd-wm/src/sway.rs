//! Sway IPC protocol over `swayipc-async`. A
//! view's app is its `app_id`, or its XWayland `class` when it has none.

use std::borrow::Cow;
use std::sync::Arc;

use futures_util::StreamExt;
use swayipc_async::{
    Connection, Event, EventStream, EventType, Node, NodeType, WindowChange, WindowEvent,
    WorkspaceChange,
};
use tokio::sync::watch;

use crate::ipc_backend::{self, IpcBackend, IpcEvent, IpcProtocol, NodeIdentity, OpLabels};
use crate::snapshot::WindowChangeKind;
use crate::{
    Abilities, DisplayServer, OutputInfo, OwnSeat, Rect, TransportError, Window, WindowId, WmError,
    WmHandle, WmResult, WorkspaceInfo,
};

#[cfg(test)]
mod fixture;
mod output;
mod placement;
#[cfg(feature = "wayland")]
mod seat;

pub(crate) struct SwayIpc;

impl IpcProtocol for SwayIpc {
    type Cmd = Connection;
    type Events = EventStream;
    type Node = Node;

    const NAME: &'static str = "Sway";
    const DISPLAY: DisplayServer = DisplayServer::Wayland;
    const OPS: OpLabels = OpLabels {
        run_command: "sway RUN_COMMAND",
        get_tree: "sway GET_TREE",
        get_workspaces: "sway GET_WORKSPACES",
        get_outputs: "sway GET_OUTPUTS",
    };

    async fn connect(&self) -> WmResult<(Connection, EventStream)> {
        let cmd = Connection::new()
            .await
            .map_err(|e| WmError::ipc("connect to sway IPC (cmd socket)", e))?;
        let events_conn = Connection::new()
            .await
            .map_err(|e| WmError::ipc("connect to sway IPC (events socket)", e))?;
        let stream = events_conn
            .subscribe([EventType::Window, EventType::Workspace])
            .await
            .map_err(|e| WmError::ipc("subscribe to sway window+workspace events", e))?;
        Ok((cmd, stream))
    }

    async fn next_event(events: &mut EventStream) -> Option<Result<IpcEvent, TransportError>> {
        Some(events.next().await?.map(ipc_event).map_err(Into::into))
    }

    fn literal(action: &str) -> Cow<'_, str> {
        Cow::Owned(with_literal_dollars(action))
    }

    async fn run_command(
        cmd: &mut Connection,
        payload: &str,
    ) -> Result<Result<(), String>, TransportError> {
        let outcomes = cmd.run_command(payload).await?;
        Ok(outcomes
            .into_iter()
            .collect::<Result<(), _>>()
            .map_err(|rejected| rejected.to_string()))
    }

    async fn get_tree(cmd: &mut Connection) -> Result<Node, TransportError> {
        Ok(cmd.get_tree().await?)
    }

    async fn get_workspaces(cmd: &mut Connection) -> Result<Vec<WorkspaceInfo>, TransportError> {
        Ok(cmd
            .get_workspaces()
            .await?
            .into_iter()
            .map(|workspace| WorkspaceInfo {
                num: workspace.num,
                name: workspace.name,
                focused: workspace.focused,
                output: workspace.output,
            })
            .collect())
    }

    async fn get_outputs(cmd: &mut Connection) -> Result<Vec<OutputInfo>, TransportError> {
        Ok(cmd
            .get_outputs()
            .await?
            .into_iter()
            .map(|output| OutputInfo {
                name: output.name,
                active: output.active,
                primary: output.primary,
                current_mode: output.current_mode.map(|mode| {
                    (
                        u32::try_from(mode.width).unwrap_or(0),
                        u32::try_from(mode.height).unwrap_or(0),
                        u32::try_from(mode.refresh).unwrap_or(0),
                    )
                }),
                scale: output.scale,
                focused_workspace: output.current_workspace,
            })
            .collect())
    }

    fn children(node: &Node) -> impl Iterator<Item = &Node> {
        node.nodes.iter().chain(node.floating_nodes.iter())
    }

    fn is_focused(node: &Node) -> bool {
        node.focused
    }

    fn identity(node: &Node) -> NodeIdentity {
        let props = node.window_properties.as_ref();
        NodeIdentity {
            id: sway_id(node.id),
            class: node
                .app_id
                .clone()
                .or_else(|| props.and_then(|props| props.class.clone())),
            title: node
                .name
                .clone()
                .or_else(|| props.and_then(|props| props.title.clone())),
        }
    }

    fn rect(node: &Node) -> Option<Rect> {
        Some(Rect {
            x: node.rect.x,
            y: node.rect.y,
            width: u32::try_from(node.rect.width).ok()?,
            height: u32::try_from(node.rect.height).ok()?,
        })
    }

    async fn windows(tree: &Node) -> Vec<Window> {
        let mut windows = Vec::new();
        collect_windows(tree, None, &mut windows);
        windows
    }
}

/// Start the Sway backend and hand out its abilities: those every IPC backend has, the
/// rectangle of a window, a headless output, and a seat of the agent's own.
pub(crate) async fn start(shutdown: watch::Receiver<bool>) -> (Abilities, Option<WmHandle>) {
    let (backend, mut abilities, mut handle) =
        ipc_backend::start_or_disconnected(SwayIpc, shutdown.clone()).await;
    abilities.placement = Some(Arc::new(placement::SwayPlacement::new(Arc::clone(
        &backend,
    ))));
    let (outputs, unplugging) = output::SwayOutputs::start(Arc::clone(&backend), shutdown);
    abilities.own_output = Some(Arc::new(outputs));
    abilities.own_seat = own_seat(backend);
    handle.tasks.push(unplugging);
    (abilities, Some(handle))
}

#[cfg(feature = "wayland")]
fn own_seat(backend: Arc<IpcBackend<SwayIpc>>) -> Option<Arc<dyn OwnSeat>> {
    Some(Arc::new(seat::SwaySeat::new(backend)))
}

#[cfg(not(feature = "wayland"))]
fn own_seat(_backend: Arc<IpcBackend<SwayIpc>>) -> Option<Arc<dyn OwnSeat>> {
    None
}

fn ipc_event(event: Event) -> IpcEvent {
    match event {
        Event::Window(window) => focus_change(&window).unwrap_or(IpcEvent::Ignored),
        Event::Workspace(data) if matches!(data.change, WorkspaceChange::Focus) => {
            IpcEvent::WorkspaceFocused(data.current.and_then(|node| node.name))
        }
        _ => IpcEvent::Ignored,
    }
}

fn focus_change(window: &WindowEvent) -> Option<IpcEvent> {
    let kind = match window.change {
        WindowChange::Focus => WindowChangeKind::Focus,
        WindowChange::Title => WindowChangeKind::Title,
        WindowChange::Close => WindowChangeKind::Close,
        _ => return None,
    };
    Some(IpcEvent::WindowChanged(
        kind,
        SwayIpc::identity(&window.container),
    ))
}

fn collect_windows(node: &Node, parent_workspace: Option<&str>, out: &mut Vec<Window>) {
    let workspace = if matches!(node.node_type, NodeType::Workspace) {
        node.name.as_deref()
    } else {
        parent_workspace
    };

    if is_view(node)
        && let Some(id) = sway_id(node.id)
    {
        let props = node.window_properties.as_ref();
        let class = props.and_then(|props| props.class.clone());
        let app = node.app_id.clone().or(class);
        let title = node
            .name
            .clone()
            .or_else(|| props.and_then(|props| props.title.clone()));
        out.push(Window {
            id,
            app,
            title,
            workspace: workspace.map(str::to_string),
            pid: node.pid.and_then(|pid| u32::try_from(pid).ok()),
        });
    }

    for child in SwayIpc::children(node) {
        collect_windows(child, workspace, out);
    }
}

/// A `Con` holding a client, as opposed to a split container of other cons.
fn is_view(node: &Node) -> bool {
    matches!(node.node_type, NodeType::Con | NodeType::FloatingCon)
        && (node.pid.is_some() || SwayIpc::children(node).next().is_none())
}

fn sway_id(raw: i64) -> Option<WindowId> {
    u64::try_from(raw).ok().and_then(WindowId::new)
}

/// `action` as Sway must be sent it to read each `$` as written: in every argument of a
/// command Sway replaces `$name` by a config variable and `$$` by `$`, and leaves a `$`
/// after a single `\` alone. Not for a criteria head, where Sway replaces nothing.
fn with_literal_dollars(action: &str) -> String {
    let mut literal = String::with_capacity(action.len());
    let mut last_two = [' ', ' '];
    for next in action.chars() {
        let is_left_alone = last_two[1] == '\\' && last_two[0] != '\\';
        if next == '$' && !is_left_alone {
            literal.push('$');
        }
        literal.push(next);
        last_two = [last_two[1], next];
    }
    literal
}

#[cfg(test)]
mod tests {
    use super::fixture::{node, view};
    use super::*;

    #[test]
    fn a_dollar_is_sent_as_sway_reads_one() {
        for (action, sent) in [
            (
                r#"exec "xdg-open '/tmp/a$term'""#,
                r#"exec "xdg-open '/tmp/a$$term'""#,
            ),
            (r#"workspace "$ws1""#, r#"workspace "$$ws1""#),
            (r#"exec "echo $$ $""#, r#"exec "echo $$$$ $$""#),
            (r#"exec "echo 'a\$term'""#, r#"exec "echo 'a\$term'""#),
            (r#"exec "echo 'a\\$term'""#, r#"exec "echo 'a\\$$term'""#),
            (r#"exec "echo '$\$$'""#, r#"exec "echo '$$\$$$'""#),
        ] {
            assert_eq!(with_literal_dollars(action), sent, "{action}");
        }
    }

    #[test]
    fn split_container_is_not_listed_as_a_window() {
        let split = node(
            3,
            "con",
            "",
            &[view(4, "foot", "shell"), view(5, "firefox", "docs")],
        );
        let workspace = node(2, "workspace", "1", &[split]);
        let tree: Node = serde_json::from_value(node(1, "root", "root", &[workspace]))
            .expect("tree fixture deserializes");

        let mut windows = Vec::new();
        collect_windows(&tree, None, &mut windows);

        let listed: Vec<_> = windows
            .iter()
            .map(|window| {
                (
                    window.id.get(),
                    window.app.as_deref(),
                    window.workspace.as_deref(),
                )
            })
            .collect();
        assert_eq!(
            listed,
            [
                (4, Some("foot"), Some("1")),
                (5, Some("firefox"), Some("1"))
            ]
        );
    }
}
