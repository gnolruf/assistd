//! i3 IPC protocol over `tokio-i3ipc`: one socket serves commands, a
//! second feeds the event stream that keeps the focus snapshot current.
//! The X server names the process of each window, which i3 does not.

use std::sync::Arc;

use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use tokio::sync::watch;
use tokio_i3ipc::{
    I3,
    event::{Event, Subscribe, WindowChange, WindowData, WorkspaceChange},
    reply,
};

use crate::ipc_backend::{self, IpcEvent, IpcProtocol, NodeIdentity, OpLabels};
use crate::snapshot::WindowChangeKind;
use crate::{
    Abilities, DisplayServer, OutputInfo, Rect, TransportError, Window, WindowId, WmError,
    WmHandle, WmResult, WorkspaceInfo, x11,
};

mod placement;

pub(crate) struct I3Ipc;

impl IpcProtocol for I3Ipc {
    type Cmd = I3;
    type Events = BoxStream<'static, std::io::Result<Event>>;
    type Node = reply::Node;

    const NAME: &'static str = "i3";
    const DISPLAY: DisplayServer = DisplayServer::X11;
    const OPS: OpLabels = OpLabels {
        run_command: "i3 RUN_COMMAND",
        get_tree: "i3 GET_TREE",
        get_workspaces: "i3 GET_WORKSPACES",
        get_outputs: "i3 GET_OUTPUTS",
    };

    async fn connect(&self) -> WmResult<(I3, Self::Events)> {
        let cmd = I3::connect()
            .await
            .map_err(|e| WmError::ipc("connect to i3 IPC (cmd socket)", e))?;
        let mut events_conn = I3::connect()
            .await
            .map_err(|e| WmError::ipc("connect to i3 IPC (events socket)", e))?;
        events_conn
            .subscribe([Subscribe::Window, Subscribe::Workspace])
            .await
            .map_err(|e| WmError::ipc("subscribe to i3 window+workspace events", e))?;
        Ok((cmd, events_conn.listen().boxed()))
    }

    async fn next_event(events: &mut Self::Events) -> Option<Result<IpcEvent, TransportError>> {
        Some(events.next().await?.map(ipc_event).map_err(Into::into))
    }

    async fn run_command(
        cmd: &mut I3,
        payload: &str,
    ) -> Result<Result<(), String>, TransportError> {
        let results = cmd.run_command(payload).await?;
        Ok(match results.into_iter().find(|result| !result.success) {
            Some(failed) => Err(failed.error.unwrap_or_else(|| "unknown error".into())),
            None => Ok(()),
        })
    }

    async fn get_tree(cmd: &mut I3) -> Result<reply::Node, TransportError> {
        Ok(cmd.get_tree().await?)
    }

    async fn get_workspaces(cmd: &mut I3) -> Result<Vec<WorkspaceInfo>, TransportError> {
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

    async fn get_outputs(cmd: &mut I3) -> Result<Vec<OutputInfo>, TransportError> {
        Ok(cmd
            .get_outputs()
            .await?
            .into_iter()
            .map(|output| OutputInfo {
                name: output.name,
                active: output.active,
                primary: output.primary,
                current_mode: None,
                scale: None,
                focused_workspace: output.current_workspace,
            })
            .collect())
    }

    fn children(node: &reply::Node) -> impl Iterator<Item = &reply::Node> {
        node.nodes.iter().chain(node.floating_nodes.iter())
    }

    fn is_focused(node: &reply::Node) -> bool {
        node.focused
    }

    fn identity(node: &reply::Node) -> NodeIdentity {
        NodeIdentity {
            id: WindowId::new(node.id as u64),
            class: node
                .window_properties
                .as_ref()
                .and_then(|props| props.class.clone()),
            title: node.name.clone(),
        }
    }

    /// The client window of a container that holds one, without the border
    /// i3 draws around it; otherwise the container.
    fn rect(node: &reply::Node) -> Option<Rect> {
        let (container, client) = (&node.rect, &node.window_rect);
        let (x, y, width, height) = if node.window.is_some() {
            (
                container.x + client.x,
                container.y + client.y,
                client.width,
                client.height,
            )
        } else {
            (container.x, container.y, container.width, container.height)
        };
        Some(Rect {
            x: i32::try_from(x).ok()?,
            y: i32::try_from(y).ok()?,
            width: u32::try_from(width).ok()?,
            height: u32::try_from(height).ok()?,
        })
    }

    async fn windows(tree: &reply::Node) -> Vec<Window> {
        let mut listed = Vec::new();
        collect_windows(tree, None, &mut listed);
        let (x_windows, mut windows): (Vec<u32>, Vec<Window>) = listed.into_iter().unzip();
        match x11::window_owners(x_windows).await {
            Ok(owners) => {
                for (window, owner) in windows.iter_mut().zip(owners) {
                    window.pid = owner;
                }
            }
            Err(error) => {
                tracing::debug!(target: "assistd::wm", "i3 windows listed without their processes: {error}");
            }
        }
        windows
    }
}

/// Start the i3 backend, and hand out its abilities.
pub(crate) async fn start(shutdown: watch::Receiver<bool>) -> (Abilities, Option<WmHandle>) {
    let (backend, mut abilities, handle) =
        ipc_backend::start_or_disconnected(I3Ipc, shutdown).await;
    abilities.placement = Some(Arc::new(placement::I3Placement::new(backend)));
    (abilities, Some(handle))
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

fn focus_change(window: &WindowData) -> Option<IpcEvent> {
    let kind = match window.change {
        WindowChange::Focus => WindowChangeKind::Focus,
        WindowChange::Title => WindowChangeKind::Title,
        WindowChange::Close => WindowChangeKind::Close,
        _ => return None,
    };
    Some(IpcEvent::WindowChanged(
        kind,
        I3Ipc::identity(&window.container),
    ))
}

/// Each window below `node`, after the id the X server knows it by.
fn collect_windows(
    node: &reply::Node,
    parent_workspace: Option<&str>,
    out: &mut Vec<(u32, Window)>,
) {
    let workspace = if matches!(node.node_type, reply::NodeType::Workspace) {
        node.name.as_deref()
    } else {
        parent_workspace
    };

    if let Some(x_window) = node.window.and_then(|window| u32::try_from(window).ok())
        && let Some(id) = WindowId::new(node.id as u64)
    {
        let (app, title) = match node.window_properties.as_ref() {
            Some(props) => (props.class.clone(), props.title.clone()),
            None => (None, None),
        };
        let window = Window {
            id,
            app,
            title,
            workspace: workspace.map(str::to_string),
            pid: None,
        };
        out.push((x_window, window));
    }

    for child in I3Ipc::children(node) {
        collect_windows(child, workspace, out);
    }
}
