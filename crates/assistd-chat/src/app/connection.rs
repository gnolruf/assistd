//! Daemon connections: one-shot requests and the two-way query dialog.
//! Each reports a failure as [`ChatEvent::WireError`] before its terminal event.

use assistd_ipc::{
    Attachment, Event, EventBody, Handoff, ImageAttachment, IpcClient, IpcClientError,
    PermissionMode, PlanMode, Request, RequestBody,
};
use tokio::sync::mpsc;
use uuid::Uuid;

use super::{ActiveReply, App, ChatEvent, ChatMode, WireStream};

const QUERY_WRITER_CAPACITY: usize = 8;

impl App {
    /// Send `req` on a fresh connection and feed its events to the reducer
    /// tagged `stream`.
    pub(super) fn spawn_one_shot(&mut self, req: Request, stream: WireStream, label: &'static str) {
        let ipc = self.ipc.clone();
        let chat_tx = self.chat_tx.clone();
        self.tasks.spawn(async move {
            if let Err(message) = pump_one_shot(&ipc, req, stream, label, &chat_tx).await {
                let _ = chat_tx.send(ChatEvent::WireError { stream, message }).await;
            }
        });
    }

    /// Re-read the daemon's capabilities in the background.
    pub(super) fn spawn_capabilities_refresh(&mut self) {
        let ipc = self.ipc.clone();
        let chat_tx = self.chat_tx.clone();
        self.tasks.spawn(async move {
            if let Err(e) = forward_capabilities(&ipc, &chat_tx).await {
                tracing::debug!("capabilities refresh failed: {e:#}");
            }
        });
    }

    /// Open a query dialog for `text` in the chat's mode, handed to a sub-agent when
    /// `handoff` names one, and make it the active reply, whose writer carries the
    /// permission mode and confirmation answers back to the daemon.
    pub(super) fn spawn_query(
        &mut self,
        text: String,
        attachments: Vec<Attachment>,
        handoff: Option<Handoff>,
    ) {
        let plan = match self.mode {
            ChatMode::Act(_) => PlanMode::Offered,
            ChatMode::Plan => PlanMode::Planning,
        };
        let query = RequestBody::Query {
            text,
            attachments: wire_attachments(attachments),
            plan,
            handoff,
        };
        self.spawn_reply(query, true);
    }

    /// Open a dialog asking for the turn that hands the session's agent the results of its
    /// finished background runs, and make it the active reply. Nothing of it is drawn
    /// until the daemon starts the turn, which it does only when a result waits.
    pub(super) fn spawn_results_turn(&mut self) {
        self.spawn_reply(RequestBody::BackgroundResults, false);
    }

    /// Open a dialog on `body`, a request for a turn, and make it the active reply, whose
    /// writer carries the chat's permission mode and its answers back to the daemon.
    fn spawn_reply(&mut self, body: RequestBody, drawn: bool) {
        let (writer_tx, writer_rx) = mpsc::channel::<Request>(QUERY_WRITER_CAPACITY);
        if let ChatMode::Act(mode) = self.mode
            && mode != PermissionMode::Manual
        {
            let _ = writer_tx.try_send(Request::new(
                Uuid::new_v4().to_string(),
                RequestBody::SetPermissionMode { mode, plan: false },
            ));
        }
        let id = Uuid::new_v4().to_string();
        self.remember_own_turn(&id);
        self.active_reply = Some(ActiveReply {
            id: id.clone(),
            writer: Some(writer_tx),
            drawn,
        });
        let req = Request::new(id, body);
        let ipc = self.ipc.clone();
        let chat_tx = self.chat_tx.clone();
        self.tasks.spawn(async move {
            if let Err(message) = drive_query(&ipc, req, writer_rx, &chat_tx).await {
                let _ = chat_tx
                    .send(ChatEvent::WireError {
                        stream: WireStream::Reply,
                        message,
                    })
                    .await;
            }
        });
    }
}

fn wire_attachments(attachments: Vec<Attachment>) -> Vec<ImageAttachment> {
    attachments
        .into_iter()
        .map(|attachment| match attachment {
            Attachment::Image { mime, bytes } => ImageAttachment::from_bytes(mime, &bytes),
        })
        .collect()
}

/// Forward the events answering `req` until a terminal one. `Err` is the
/// wire-error message.
async fn pump_one_shot(
    ipc: &IpcClient,
    req: Request,
    stream: WireStream,
    label: &str,
    chat_tx: &mpsc::Sender<ChatEvent>,
) -> Result<(), String> {
    let mut events = ipc
        .one_shot(req)
        .await
        .map_err(|e| format!("{label} connect: {e}"))?;
    loop {
        match events.next_event().await {
            Ok(Some(event)) => {
                let terminal = event.is_terminal();
                let _ = chat_tx.send(ChatEvent::Wire { stream, event }).await;
                if terminal {
                    return Ok(());
                }
            }
            Ok(None) => return Err(format!("{label}: daemon closed stream mid-flight")),
            Err(e) => return Err(format!("{label} read: {e}")),
        }
    }
}

/// Forward only the `Capabilities` event of a `GetCapabilities` reply;
/// the startup failures it also reports are not news mid-session.
async fn forward_capabilities(
    ipc: &IpcClient,
    chat_tx: &mpsc::Sender<ChatEvent>,
) -> Result<(), IpcClientError> {
    if let Some(event) = request_capabilities(ipc).await? {
        let stream = WireStream::Status;
        let _ = chat_tx.send(ChatEvent::Wire { stream, event }).await;
    }
    Ok(())
}

/// The `Capabilities` event of a `GetCapabilities` reply, `None` when the daemon sent none.
pub(crate) async fn request_capabilities(ipc: &IpcClient) -> Result<Option<Event>, IpcClientError> {
    let req = Request::new(Uuid::new_v4().to_string(), RequestBody::GetCapabilities);
    let mut capabilities = None;
    ipc.request(req, |event| {
        if matches!(&event.body, EventBody::Capabilities { .. }) {
            capabilities = Some(event.clone());
        }
        Ok::<(), IpcClientError>(())
    })
    .await?;
    Ok(capabilities)
}

/// Forward the dialog's events to the reducer and `writer_rx`'s requests
/// to the daemon until a terminal event. The dialog outlives a closed
/// writer channel. `Err` is the wire-error message.
async fn drive_query(
    ipc: &IpcClient,
    req: Request,
    mut writer_rx: mpsc::Receiver<Request>,
    chat_tx: &mpsc::Sender<ChatEvent>,
) -> Result<(), String> {
    let mut conn = ipc
        .open_dialog(req)
        .await
        .map_err(|e| format!("query connect: {e}"))?;
    let mut writer_open = true;
    loop {
        tokio::select! {
            next = conn.next_event() => match next {
                Ok(Some(event)) => {
                    let terminal = event.is_terminal();
                    let _ = chat_tx
                        .send(ChatEvent::Wire {
                            stream: WireStream::Reply,
                            event,
                        })
                        .await;
                    if terminal {
                        return Ok(());
                    }
                }
                Ok(None) => return Err("daemon closed connection mid-stream".into()),
                Err(e) => return Err(format!("read: {e}")),
            },
            outgoing = writer_rx.recv(), if writer_open => match outgoing {
                Some(req) => conn.send(req).await.map_err(|e| format!("write: {e}"))?,
                None => writer_open = false,
            },
        }
    }
}
