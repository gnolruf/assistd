//! Long-lived passive subscription to the daemon's broadcast bus.

use std::time::Duration;

use assistd_ipc::{
    Event, EventBody, EventKind, IpcClient, IpcClientError, Request, RequestBody, SubscribeFilter,
    client::EventStream as IpcEventStream,
};
use assistd_utils::backoff::backoff_delay;
use ksni::Handle;
use tokio::time::{MissedTickBehavior, interval};
use uuid::Uuid;

use super::menu::TrayItem;
use super::notifications::NotificationSink;

/// How often the tray is redrawn without an event, which keeps a running task's elapsed time
/// in the tooltip current.
const TOOLTIP_REFRESH: Duration = Duration::from_secs(30);

enum ExitReason {
    ServiceShutdown,
    DaemonClosed,
}

pub(super) async fn run(
    handle: Handle<TrayItem>,
    ipc: IpcClient,
    notifications: Option<NotificationSink>,
) {
    let mut attempt: u32 = 0;
    loop {
        match try_once(&handle, &ipc, notifications.as_ref()).await {
            Ok(ExitReason::ServiceShutdown) => return,
            Ok(ExitReason::DaemonClosed) => {
                tracing::info!(target: "tray", "daemon closed the subscribe connection");
                attempt = 0;
            }
            Err(e) => {
                tracing::warn!(target: "tray", "subscribe attempt failed: {e}");
            }
        }
        if push(&handle, TrayItem::set_disconnected).await.is_none() {
            return;
        }
        if let Some(sink) = &notifications {
            sink.set_disconnected();
        }
        tokio::time::sleep(backoff_delay(attempt)).await;
        attempt = attempt.saturating_add(1);
    }
}

async fn try_once(
    handle: &Handle<TrayItem>,
    ipc: &IpcClient,
    notifications: Option<&NotificationSink>,
) -> Result<ExitReason, IpcClientError> {
    let req = Request::new(
        Uuid::new_v4().to_string(),
        RequestBody::Subscribe {
            filter: subscribe_filter(),
        },
    );
    let stream = ipc.one_shot(req).await?;

    if push(handle, TrayItem::set_connected).await.is_none() {
        return Ok(ExitReason::ServiceShutdown);
    }

    seed_initial_state(handle, ipc, notifications).await;

    pump_events(handle, stream, notifications).await
}

fn subscribe_filter() -> SubscribeFilter {
    SubscribeFilter {
        kinds: vec![
            EventKind::Delta,
            EventKind::LastDelta,
            EventKind::ReasoningDelta,
            EventKind::ToolCall,
            EventKind::ToolResult,
            EventKind::Done,
            EventKind::Error,
            EventKind::Presence,
            EventKind::ListenState,
            EventKind::VoiceState,
            EventKind::SpeakingState,
            EventKind::ChatFocus,
            EventKind::SessionTitle,
            EventKind::Readiness,
            EventKind::TaskQueue,
            EventKind::TaskReply,
            EventKind::BackgroundRun,
        ],
    }
}

async fn pump_events(
    handle: &Handle<TrayItem>,
    mut stream: IpcEventStream,
    notifications: Option<&NotificationSink>,
) -> Result<ExitReason, IpcClientError> {
    let mut refresh = interval(TOOLTIP_REFRESH);
    refresh.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            next = stream.next_event() => {
                let Some(ev) = next? else {
                    return Ok(ExitReason::DaemonClosed);
                };
                if push(handle, |item| item.ingest(&ev)).await.is_none() {
                    return Ok(ExitReason::ServiceShutdown);
                }
                forward(notifications, &ev);
            }
            _ = refresh.tick() => {
                if push(handle, |_| false).await.is_none() {
                    return Ok(ExitReason::ServiceShutdown);
                }
            }
        }
    }
}

async fn seed_initial_state(
    handle: &Handle<TrayItem>,
    ipc: &IpcClient,
    notifications: Option<&NotificationSink>,
) {
    let presence_req = Request::new(Uuid::new_v4().to_string(), RequestBody::GetPresence);
    let listen_req = Request::new(Uuid::new_v4().to_string(), RequestBody::GetListenState);
    let chat_focus_req = Request::new(Uuid::new_v4().to_string(), RequestBody::GetChatFocus);
    let readiness_req = Request::new(Uuid::new_v4().to_string(), RequestBody::GetReadiness);
    let (presence_res, listen_res, chat_focus_res, readiness_res) = tokio::join!(
        ipc.one_shot(presence_req),
        ipc.one_shot(listen_req),
        ipc.one_shot(chat_focus_req),
        ipc.one_shot(readiness_req)
    );

    for stream in [presence_res, listen_res, chat_focus_res, readiness_res]
        .into_iter()
        .flatten()
    {
        consume_until_terminal(handle, stream, notifications).await;
    }
}

async fn consume_until_terminal(
    handle: &Handle<TrayItem>,
    mut stream: IpcEventStream,
    notifications: Option<&NotificationSink>,
) {
    loop {
        match stream.next_event().await {
            Ok(Some(ev)) => {
                let terminal = matches!(ev.body, EventBody::Done | EventBody::Error { .. });
                if push(handle, |item| item.ingest(&ev)).await.is_none() {
                    return;
                }
                forward(notifications, &ev);
                if terminal {
                    return;
                }
            }
            Ok(None) | Err(_) => return,
        }
    }
}

async fn push<F>(handle: &Handle<TrayItem>, update: F) -> Option<bool>
where
    F: FnOnce(&mut TrayItem) -> bool + Send,
{
    handle.update(update).await
}

fn forward(notifications: Option<&NotificationSink>, ev: &Event) {
    if let Some(sink) = notifications {
        sink.ingest(ev);
    }
}
