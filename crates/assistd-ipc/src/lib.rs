//! Wire types for the daemon's Unix-socket protocol: line-delimited JSON,
//! with [`Request`] lines from the client and, after one [`Hello`], [`Event`] lines back.

use serde::{Deserialize, Serialize};

mod access;
mod agent;
pub mod attachment;
#[cfg(feature = "client")]
pub mod client;
mod documents;
mod event;
pub mod mcp;
mod permission;
mod presence;
mod question;
mod readiness;
mod relay;
mod request;
mod search;
pub mod socket;
mod status;
pub mod task;
pub mod tool_report;
mod voice;
pub mod wakeword;

pub use access::{Access, AccessAction};
pub use agent::{AgentId, CompactionCut, LlmEvent, RelayCallId, ToolCall};
pub use attachment::{Attachment, ImageAttachment, ImageMime};
#[cfg(feature = "client")]
pub use client::{DialogConnection, EventStream, IpcClient, IpcClientError};
pub use documents::{
    DocumentActivity, DocumentPass, DocumentPassCounts, DocumentPassEnd, DocumentRootStatus,
    DocumentSkipReason, PageTranscriptionState, PageTranscriptionStatus, SkippedFiles,
};
pub use event::{Event, EventBody, EventKind, Role, TurnStats};
pub use mcp::{McpServerState, McpTransportKind, TokenRevocation};
pub use permission::{ConfirmSource, ConfirmTerm, PermissionMode, PlanMode, PlanVerdict};
pub use presence::{DownloadProgress, PresenceState, PresenceTarget};
pub use question::{Question, QuestionAnswer, RAISE_TOOL};
pub use readiness::{ComponentReadiness, StartupComponent, StartupReadiness};
pub use relay::{Handoff, OfferedAgent, RelayMap, RelayStepEnd, RelayStepPlan, RelayVerdict};
pub use request::{Request, RequestBody, SubscribeFilter};
pub use search::{SearchKind, SearchPlace};
pub use socket::socket_path;
pub use status::{Component, StatusKind, StatusSeverity};
pub use task::{
    ActionOutlook, AnticipatedAction, AppName, DEFAULT_EVENT_COOLDOWN_SECS,
    DEFAULT_PATH_DEBOUNCE_SECS, DefinitionHash, FinishOutcome, HostName, InteractionHold, KeptRuns,
    LaneHolder, MAX_KEPT_RUNS, MAX_LISTED_RUNS, MissedFire, ModeRecommendation, PausedConfirmation,
    PausedPrompt, Plan, PlanId, PlanStep, PlannedAction, QueueItem, SuspendReason, TaskAllowance,
    TaskEvent, TaskId, TaskName, TaskPrompt, TaskQueueOp, TaskQueueSnapshot, TaskRequest,
    TaskRunId, TaskRunRecord, TaskRunState, TaskRunSummary, TaskSpec, TaskSpecError, TaskTrigger,
};
pub use tool_report::{ToolAttachment, ToolReport, ToolStreams};
pub use voice::{ListenPhase, VoiceCaptureState};
pub use wakeword::WakeWordOp;

/// The assistd version this build speaks the protocol of; a daemon and its clients must
/// share it.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The line the daemon writes when it accepts a connection, ahead of every [`Event`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Hello {
    /// The daemon's [`VERSION`].
    pub daemon_version: String,
}

impl Hello {
    /// The hello of a daemon from this build.
    pub fn current() -> Self {
        Self {
            daemon_version: VERSION.to_owned(),
        }
    }
}

#[cfg(test)]
mod tests;
