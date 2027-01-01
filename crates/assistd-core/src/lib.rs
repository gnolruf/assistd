//! Daemon glue: the agent loop, presence state machine, IPC socket server, `AppState`
//! dispatcher and saved-task scheduling.

mod admission;
pub mod agent;
mod build_tools;
pub mod bus;
mod dir_watch;
mod documents;
mod judge;
pub mod listen_dispatcher;
mod main_prompt;
mod orchestration;
pub mod planner;
pub mod presence;
pub mod presence_policy;
mod raise;
pub mod recovery;
mod relay;
mod relegate;
mod scratch;
pub mod socket;
pub mod state;
pub mod tasks;
mod transcript;
mod turn_driver;
mod vision;
mod voice_gate;
mod vram;

pub use admission::activity::Work;
pub use agent::{
    AcceptedHandoff, Agent, AgentDefinition, AgentEnd, AgentHost, AgentLimits, AgentOutcome,
    AgentTask, HandoffRefused, McpAccess, OfferedAgents, Permissions, Written,
};
pub use build_tools::{
    BuildToolsDeps, BuildToolsError, BuiltTools, build_tools, mcp_tool_approvals,
    probe_tool_sandbox,
};
pub use bus::{BusSubscription, ClientGone, EventBus, EventSink};
pub use documents::{
    DocumentFiles, DocumentIndex, DocumentsUnavailable, IndexDeps, IndexPasses, IndexProgress,
    MAX_DOCUMENT_CHUNKS, PageTranscription, PassCounts, PassEnd, PassProgress, RootPass, SkipCause,
    TranscriptionDeps, TranscriptionRun, document_indexing, remove_dropped_roots,
    transcribe_while_permitted,
};
pub use main_prompt::system_prompt;
pub use orchestration::{AnswerDirs, PlanLimits, RelayDeps};
pub use recovery::{
    Component, StatusSeverity, drain_join_set, install_panic_hook, spawn_supervised,
};

pub use presence::{
    BorrowedModel, PresenceError, PresenceManager, RequestGuard, SleepCause, VramShortfall,
    WakeRoom,
};
pub use state::{
    AppState, BranchService, DispatchError, DocumentsService, McpAccountError, McpAccounts,
    McpHost, McpLogin, McpServerStatus, McpService, MemoryStack, Query, Requester, StatusService,
    Subsystems, TurnOrigin, TurnService, VoiceService, branch_replay,
};
pub use tasks::{TaskError, TaskRunner, TaskService};
pub use transcript::{SessionContext, answer_cut_off_relays};
pub use vision::VisionRevalidator;
pub use vram::VramLedger;
