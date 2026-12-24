//! `AppState` and the request dispatcher, which routes each family of `Request`
//! variants to the service that owns its state.

use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, SecondsFormat, Utc};
use thiserror::Error;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinError;
use tracing::warn;

use assistd_config::{Config, DefaultPermissionMode, ToolsConfig};
use assistd_embed::EmbedError;
use assistd_ipc::{
    Event, EventBody, PermissionMode, Request, RequestBody, Role, SearchKind, TaskRequest,
    WakeWordOp,
};
use assistd_llm::{LlmError, LlmHealthProbe};
use assistd_memory::{MemoryError, PersistedRole};
use assistd_tools::{OpenPrompts, SafetyJudge, TurnContext};
use assistd_utils::readiness::NotReady;
use assistd_voice::{CaptureUnavailable, ListenError, VoiceInputError};

use self::turns::TurnDeps;
use self::voice_handlers::HeardPrompt;
use crate::PresenceError;
use crate::admission::TurnAdmission;
use crate::admission::activity::Work;
use crate::agent::{AgentHost, HandoffRefused};
use crate::bus::{EventBus, EventSink};
use crate::judge::{BackendJudgeModel, safety_judge};
use crate::orchestration::RESULT_PERCENT;
use crate::planner::Planner;
use crate::presence::PresenceLlmHealthProbe;
use crate::relegate::RelegateTool;
use crate::tasks::{TaskDeps, TaskError, TaskService};
use crate::transcript::{SessionContext, TranscriptLog};
use crate::voice_gate::VoiceConfirmationGate;

pub(crate) mod branches;
pub(crate) mod capabilities;
pub(crate) mod chat_focus;
pub(crate) mod context;
pub(crate) mod documents_handlers;
pub(crate) mod host_reads;
pub(crate) mod mcp_handlers;
pub(crate) mod memory_handlers;
pub(crate) mod memory_stack;
pub(crate) mod presence_handlers;
pub(crate) mod readiness;
mod search_handlers;
mod session_lapse;
pub(crate) mod status_service;
pub(crate) mod subscribe;
pub(crate) mod subsystems;
pub(crate) mod turns;
pub(crate) mod voice_handlers;
pub(crate) mod wakeword_handlers;
pub(crate) mod wire;

pub use self::branches::{BranchService, branch_replay};
pub use self::documents_handlers::DocumentsService;
pub use self::mcp_handlers::{McpAccountError, McpAccounts, McpHost, McpLogin, McpService};
pub use self::memory_stack::MemoryStack;
pub use self::status_service::StatusService;
pub use self::subsystems::{McpServerStatus, Subsystems};
pub use self::turns::{Query, TurnOrigin, TurnService};
pub use self::voice_handlers::VoiceService;
pub use self::wakeword_handlers::MicError;
pub use self::wire::AttachmentError;

/// Why a request handler failed. Its text is the message of the request's `Error` event.
#[derive(Debug, Error)]
pub enum DispatchError {
    /// Another failure, prefixed with the step of the request it happened in.
    #[error("{context}: {source}")]
    Context {
        context: &'static str,
        source: Box<DispatchError>,
    },

    #[error("request exceeded {0}s envelope timeout")]
    EnvelopeTimeout(u64),

    #[error(
        "ConfirmResponse(confirm_id={0}) received with no matching ConfirmRequest in flight on \
         this connection"
    )]
    UnmatchedConfirmResponse(String),

    #[error("SetPermissionMode is honored only on a Query connection")]
    PermissionModeOffQuery,

    #[error("PlanVerdict answers a plan review on its Query connection")]
    PlanVerdictOffQuery,

    #[error("AnswerQuestions answers questions on their Query connection")]
    AnswerOffQuery,

    #[error("/fork: name must not be empty")]
    EmptyBranchName,

    #[error("/resume: no branch named {0:?}")]
    UnknownBranch(String),

    #[error("MCP is disabled (mcp.enabled = false) or has no sandbox to run in")]
    McpDisabled,

    #[error(transparent)]
    McpAccount(#[from] McpAccountError),

    #[error("document indexing is {0}")]
    DocumentsUnavailable(NotReady),

    #[error("{kind} are not searched while {setting} is false")]
    SearchKindOff {
        kind: SearchKind,
        setting: &'static str,
    },

    #[error("nothing is searched while memory.enabled and documents.enabled are false")]
    NothingSearched,

    #[error(transparent)]
    Mic(#[from] MicError),

    #[error(transparent)]
    Task(#[from] TaskError),

    #[error(transparent)]
    Presence(#[from] PresenceError),

    #[error("invalid attachment: {0}")]
    InvalidAttachment(#[from] AttachmentError),

    #[error("vision not available: model does not support images")]
    VisionUnsupported,

    #[error(transparent)]
    HandoffRefused(#[from] HandoffRefused),

    #[error("a turn that starts in plan mode cannot be handed to a sub-agent")]
    HandoffWhilePlanning,

    #[error(transparent)]
    Llm(#[from] LlmError),

    #[error("llm backend panicked: {0}")]
    AgentPanicked(#[source] JoinError),

    #[error(transparent)]
    Memory(#[from] MemoryError),

    #[error(transparent)]
    Embed(#[from] EmbedError),

    #[error(transparent)]
    VoiceUnavailable(#[from] CaptureUnavailable),

    #[error(transparent)]
    VoiceInput(#[from] VoiceInputError),

    #[error(transparent)]
    Listen(#[from] ListenError),
}

impl DispatchError {
    /// This failure with `context` in front of its message.
    pub(crate) fn context(self, context: &'static str) -> Self {
        Self::Context {
            context,
            source: Box::new(self),
        }
    }
}

/// Names the step of a request a failure happened in.
trait FailedStep<T> {
    fn context(self, context: &'static str) -> Result<T, DispatchError>;
}

impl<T, E: Into<DispatchError>> FailedStep<T> for Result<T, E> {
    fn context(self, context: &'static str) -> Result<T, DispatchError> {
        self.map_err(|e| e.into().context(context))
    }
}

/// The client behind a request. The default is no client at all: no process, and
/// nobody to answer a turn's prompts.
#[derive(Debug, Clone, Default)]
pub struct Requester {
    /// The client's process, when the socket reported one.
    pub pid: Option<u32>,
    /// What a turn the request starts runs in, its prompts answered over the connection.
    pub turn: TurnContext,
}

/// Shared, long-lived daemon state: the subsystems and stores, and the services that own
/// each request family's state.
#[derive(Debug)]
pub struct AppState {
    pub config: Arc<Config>,
    pub subsystems: Subsystems,
    pub memory: MemoryStack,
    /// The session and branch the user's turns are on.
    pub session_ctx: Arc<SessionContext>,
    pub bus: EventBus,
    pub tasks: Arc<TaskService>,
    pub voice: VoiceService,
    pub branches: Arc<BranchService>,
    pub turns: TurnService,
    pub mcp: McpService,
    pub documents: DocumentsService,
    pub status: StatusService,
    transcript: Arc<TranscriptLog>,
}

impl AppState {
    /// Assemble the state over `subsystems` and `memory`, on the session `session_ctx`
    /// points at, with as many model lanes as `slots`, the server's slot count, reports.
    pub fn from_parts(
        config: Config,
        subsystems: Subsystems,
        memory: MemoryStack,
        session_ctx: Arc<SessionContext>,
        slots: watch::Receiver<NonZeroU32>,
    ) -> Self {
        let config = Arc::new(config);
        let bus = EventBus::new();
        let admission = Arc::new(TurnAdmission::new(
            Arc::clone(&config),
            slots,
            subsystems.presence.subscribe_settled(),
        ));
        let transcript = Arc::new(TranscriptLog::new(
            Arc::clone(&memory.transcripts),
            Arc::clone(&session_ctx),
        ));
        let agents = agent_host(&config, &subsystems);
        let planner = Arc::new(planner(&config, &subsystems, agents.clone()));
        let tasks = TaskService::new(TaskDeps {
            config: Arc::clone(&config),
            store: Arc::clone(&memory.tasks),
            transcript: Arc::clone(&transcript),
            admission: Arc::clone(&admission),
            session_ctx: Arc::clone(&session_ctx),
            bus: bus.clone(),
            llm: Arc::clone(&subsystems.llm),
            presence: Arc::clone(&subsystems.presence),
            vision_revalidator: subsystems.vision_revalidator.clone(),
            tools: Arc::clone(&subsystems.tools),
            sub_agents: subsystems.sub_agents.clone(),
            watched_paths: Arc::clone(&subsystems.watched_paths),
            open_prompts: subsystems.open_prompts.clone(),
            agents: agents.clone(),
            planner: Arc::clone(&planner),
            slot_stash: subsystems.slot_stash.clone(),
            voice: Arc::clone(&subsystems.voice),
        });
        offer_relegate(&config, &subsystems, &session_ctx, &tasks);
        let voice_gate = voice_gate(&subsystems);
        let voice = voice_service(&config, &subsystems, &admission, &voice_gate);
        let branches = Arc::new(branch_service(
            &subsystems,
            &memory,
            &session_ctx,
            &transcript,
            &admission,
            &bus,
        ));
        let turns = TurnService::new(TurnDeps {
            config: Arc::clone(&config),
            llm: Arc::clone(&subsystems.llm),
            presence: Arc::clone(&subsystems.presence),
            tools: Arc::clone(&subsystems.tools),
            sub_agents: subsystems.sub_agents.clone(),
            agents,
            planner,
            vision_revalidator: subsystems.vision_revalidator.clone(),
            voice: Arc::clone(&subsystems.voice),
            voice_gate,
            open_prompts: subsystems.open_prompts.clone(),
            compositor: subsystems.compositor.clone(),
            embedder: Arc::clone(&memory.embedder),
            recall: Arc::clone(&memory.recall),
            embedding_cfg: memory.embedding_cfg.clone(),
            session_ctx: Arc::clone(&session_ctx),
            admission: Arc::clone(&admission),
            transcript: Arc::clone(&transcript),
            branches: Arc::clone(&branches),
            bus: bus.clone(),
        });
        let documents =
            DocumentsService::new(Arc::clone(&config), &subsystems, &memory, bus.clone());
        let status = StatusService {
            config: Arc::clone(&config),
            presence: Arc::clone(&subsystems.presence),
            voice: Arc::clone(&subsystems.voice),
            vision_revalidator: subsystems.vision_revalidator.clone(),
            mcp_servers: Arc::clone(&subsystems.mcp_servers),
            tools_disabled: subsystems.tools_disabled.clone(),
            sub_agents: subsystems.sub_agents.clone(),
            web_search: Arc::clone(&subsystems.web_search),
            documents: Arc::clone(&subsystems.documents),
            document_activity: documents.subscribe_activity(),
            embedder: Arc::clone(&memory.embedder),
            admission: Arc::clone(&admission),
            bus: bus.clone(),
        };
        let mcp = mcp_service(&subsystems, bus.clone());
        Self {
            config,
            subsystems,
            memory,
            session_ctx,
            bus,
            tasks,
            voice,
            branches,
            turns,
            mcp,
            documents,
            status,
            transcript,
        }
    }

    /// Where the events `req` produces for `client` go: also onto the bus, unless the
    /// client is subscribing to it.
    pub fn events_of(&self, req: &Request, client: mpsc::Sender<Event>) -> EventSink {
        match req.body {
            RequestBody::Subscribe { .. } => EventSink::unpublished(client),
            _ => EventSink::to_client(self.bus.clone(), client),
        }
    }

    /// The judge that answers for the user in Auto mode, when `tools.allow_auto_mode` allows it.
    pub fn safety_judge(&self) -> Option<SafetyJudge> {
        let model = BackendJudgeModel::new(Arc::clone(&self.subsystems.llm));
        safety_judge(&self.config, model)
    }

    /// The daemon's count of prompts the user has yet to answer.
    pub fn open_prompts(&self) -> OpenPrompts {
        self.subsystems.open_prompts.clone()
    }

    /// Watch whether `work` may run now, kept current until every receiver is dropped.
    pub fn permit(&self, work: Work) -> watch::Receiver<bool> {
        self.turns.deps.admission.permit(work)
    }

    /// Cancel every user turn, queued or running, as an interrupt does, and every one
    /// started afterwards. For daemon shutdown; idempotent.
    pub fn stop_turns(&self) {
        self.turns.deps.admission.stop_turns();
    }

    /// Wait for every queued transcript write and every background
    /// persistence task; none may be started afterwards.
    pub async fn finish_persistence(&self) {
        self.transcript.finish().await;
    }

    /// Route one request from `requester` to its handler, streaming events on `tx` and none
    /// after returning; every event but a subscriber's is published on the bus as it is
    /// produced. A handled request ends with `Done` and a failed one with its one `Error`
    /// event, the failure returned. Requests other than the long-lived ones are bounded by
    /// the dispatch envelope timeout.
    pub async fn dispatch(
        self: Arc<Self>,
        req: Request,
        requester: Requester,
        tx: mpsc::Sender<Event>,
    ) -> Result<(), DispatchError> {
        let tx = self.events_of(&req, tx);
        let id = req.id.clone();
        let ends_itself = Self::ends_itself(&req);
        let result = self
            .dispatch_within_envelope(req, requester, tx.clone())
            .await;
        match &result {
            Ok(()) if ends_itself => {}
            Ok(()) => tx.reply(id, EventBody::Done).await,
            Err(e) => {
                let message = e.to_string();
                tx.reply(id, EventBody::Error { message }).await;
            }
        }
        result
    }

    /// Requests whose handler ends them: a turn sends `Done` when its reply is complete and
    /// only then waits for it to be spoken, and a subscription has no end.
    fn ends_itself(req: &Request) -> bool {
        matches!(
            req.body,
            RequestBody::Query { .. }
                | RequestBody::BackgroundResults
                | RequestBody::PttStop
                | RequestBody::Subscribe { .. }
        )
    }

    async fn dispatch_within_envelope(
        self: Arc<Self>,
        req: Request,
        requester: Requester,
        tx: EventSink,
    ) -> Result<(), DispatchError> {
        if Self::outlives_dispatch_envelope(&req) {
            return self.dispatch_inner(req, requester, tx).await;
        }
        let timeout_secs = self.config.timeouts.dispatch_envelope_secs;
        let req_id = req.id.clone();
        let req_kind = req.kind();
        let inner = self.dispatch_inner(req, requester, tx);
        tokio::time::timeout(Duration::from_secs(timeout_secs), inner)
            .await
            .unwrap_or_else(|_| {
                warn!(
                    target: "assistd::state",
                    id = %req_id,
                    kind = req_kind,
                    timeout_secs,
                    "dispatch envelope timeout exceeded; aborting request"
                );
                Err(DispatchError::EnvelopeTimeout(timeout_secs))
            })
    }

    /// Requests the envelope timeout leaves alone: a subscription lives as long as its client
    /// and a document reindex as the passes it follows, an agent or planning turn is bounded
    /// per step, a wake-word session by its idle timeout, an MCP login by its sign-in timeout.
    fn outlives_dispatch_envelope(req: &Request) -> bool {
        matches!(
            req.body,
            RequestBody::Subscribe { .. }
                | RequestBody::Query { .. }
                | RequestBody::BackgroundResults
                | RequestBody::Task(TaskRequest::Refine { .. })
                | RequestBody::PttStop
                | RequestBody::McpLogin { .. }
                | RequestBody::DocumentsReindex
                | RequestBody::WakeWord {
                    op: WakeWordOp::TestStart
                }
        )
    }

    /// Transcribe the push-to-talk press being released and run what it heard as a turn;
    /// a press that starts no turn ends here.
    async fn handle_ptt_stop(&self, id: String, tx: EventSink) -> Result<(), DispatchError> {
        match self.voice.handle_ptt_stop(id.clone(), &tx).await? {
            Some(HeardPrompt { query, cancel }) => self.turns.run_query(query, tx, cancel).await,
            None => {
                tx.reply(id, EventBody::Done).await;
                Ok(())
            }
        }
    }

    async fn dispatch_inner(
        self: Arc<Self>,
        req: Request,
        requester: Requester,
        tx: EventSink,
    ) -> Result<(), DispatchError> {
        let Request { id, body } = req;
        let peer_pid = requester.pid;
        match body {
            RequestBody::Query {
                text,
                attachments,
                plan,
                handoff,
            } => {
                let query =
                    Query::typed(id, text, attachments, plan, requester.turn).handed_to(handoff);
                self.turns.handle_query(query, tx).await
            }
            RequestBody::BackgroundResults => {
                self.turns
                    .handle_background_results(id, requester.turn, tx)
                    .await
            }
            RequestBody::PttStop => self.handle_ptt_stop(id, tx).await,
            RequestBody::Subscribe { filter } => {
                self.status.handle_subscribe(id, filter, tx).await;
                Ok(())
            }
            RequestBody::SetPresence { target } => {
                self.status.handle_set_presence(id, target, tx).await
            }
            RequestBody::PttStart => self.voice.handle_ptt_start(id, tx).await,
            RequestBody::ListenStart => self.voice.handle_listen_start(id, tx).await,
            RequestBody::ListenStop => self.voice.handle_listen_stop(id, tx).await,
            RequestBody::ListenToggle => self.voice.handle_listen_toggle(id, tx).await,
            RequestBody::WakeWord { op } => self.voice.handle_wake_word(id, op, tx).await,
            RequestBody::MemorySave { key, value } => {
                self.memory.handle_memory_save(key, value).await
            }
            RequestBody::MemoryLoad { key } => self.memory.handle_memory_load(id, key, tx).await,
            RequestBody::MemoryListAll { prefix, limit } => {
                self.memory
                    .handle_memory_list_all(id, prefix, limit, tx)
                    .await
            }
            RequestBody::MemoryDelete { key } => self.memory.handle_memory_delete(key).await,
            RequestBody::MemoryForget { memory_id } => {
                self.memory.handle_memory_forget(id, memory_id, tx).await
            }
            RequestBody::MemoryReindex => self.memory.handle_memory_reindex(id, tx).await,
            RequestBody::DocumentsStatus => self.documents.handle_documents_status(id, tx).await,
            RequestBody::DocumentsReindex => self.documents.handle_documents_reindex(id, tx).await,
            RequestBody::Search {
                query,
                limit,
                kinds,
            } => self.handle_search(id, query, limit, kinds, tx).await,
            RequestBody::GetPresence => self.status.handle_get_presence(id, tx).await,
            RequestBody::GetListenState => self.voice.handle_get_listen_state(id, tx).await,
            RequestBody::VoiceToggle => self.voice.handle_voice_toggle(id, tx).await,
            RequestBody::VoiceSkip => self.voice.handle_voice_skip(id, tx).await,
            RequestBody::InterruptTurn => self.voice.handle_interrupt_turn().await,
            RequestBody::GetVoiceState => self.voice.handle_get_voice_state(id, tx).await,
            RequestBody::GetCapabilities => self.status.handle_get_capabilities(id, tx).await,
            RequestBody::Fork { name } => self.branches.handle_fork(id, name, tx).await,
            RequestBody::Branches => self.branches.handle_branches(id, tx).await,
            RequestBody::Switch { target } => self.branches.handle_switch(id, target, tx).await,
            RequestBody::Undo => self.branches.handle_undo(id, tx).await,
            RequestBody::ResumeOrNew { recency_secs } => {
                self.branches
                    .handle_resume_or_new(id, recency_secs, tx)
                    .await
            }
            RequestBody::ReplayBranch => self.branches.handle_replay_branch(id, tx).await,
            RequestBody::NewSession => self.branches.handle_new_session(id, tx).await,
            RequestBody::ChatState { focused } => {
                self.turns.handle_chat_state(&id, focused, peer_pid)
            }
            RequestBody::ChatClosed => self.turns.handle_chat_closed(&id, peer_pid),
            RequestBody::GetChatFocus => self.turns.handle_get_chat_focus(id, tx).await,
            RequestBody::GetReadiness => self.status.handle_get_readiness(id, tx).await,
            RequestBody::McpLogin { server } => self.mcp.handle_mcp_login(id, server, tx).await,
            RequestBody::McpLogout { server } => self.mcp.handle_mcp_logout(id, server, tx).await,
            RequestBody::McpStatus => self.mcp.handle_mcp_status(id, tx).await,
            RequestBody::Task(task) => Box::pin(self.tasks.dispatch(id, task, tx))
                .await
                .map_err(DispatchError::from),
            RequestBody::ConfirmResponse { confirm_id, .. } => {
                Err(DispatchError::UnmatchedConfirmResponse(confirm_id))
            }
            RequestBody::SetPermissionMode { .. } => Err(DispatchError::PermissionModeOffQuery),
            RequestBody::PlanVerdict { .. } => Err(DispatchError::PlanVerdictOffQuery),
            RequestBody::AnswerQuestions { .. } => Err(DispatchError::AnswerOffQuery),
        }
    }
}

/// Where every agent in the daemon runs: on the main backend's server, replays waiting
/// on the presence manager's llama-server, a tool call given `timeouts.tool_call_secs`.
fn agent_host(config: &Config, subsystems: &Subsystems) -> AgentHost {
    let health: Arc<dyn LlmHealthProbe> = Arc::new(PresenceLlmHealthProbe::new(Arc::clone(
        &subsystems.presence,
    )));
    AgentHost::new(
        Arc::clone(&subsystems.llm),
        Some(health),
        Duration::from_secs(config.timeouts.tool_call_secs),
    )
}

fn voice_gate(subsystems: &Subsystems) -> Arc<VoiceConfirmationGate> {
    Arc::new(VoiceConfirmationGate::new(
        Arc::clone(&subsystems.voice),
        Arc::clone(&subsystems.llm),
    ))
}

/// Offer the main agent `relegate` over `tasks` beside its other tools, unless it has none.
fn offer_relegate(
    config: &Config,
    subsystems: &Subsystems,
    session_ctx: &SessionContext,
    tasks: &Arc<TaskService>,
) {
    if subsystems.tools_disabled.is_some() {
        return;
    }
    let history_tokens = config
        .chat
        .max_history_tokens
        .get()
        .min(config.model.context_budget());
    let reply_tokens = u64::from(history_tokens) * RESULT_PERCENT / 100;
    let relegate = RelegateTool::new(
        Arc::downgrade(tasks),
        session_ctx.session_updates(),
        u32::try_from(reply_tokens).unwrap_or(u32::MAX),
        config.memory.enabled,
    );
    subsystems.tools.extend(vec![Box::new(relegate)]);
}

/// The planner every planning turn and task refine goes through.
fn planner(config: &Config, subsystems: &Subsystems, agents: AgentHost) -> Planner {
    Planner::new(
        subsystems.planning.clone(),
        Arc::clone(&subsystems.tools),
        agents,
        config.tools.allow_auto_mode,
    )
}

fn voice_service(
    config: &Arc<Config>,
    subsystems: &Subsystems,
    admission: &Arc<TurnAdmission>,
    voice_gate: &Arc<VoiceConfirmationGate>,
) -> VoiceService {
    VoiceService::new(
        Arc::clone(config),
        Arc::clone(&subsystems.voice),
        Arc::clone(&subsystems.presence),
        Arc::clone(admission),
        Arc::clone(voice_gate),
    )
}

fn branch_service(
    subsystems: &Subsystems,
    memory: &MemoryStack,
    session_ctx: &Arc<SessionContext>,
    transcript: &Arc<TranscriptLog>,
    admission: &Arc<TurnAdmission>,
    bus: &EventBus,
) -> BranchService {
    BranchService {
        session_ctx: Arc::clone(session_ctx),
        transcripts: Arc::clone(&memory.transcripts),
        transcript: Arc::clone(transcript),
        admission: Arc::clone(admission),
        llm: Arc::clone(&subsystems.llm),
        presence: Arc::clone(&subsystems.presence),
        slot_stash: subsystems.slot_stash.clone(),
        bus: bus.clone(),
        task_store: Arc::clone(&memory.tasks),
    }
}

/// The service that signs the configured MCP servers in and out and reports them.
fn mcp_service(subsystems: &Subsystems, bus: EventBus) -> McpService {
    McpService {
        host: McpHost::new(
            Arc::clone(&subsystems.tools),
            Arc::clone(&subsystems.mcp_servers),
            bus,
        ),
        accounts: subsystems.mcp_accounts.clone(),
    }
}

/// The mode `tools` starts a chat window in and runs spoken turns in.
fn default_permission_mode(tools: &ToolsConfig) -> PermissionMode {
    match tools.effective_default_mode() {
        DefaultPermissionMode::Manual => PermissionMode::Manual,
        DefaultPermissionMode::AcceptEdits => PermissionMode::AcceptEdits,
        DefaultPermissionMode::Auto => PermissionMode::Auto,
    }
}

fn wire_role(role: PersistedRole) -> Role {
    match role {
        PersistedRole::User => Role::User,
        PersistedRole::Assistant => Role::Assistant,
        PersistedRole::Tool => Role::Tool,
    }
}

/// `at` as the RFC 3339 text (UTC, millisecond precision) the wire protocol carries.
fn wire_timestamp(at: DateTime<Utc>) -> String {
    at.to_rfc3339_opts(SecondsFormat::Millis, true)
}

#[cfg(test)]
pub(crate) mod tests;
