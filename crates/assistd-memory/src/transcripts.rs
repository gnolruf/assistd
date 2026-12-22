//! Session transcripts: sessions, turns, branches, and their messages.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use assistd_ipc::{Access, RelayCallId, TaskRunSummary};

use crate::{
    BranchId, EndedAgentRun, MessageId, NewRelayCall, PersistedAgentRun, Result, Seq, SessionId,
    StoredRelayCall, TurnId, UnansweredCall,
};

/// Role of a persisted message, stored as the `messages.role` code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PersistedRole {
    User,
    Assistant,
    Tool,
}

impl PersistedRole {
    /// The lowercase role name.
    pub fn as_wire(self) -> &'static str {
        match self {
            PersistedRole::User => "user",
            PersistedRole::Assistant => "assistant",
            PersistedRole::Tool => "tool",
        }
    }
}

/// One message as stored in the `messages` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistedMessage {
    pub content: String,
    pub kind: MessageKind,
}

/// The role of a [`PersistedMessage`] together with the fields only that role carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MessageKind {
    User,
    Assistant {
        /// The model's reasoning for this step; `None` when it gave none.
        reasoning: Option<Reasoning>,
        /// The tools this step called, in call order; empty for a plain reply.
        tool_calls: Vec<PersistedToolCall>,
    },
    Tool {
        call_id: String,
        tool_name: String,
        outcome: ToolOutcome,
        /// Whether the call could put data from this machine in the result.
        read_host: bool,
    },
}

impl PersistedMessage {
    /// A user prompt.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            kind: MessageKind::User,
        }
    }

    /// An assistant reply with no tool calls.
    pub fn assistant_text(content: impl Into<String>, reasoning: Option<Reasoning>) -> Self {
        Self::assistant(content.into(), reasoning, Vec::new())
    }

    /// A model step that requested tools; `content` is any accompanying text,
    /// possibly empty.
    pub fn assistant_tool_calls(
        content: impl Into<String>,
        calls: Vec<PersistedToolCall>,
        reasoning: Option<Reasoning>,
    ) -> Self {
        Self::assistant(content.into(), reasoning, calls)
    }

    /// The output of tool call `call_id`, which invoked tool `name`; `read_host` says
    /// whether the call could put data from this machine in it.
    pub fn tool_result(
        content: impl Into<String>,
        call_id: impl Into<String>,
        name: impl Into<String>,
        outcome: ToolOutcome,
        read_host: bool,
    ) -> Self {
        Self {
            content: content.into(),
            kind: MessageKind::Tool {
                call_id: call_id.into(),
                tool_name: name.into(),
                outcome,
                read_host,
            },
        }
    }

    /// The role this message is stored under.
    pub fn role(&self) -> PersistedRole {
        match self.kind {
            MessageKind::User => PersistedRole::User,
            MessageKind::Assistant { .. } => PersistedRole::Assistant,
            MessageKind::Tool { .. } => PersistedRole::Tool,
        }
    }

    fn assistant(
        content: String,
        reasoning: Option<Reasoning>,
        tool_calls: Vec<PersistedToolCall>,
    ) -> Self {
        Self {
            content,
            kind: MessageKind::Assistant {
                reasoning,
                tool_calls,
            },
        }
    }
}

/// The reasoning an assistant step streamed before answering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reasoning {
    pub text: String,
    /// Time from the first reasoning token to the last.
    pub duration_ms: u64,
}

/// One tool call requested by an assistant step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedToolCall {
    /// Server-assigned call id, matched by the [`MessageKind::Tool`] result.
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

/// How one tool run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolOutcome {
    pub exit_code: i64,
    pub duration_ms: u64,
}

/// What a tool call left beside its result, never part of the history the model sees.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolTrace {
    /// What the call touched; it may miss things.
    pub accesses: Vec<Access>,
    /// The sub-agent runs the call planned, in plan order, when they are stored with
    /// its result.
    pub agent_runs: Vec<PersistedAgentRun>,
    /// The call the result belongs to, when its runs were stored as it ran.
    pub relay_call: Option<RelayCallId>,
}

/// Per-branch metadata; `is_current_in_session` marks the session's current branch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchInfo {
    pub branch_id: BranchId,
    pub session_id: SessionId,
    pub session_started_at: DateTime<Utc>,
    pub session_title: Option<String>,
    pub name: String,
    pub parent_branch_id: Option<BranchId>,
    pub parent_branch_name: Option<String>,
    pub fork_point_seq: Option<Seq>,
    pub created_at: DateTime<Utc>,
    pub message_count: u64,
    pub is_current_in_session: bool,
    /// The later of the branch's creation and its newest message.
    pub last_active_at: DateTime<Utc>,
    /// The task run the session holds; `None` for a user's session.
    pub task_run: Option<TaskRunSummary>,
}

/// One persisted message on a branch, as replayed into the in-memory history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryRow {
    pub message_id: MessageId,
    pub seq: Seq,
    pub message: PersistedMessage,
    /// Set on the last message of its turn on the branch once that turn finished.
    pub turn_stats: Option<TurnStats>,
}

/// How long a finished turn ran and the tokens it produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnStats {
    pub duration_ms: u64,
    /// Tokens the turn added to the history.
    pub generated_tokens: u64,
}

/// The latest compaction summary of a branch. It stands in for every message
/// before `kept_from_seq` and for those after it through `steps_folded_through`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchSummary {
    /// Seq of the user message that opens the history kept word for word.
    pub kept_from_seq: Seq,
    /// Last seq of that user message's turn whose tool steps were folded into
    /// its call log; `None` when its turn is kept whole.
    pub steps_folded_through: Option<Seq>,
    /// Seq of the newest message on the branch when the compaction ran.
    pub compacted_after_seq: Seq,
    pub content: String,
    /// Time the compaction that wrote it took.
    pub duration_ms: u64,
}

/// Which rows of a branch [`TranscriptStore::load_branch`] returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryScope {
    Whole,
    /// From the summary's `kept_from_seq` on, dropping rows it stands in for.
    Unsummarized,
}

/// A branch's latest summary and its rows, read from one snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BranchHistory {
    pub summary: Option<BranchSummary>,
    /// Ordered by branch-local seq.
    pub rows: Vec<HistoryRow>,
}

/// Result of [`TranscriptStore::append_message_to_branch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppendedMessage {
    pub id: MessageId,
    /// Its position on the branch it was appended to.
    pub seq: Seq,
}

/// Result of [`TranscriptStore::begin_turn`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenedTurn {
    pub turn: TurnId,
    /// The turn's first message.
    pub message: AppendedMessage,
}

/// Result of [`TranscriptStore::undo_last_turn`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UndoOutcome {
    /// Number of `branch_messages` rows dropped.
    pub removed_messages: u64,
    pub last_user_text: Option<String>,
    /// Saved relay answers whose runs were deleted, for the caller to delete;
    /// those a fork still holds are kept.
    pub released_answer_files: Vec<PathBuf>,
}

/// The session [`TranscriptStore::active_session`] found, and its current branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResumeCandidate {
    pub session_id: SessionId,
    pub current_branch_id: BranchId,
}

/// Persistence for session transcripts.
#[async_trait]
pub trait TranscriptStore: fmt::Debug + Send + Sync + 'static {
    /// Atomically insert `session` and create its `main` branch.
    async fn begin_session_with_main_branch(&self, session: SessionId) -> Result<BranchId>;

    /// [`begin_session_with_main_branch`](Self::begin_session_with_main_branch), also
    /// making `session` the active session, in one transaction.
    async fn begin_active_session(&self, session: SessionId) -> Result<BranchId>;

    /// Open a new turn in `branch`'s session and append `prompt` to `branch` as its
    /// first message, as [`append_message_to_branch`](Self::append_message_to_branch)
    /// does, in one transaction.
    async fn begin_turn(&self, branch: BranchId, prompt: PersistedMessage) -> Result<OpenedTurn>;

    /// Make `branch` the current branch of `session` and `session` the active session, in
    /// one transaction. Errors with
    /// [`MemoryError::SessionNotFound`](crate::MemoryError::SessionNotFound), or
    /// [`MemoryError::BranchNotFound`](crate::MemoryError::BranchNotFound) for another session's.
    async fn activate_branch(&self, session: SessionId, branch: BranchId) -> Result<()>;

    /// Record that no saved session is active.
    async fn clear_active_session(&self) -> Result<()>;

    /// Read the current branch pointer for `session`, if any.
    async fn current_branch(&self, session: SessionId) -> Result<Option<BranchId>>;

    /// Append `msg` to `branch` and its session in one transaction. Errors with
    /// [`MemoryError::BranchNotFound`](crate::MemoryError::BranchNotFound) when `branch` is missing.
    async fn append_message_to_branch(
        &self,
        branch: BranchId,
        turn: TurnId,
        msg: PersistedMessage,
    ) -> Result<AppendedMessage>;

    /// Append the tool result `msg` as [`append_message_to_branch`](Self::append_message_to_branch)
    /// does, with the `trace` its call left, in one transaction.
    async fn append_tool_result(
        &self,
        branch: BranchId,
        turn: TurnId,
        msg: PersistedMessage,
        trace: ToolTrace,
    ) -> Result<AppendedMessage>;

    /// The sub-agent runs stored with each tool result on `branch`, in plan order.
    async fn load_agent_runs(
        &self,
        branch: BranchId,
    ) -> Result<HashMap<MessageId, Vec<PersistedAgentRun>>>;

    /// Store that a `relay` call of `turn`, a turn of `branch`'s session, started, and
    /// return what it is stored as. Errors with
    /// [`MemoryError::BranchNotFound`](crate::MemoryError::BranchNotFound) when `branch` is missing.
    async fn begin_relay_call(
        &self,
        branch: BranchId,
        turn: TurnId,
        call: NewRelayCall,
    ) -> Result<RelayCallId>;

    /// Add `runs` to stored call `call`, numbered on from the runs it holds.
    async fn plan_agent_runs(&self, call: RelayCallId, runs: Vec<PersistedAgentRun>) -> Result<()>;

    /// Record how a run of stored call `call` ended, in place of any earlier end of it.
    async fn end_agent_run(&self, call: RelayCallId, ended: EndedAgentRun) -> Result<()>;

    /// Store `handed_on` as what run `step` of stored call `call` hands on, in place of
    /// what its end left; nothing when no such run is stored.
    async fn hand_on_agent_run(
        &self,
        call: RelayCallId,
        step: u32,
        handed_on: String,
    ) -> Result<()>;

    /// Stored call `call` when it is one of `branch`'s session that a later call can
    /// resume; `None` for any other.
    async fn relay_call(
        &self,
        branch: BranchId,
        call: RelayCallId,
    ) -> Result<Option<StoredRelayCall>>;

    /// The tool calls of the newest step on `branch` that have no result; none when a
    /// message of another kind follows that step.
    async fn unanswered_calls(&self, branch: BranchId) -> Result<Vec<UnansweredCall>>;

    /// The branches that hold the turn of a stored `relay` call with no tool result.
    async fn branches_with_cut_off_relays(&self) -> Result<Vec<BranchId>>;

    /// Every branch of every session, most recently active first, then by
    /// branch id; one whose stored row no longer decodes is left out.
    async fn list_branches(&self) -> Result<Vec<BranchInfo>>;

    /// Metadata of `branch`, or `None` when it does not exist.
    async fn branch_info(&self, branch: BranchId) -> Result<Option<BranchInfo>>;

    /// Resolve `name` or `<session-id-prefix>/name` to a branch. An unqualified name
    /// prefers `prefer_session`; remaining ties go to the newest session.
    async fn resolve_branch(
        &self,
        target: &str,
        prefer_session: Option<SessionId>,
    ) -> Result<Option<(SessionId, BranchId)>>;

    /// The newest session whose id starts with `prefix`, ignoring ASCII case.
    async fn resolve_session(&self, prefix: &str) -> Result<Option<SessionId>>;

    /// Copy `src` into a new child branch `new_name` sharing its messages and make it current,
    /// in one transaction. Errors with [`BranchNotFound`](crate::MemoryError::BranchNotFound)
    /// or [`BranchNameTaken`](crate::MemoryError::BranchNameTaken).
    async fn fork_and_switch(&self, src: BranchId, new_name: &str) -> Result<BranchId>;

    /// `branch`'s summary and the rows `scope` selects; empty when the branch is missing.
    /// A message whose stored tool calls no longer decode is returned without them.
    async fn load_branch(&self, branch: BranchId, scope: HistoryScope) -> Result<BranchHistory>;

    /// Make `summary` the summary of `branch`, replacing any earlier one.
    async fn record_branch_summary(&self, branch: BranchId, summary: BranchSummary) -> Result<()>;

    /// Record how a finished stretch of `turn` ran, added to what earlier stretches of it
    /// recorded. Errors with
    /// [`MemoryError::TurnNotFound`](crate::MemoryError::TurnNotFound) when `turn` is missing.
    async fn record_turn_stats(&self, turn: TurnId, stats: TurnStats) -> Result<()>;

    /// The turn of the newest message on `branch`, or `None` when the branch is empty.
    async fn latest_turn(&self, branch: BranchId) -> Result<Option<TurnId>>;

    /// Flag `turn` as missing a message whose write failed. Errors with
    /// [`MemoryError::TurnNotFound`](crate::MemoryError::TurnNotFound) when `turn` is missing.
    async fn mark_turn_incomplete(&self, turn: TurnId) -> Result<()>;

    /// When the newest message on `branch` was written, or `None` when the branch is empty.
    async fn latest_branch_activity(&self, branch: BranchId) -> Result<Option<DateTime<Utc>>>;

    /// Drop the latest turn from `branch`, deleting its messages, the sub-agent runs
    /// stored with them and the turn row once no other branch references them.
    async fn undo_last_turn(&self, branch: BranchId) -> Result<UndoOutcome>;

    /// The session last made active and its current branch; `None` once it was cleared
    /// or the session deleted.
    async fn active_session(&self) -> Result<Option<ResumeCandidate>>;

    /// Current `sessions.title`, or `None` when none has been set.
    async fn session_title(&self, session: SessionId) -> Result<Option<String>>;

    /// Set `sessions.title` for `session`. Errors with
    /// [`MemoryError::SessionNotFound`](crate::MemoryError::SessionNotFound) when
    /// `session` was never saved.
    async fn set_session_title(&self, session: SessionId, title: &str) -> Result<()>;
}
