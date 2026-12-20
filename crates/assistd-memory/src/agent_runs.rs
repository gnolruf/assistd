//! A sub-agent's run as stored: how it went, and its history as messages of its own,
//! which belong to the tool result of the call that started it and to no branch.

use chrono::{DateTime, Utc};

use assistd_ipc::{RelayMap, RelayStepEnd, RelayVerdict};

use crate::{BranchSummary, PersistedMessage, ToolTrace};

/// One sub-agent run a tool call planned: the plan's steps in order, then the parts its
/// map steps turned into and the checks of its steps' answers, numbered on from the steps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistedAgentRun {
    pub kind: RunKind,
    /// A few words naming the work.
    pub description: String,
    pub task: String,
    /// The name of the kind of sub-agent the run is of; never empty.
    pub agent: String,
    /// The numbers, counted from 1, of the earlier runs whose reports it was handed.
    pub after: Vec<u32>,
    /// What the run did; `None` when the plan ended before it started.
    pub record: Option<AgentRunRecord>,
}

/// What a stored run is in its plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunKind {
    /// A step one sub-agent ran.
    Step,
    /// A step run across a list, which has no history of its own: its parts have.
    Map(RelayMap),
    /// One sub-agent run of the map step numbered `of`.
    Part { of: u32 },
    /// One check of the answer of the step numbered `of`, and what it made of the answer;
    /// `None` when it ended without saying.
    Check {
        of: u32,
        verdict: Option<RelayVerdict>,
    },
}

/// A sub-agent run that started: how it ended, what it cost, and its history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentRunRecord {
    pub end: RelayStepEnd,
    pub duration_ms: u64,
    /// Tokens its history had held when it ended, once reported.
    pub tokens: Option<u32>,
    /// Its history in order, opened by the task as it was handed over.
    pub messages: Vec<RunMessage>,
    /// The latest compaction summary of its history; its seqs count `messages` from 0.
    pub summary: Option<BranchSummary>,
}

/// One message of a sub-agent's history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunMessage {
    pub message: PersistedMessage,
    /// When the sub-agent sent or was given it, to the millisecond.
    pub created_at: DateTime<Utc>,
    /// What the call behind a tool result left: what it touched, as the run's tools saw
    /// it, and the runs of the sub-agents it started.
    pub trace: ToolTrace,
}
