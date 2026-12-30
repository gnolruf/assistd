//! Rows and results of the [`TaskStore`](crate::TaskStore).

use std::path::PathBuf;

use chrono::{DateTime, Utc};

use assistd_ipc::{
    AppName, HostName, PermissionMode, TaskId, TaskName, TaskPrompt, TaskRunId, TaskRunState,
    TaskSpec, TaskTrigger,
};

use crate::SessionId;

/// One row from the `tasks` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskRecord {
    pub id: TaskId,
    pub spec: TaskSpec,
    /// When its triggers next fire, as last recorded; `None` after every save or
    /// enable until it is recorded again, and when nothing is due.
    pub next_fire: Option<DateTime<Utc>>,
    pub created_by: TaskAuthor,
    /// The session whose agent started it and is handed its runs' results; `None` for a
    /// task that reports to no agent.
    pub session: Option<SessionId>,
    /// Whether it was made for one run, queued as it was made, and goes when that run is
    /// pruned. The task list leaves it out.
    pub one_off: bool,
}

/// Who wrote a task's prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskAuthor {
    User,
    /// The main agent of the task's session.
    Agent,
}

/// A task made for one run, which is queued as the task is saved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OneOffTask {
    pub name: TaskName,
    pub prompt: TaskPrompt,
    pub mode: PermissionMode,
    pub allowed_hosts: Vec<HostName>,
    pub allowed_apps: Vec<AppName>,
    pub created_by: TaskAuthor,
    /// The session whose agent started it and is handed its run's result.
    pub session: SessionId,
    /// Whether the prompt may hold what was read from this machine.
    pub read_host: bool,
}

/// A run of a task with a session, as that session's agent is told of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTaskRun {
    pub run: TaskRunId,
    pub task: TaskId,
    pub name: TaskName,
    pub state: TaskRunState,
    /// The final reply; set only on a run that succeeded.
    pub reply: Option<String>,
    /// The session that holds the run's transcript, set once it started.
    pub transcript: Option<SessionId>,
    /// Whether its result may hold what was read from this machine.
    pub read_host: bool,
    /// Whether its result has been handed to the agent of the task's session.
    pub handed: bool,
}

impl SessionTaskRun {
    /// Whether the run has ended, so its result can be handed over.
    pub fn finished(&self) -> bool {
        matches!(
            self.state,
            TaskRunState::Succeeded | TaskRunState::Failed { .. } | TaskRunState::Cancelled
        )
    }

    /// Whether the run has ended and its session's agent has not been handed the result.
    pub fn owed(&self) -> bool {
        self.finished() && !self.handed
    }
}

/// How a run began.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunStart {
    pub trigger: TaskTrigger,
    /// Whether what was read from this machine is in its history before its first step.
    pub read_host: bool,
}

/// A row of the `tasks` table that no longer decodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UndecodableTask {
    pub id: TaskId,
    /// Its name as stored, unchecked.
    pub name: String,
    /// What about the row failed to decode.
    pub reason: String,
}

/// How a task run finished.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskRunEnd {
    /// The model answered; `reply` is its final reply.
    Succeeded {
        reply: String,
    },
    Failed {
        reason: String,
    },
    Cancelled,
}

/// A run waiting in the task queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaitingRun {
    pub run: TaskRunId,
    pub task: TaskId,
}

/// The task queue as the daemon left it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecoveredQueue {
    /// The runs waiting to start, in queue order.
    pub waiting: Vec<WaitingRun>,
    pub paused: bool,
}

/// What [`TaskStore::prune_runs`](crate::TaskStore::prune_runs) deleted.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrunedRuns {
    pub runs: u64,
    /// Saved relay answers the deleted sessions named, for the caller to delete.
    pub released_answer_files: Vec<PathBuf>,
}
