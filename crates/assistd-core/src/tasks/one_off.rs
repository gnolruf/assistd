//! One-off tasks: saved and queued in one step for a session's agent, their runs listed
//! for that agent, and their end broadcast when it comes.

use assistd_ipc::{Event, EventBody, TaskName, TaskRunId, TaskRunState};
use assistd_memory::{OneOffTask, Result as MemoryResult, SessionId, SessionTaskRun, TaskRunEnd};

use super::TaskService;
use super::dispatch::unrequested_run_id;

impl TaskService {
    /// Save `task` and queue its one run, last, returning the run's id. Errors when the
    /// task's session is not saved.
    pub(crate) async fn queue_one_off(&self, task: OneOffTask) -> MemoryResult<TaskRunId> {
        let (record, run) = self.deps.store.queue_one_off(task).await?;
        self.deps
            .admission
            .task_queue
            .push(run, record, unrequested_run_id(run));
        Ok(run)
    }

    /// The runs of the tasks of session `session` that are still kept, oldest first.
    pub(crate) async fn session_runs(
        &self,
        session: SessionId,
    ) -> MemoryResult<Vec<SessionTaskRun>> {
        self.deps.store.session_runs(session).await
    }

    /// Record that the result of run `run` was handed to the agent of its task's session.
    pub(crate) async fn hand_over_run(&self, run: TaskRunId) -> MemoryResult<()> {
        self.deps.store.mark_run_handed(run).await
    }

    /// Broadcast that run `run` of the task named `task_name`, whose session is
    /// `session`, ended as `end`.
    pub(super) fn publish_background_run_end(
        &self,
        run: TaskRunId,
        task_name: &TaskName,
        session: SessionId,
        end: TaskRunEnd,
    ) {
        let (state, reply) = match end {
            TaskRunEnd::Succeeded { reply } => (TaskRunState::Succeeded, Some(reply)),
            TaskRunEnd::Failed { reason } => (TaskRunState::Failed { reason }, None),
            TaskRunEnd::Cancelled => (TaskRunState::Cancelled, None),
        };
        self.deps.bus.publish(&Event::new(
            unrequested_run_id(run),
            EventBody::BackgroundRunEnded {
                run,
                task_name: task_name.clone(),
                session_id: session.to_string(),
                state,
                reply,
            },
        ));
    }
}
