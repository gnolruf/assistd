//! What paused task runs wait on the user for: the registries `TaskConfirm` and `TaskAnswer`
//! answer, the parking that pauses a run, gives up its lane, and resumes it first in the
//! queue, and the "always" answer that adds a web host to the task's allowed hosts.

use std::collections::HashMap;
use std::collections::hash_map::{Entry, OccupiedEntry};
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex as StdMutex;
use thiserror::Error;
use tokio::sync::oneshot;
use tracing::{info, warn};

use assistd_ipc::{
    HostName, PausedConfirmation, PausedPrompt, Question, QuestionAnswer, TaskId, TaskRunId,
};
use assistd_memory::TaskRecord;
use assistd_tools::{Answer, Approval, ConfirmationRequest, PromptParking, Unattended};

use super::run_lane::RunLane;
use super::{FailedStep, TaskError, TaskService};
use crate::bus::EventSink;

/// Why a `TaskConfirm` or `TaskAnswer` was refused.
#[derive(Debug, Error)]
pub enum TaskPromptError {
    #[error("task run {0} is not waiting on confirmation {1}")]
    NotConfirming(TaskRunId, String),

    #[error("task run {0} is not waiting on questions {1}")]
    NotAsking(TaskRunId, String),

    #[error("confirmation {0} offers no host to allow for the task")]
    NoHost(String),
}

/// The prompt of one kind each paused task run waits on, with where its answer goes.
#[derive(Debug)]
pub(super) struct PausedRuns<W> {
    waiting: StdMutex<HashMap<TaskRunId, Waiting<W>>>,
}

impl<W> Default for PausedRuns<W> {
    fn default() -> Self {
        Self {
            waiting: StdMutex::default(),
        }
    }
}

impl<W> PausedRuns<W> {
    /// Record `answer_to` as where the answer to prompt `prompt_id` of `run` goes, until the
    /// returned guard drops.
    fn register(&self, run: TaskRunId, prompt_id: String, answer_to: W) -> RegisteredWait<'_, W> {
        let waiting = Waiting {
            prompt_id: prompt_id.clone(),
            answer_to,
        };
        self.waiting.lock().insert(run, waiting);
        RegisteredWait {
            runs: self,
            run,
            prompt_id,
        }
    }
}

/// A prompt a paused run waits on.
#[derive(Debug)]
struct Waiting<W> {
    prompt_id: String,
    answer_to: W,
}

/// Where the answer to a confirmation a run of `task` waits on goes.
#[derive(Debug)]
pub(super) struct ConfirmWait {
    task: TaskId,
    /// The web host an "always" answer allows for the task.
    host: Option<HostName>,
    answer: oneshot::Sender<Answer>,
}

impl PausedRuns<ConfirmWait> {
    /// Answer confirmation `confirm_id`, which `run` must wait on, with `answer`; an
    /// [`Approval::Always`] returns the host it allows, and is refused when none is offered.
    fn answer(
        &self,
        run: TaskRunId,
        confirm_id: &str,
        answer: Answer,
    ) -> Result<Option<AllowedHost>, TaskPromptError> {
        let mut waiting = self.waiting.lock();
        let entry = waiting_on(&mut waiting, run, confirm_id)
            .ok_or_else(|| TaskPromptError::NotConfirming(run, confirm_id.to_string()))?;
        let confirm = &entry.get().answer_to;
        let allowed = match (answer.approval(), &confirm.host) {
            (Approval::Always, Some(host)) => Some(AllowedHost {
                task: confirm.task,
                host: host.clone(),
            }),
            (Approval::Always, None) => {
                return Err(TaskPromptError::NoHost(confirm_id.to_string()));
            }
            (Approval::Once | Approval::Deny, _) => None,
        };
        let _ = entry.remove().answer_to.answer.send(answer);
        Ok(allowed)
    }
}

impl PausedRuns<oneshot::Sender<Vec<QuestionAnswer>>> {
    /// Answer questions `raise_id`, which `run` must wait on, with `answers`.
    fn answer(
        &self,
        run: TaskRunId,
        raise_id: &str,
        answers: Vec<QuestionAnswer>,
    ) -> Result<(), TaskPromptError> {
        let mut waiting = self.waiting.lock();
        let entry = waiting_on(&mut waiting, run, raise_id)
            .ok_or_else(|| TaskPromptError::NotAsking(run, raise_id.to_string()))?;
        let _ = entry.remove().answer_to.send(answers);
        Ok(())
    }
}

/// The entry of `run` while it waits on prompt `prompt_id`.
fn waiting_on<'runs, W>(
    waiting: &'runs mut HashMap<TaskRunId, Waiting<W>>,
    run: TaskRunId,
    prompt_id: &str,
) -> Option<OccupiedEntry<'runs, TaskRunId, Waiting<W>>> {
    match waiting.entry(run) {
        Entry::Occupied(entry) if entry.get().prompt_id == prompt_id => Some(entry),
        Entry::Occupied(_) | Entry::Vacant(_) => None,
    }
}

/// A web host an "always" answer allows for the runs of `task`.
#[derive(Debug)]
struct AllowedHost {
    task: TaskId,
    host: HostName,
}

/// A prompt registered in [`PausedRuns`], forgotten when dropped.
struct RegisteredWait<'runs, W> {
    runs: &'runs PausedRuns<W>,
    run: TaskRunId,
    prompt_id: String,
}

impl<W> Drop for RegisteredWait<'_, W> {
    fn drop(&mut self) {
        if let Some(entry) = waiting_on(&mut self.runs.waiting.lock(), self.run, &self.prompt_id) {
            entry.remove();
        }
    }
}

/// Parks a task run's questions and the prompts its mode and hosts leave open: the run shows
/// as needing input and gives up its hold until the user answers, then waits first in the
/// queue for a lane.
#[derive(Debug)]
pub(super) struct TaskRunParking {
    pub(super) lane: Arc<RunLane>,
}

#[async_trait]
impl PromptParking for TaskRunParking {
    async fn park(&self, req: ConfirmationRequest) -> Answer {
        let (answer, answered) = oneshot::channel();
        let confirm_id = uuid::Uuid::new_v4().to_string();
        let host = match &req.unattended {
            Unattended::WebHost(host) => HostName::try_from(host.clone()).ok(),
            _ => None,
        };
        let lane = &self.lane;
        let wait = ConfirmWait {
            task: lane.task,
            host: host.clone(),
            answer,
        };
        let _registered = lane
            .tasks
            .confirms
            .register(lane.run, confirm_id.clone(), wait);
        info!(
            target: "assistd::tasks",
            tool = %req.tool,
            pattern = %req.matched_pattern,
            "task run paused to confirm a command"
        );
        let prompt = PausedPrompt::Confirmation(PausedConfirmation {
            confirm_id,
            tool: req.tool,
            script: req.script,
            matched_pattern: req.matched_pattern,
            host,
            source: req.source,
        });
        self.pause_until(prompt, answered)
            .await
            .unwrap_or(Approval::Deny.into())
    }

    async fn park_questions(&self, questions: Vec<Question>) -> Option<Vec<QuestionAnswer>> {
        let (answers, answered) = oneshot::channel();
        let raise_id = uuid::Uuid::new_v4().to_string();
        let lane = &self.lane;
        let _registered = lane
            .tasks
            .questions
            .register(lane.run, raise_id.clone(), answers);
        info!(target: "assistd::tasks", "task run paused on questions");
        let prompt = PausedPrompt::Questions {
            raise_id,
            questions,
        };
        self.pause_until(prompt, answered).await
    }
}

impl TaskRunParking {
    /// Pause the run on `prompt` until `answered`, then resume it; `None` when the run was
    /// cancelled first.
    async fn pause_until<A>(
        &self,
        prompt: PausedPrompt,
        answered: oneshot::Receiver<A>,
    ) -> Option<A> {
        self.pause(prompt).await;
        let answer = tokio::select! {
            biased;
            () = self.lane.cancel.cancelled() => return None,
            answer = answered => answer.ok(),
        };
        self.resume().await.then_some(answer).flatten()
    }

    async fn pause(&self, prompt: PausedPrompt) {
        let lane = &self.lane;
        lane.tasks
            .deps
            .admission
            .task_queue
            .mark_needs_input(lane.run, prompt);
        lane.release();
        if let Err(e) = lane
            .tasks
            .deps
            .store
            .set_run_needs_input(lane.run, true)
            .await
        {
            warn!(target: "assistd::tasks", error = %e, "recording that the run needs input failed");
        }
    }

    /// Wait first in the queue for a lane and take it again; `false` when the run was
    /// cancelled first.
    async fn resume(&self) -> bool {
        let lane = &self.lane;
        if !lane.regain().await {
            return false;
        }
        if let Err(e) = lane
            .tasks
            .deps
            .store
            .set_run_needs_input(lane.run, false)
            .await
        {
            warn!(target: "assistd::tasks", error = %e, "recording that the run resumed failed");
        }
        info!(target: "assistd::tasks", "task run resumed");
        true
    }
}

impl TaskService {
    pub(super) async fn handle_task_confirm(
        &self,
        id: String,
        run: TaskRunId,
        confirm_id: String,
        answer: Answer,
        tx: EventSink,
    ) -> Result<(), TaskError> {
        let Some(allowed) = self.confirms.answer(run, &confirm_id, answer)? else {
            return Ok(());
        };
        let record = self.allow_task_host(allowed).await;
        self.scheduler.reschedule();
        let record = record.context("allowing the host for the task failed")?;
        self.send_tasks(id, record.into_iter().collect(), &tx).await;
        Ok(())
    }

    pub(super) fn handle_task_answer(
        &self,
        run: TaskRunId,
        raise_id: &str,
        answers: Vec<QuestionAnswer>,
    ) -> Result<(), TaskError> {
        Ok(self.questions.answer(run, raise_id, answers)?)
    }

    /// Add `allowed.host` to its task's allowed hosts, unless already there, and return
    /// the task; `None` for a one-off task, whose only run holds the host already.
    async fn allow_task_host(&self, allowed: AllowedHost) -> Result<Option<TaskRecord>, TaskError> {
        let _pass = self.scheduler.hold().await;
        let mut record = self.deps.store.get(allowed.task).await?;
        if record.one_off {
            return Ok(None);
        }
        if record.spec.allowed_hosts.contains(&allowed.host) {
            return Ok(Some(record));
        }
        record.spec.allowed_hosts.push(allowed.host);
        let saved = self.deps.store.save(Some(record.id), record.spec).await?;
        Ok(Some(saved))
    }
}
