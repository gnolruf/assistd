//! Handlers for the `Task*` variants of `Request`.

use std::collections::HashMap;
use std::sync::Arc;

use chrono::{DateTime, Local, Utc};
use tracing::warn;

use assistd_ipc::{
    Event, EventBody, MAX_LISTED_RUNS, PermissionMode, TaskAllowance, TaskId, TaskRequest,
    TaskSpec, TaskTrigger,
};
use assistd_memory::TaskRecord;
use assistd_tools::Answer;

use super::event_triggers::{KeptWritable, check_chain, resolve_watched_paths};
use super::fire_times::{check_triggers, next_fire, upcoming_fires};
use super::{FailedStep, TaskError, TaskService};
use crate::bus::EventSink;
use crate::orchestration::delete_answer_files;

/// Fire times a `TaskCheckTrigger` reports.
const CHECKED_FIRES: usize = 3;

impl TaskService {
    /// Route one `Task` request to its handler.
    pub(crate) async fn dispatch(
        self: &Arc<Self>,
        id: String,
        req: TaskRequest,
        tx: EventSink,
    ) -> Result<(), TaskError> {
        match req {
            TaskRequest::List => self.handle_task_list(id, tx).await,
            TaskRequest::Save { task, spec } => self.handle_task_save(id, task, spec, tx).await,
            TaskRequest::Delete { task } => self.handle_task_delete(id, task, tx).await,
            TaskRequest::SetEnabled { task, enabled } => {
                self.handle_task_set_enabled(id, task, enabled, tx).await
            }
            TaskRequest::Run { task } => self.handle_task_run(id, task, tx).await,
            TaskRequest::Cancel { run } => Ok(self.cancel_task_run(run).await?),
            TaskRequest::Queue { op } => Ok(self.apply_task_queue_op(op).await?),
            TaskRequest::Confirm {
                run,
                confirm_id,
                allow,
                always,
                message,
            } => {
                let answer = Answer::from_wire(allow, always, message.as_deref());
                self.handle_task_confirm(id, run, confirm_id, answer, tx)
                    .await
            }
            TaskRequest::Answer {
                run,
                raise_id,
                answers,
            } => self.handle_task_answer(run, &raise_id, answers),
            TaskRequest::Runs { task } => self.handle_task_runs(id, task, tx).await,
            TaskRequest::Refine {
                prompt,
                mode,
                allowed_hosts,
                allowed_apps,
                feedback,
            } => {
                let ask = super::plans::RefineAsk {
                    prompt,
                    mode,
                    allowed: TaskAllowance::for_each_of(&allowed_hosts, &allowed_apps),
                    feedback,
                };
                self.handle_task_refine(id, ask, tx).await
            }
            TaskRequest::CheckTrigger { task, trigger } => {
                self.handle_task_check_trigger(id, task, trigger, tx).await
            }
        }
    }

    pub(super) async fn handle_task_list(
        &self,
        id: String,
        tx: EventSink,
    ) -> Result<(), TaskError> {
        let tasks = self.deps.store.list().await.context("task list failed")?;
        let undecodable = self
            .deps
            .store
            .undecodable()
            .await
            .context("task list failed")?;
        for task in undecodable {
            let _ = tx
                .send(Event::new(
                    id.clone(),
                    EventBody::UndecodableTask {
                        task_id: task.id,
                        name: task.name,
                        reason: task.reason,
                    },
                ))
                .await;
        }
        self.send_tasks(id, tasks, &tx).await;
        Ok(())
    }

    pub(super) async fn handle_task_runs(
        &self,
        id: String,
        task: TaskId,
        tx: EventSink,
    ) -> Result<(), TaskError> {
        let records = self
            .deps
            .store
            .runs(task, MAX_LISTED_RUNS)
            .await
            .context("task runs failed")?;
        for record in records {
            let _ = tx
                .send(Event::new(id.clone(), EventBody::TaskRunRecord { record }))
                .await;
        }
        Ok(())
    }

    pub(super) async fn handle_task_save(
        &self,
        id: String,
        task: Option<TaskId>,
        spec: TaskSpec,
        tx: EventSink,
    ) -> Result<(), TaskError> {
        let record = {
            let _pass = self.scheduler.hold().await;
            self.save_task(task, spec).await
        };
        self.scheduler.reschedule();
        self.events.rewatch();
        let record = record.context("task save failed")?;
        self.send_tasks(id, vec![record], &tx).await;
        Ok(())
    }

    pub(super) async fn handle_task_delete(
        &self,
        id: String,
        task: TaskId,
        tx: EventSink,
    ) -> Result<(), TaskError> {
        let deleted = {
            let _pass = self.scheduler.hold().await;
            self.deps.store.delete(task).await
        };
        if deleted.is_ok() {
            self.deps.admission.task_queue.forget_task(task);
            self.events.rewatch();
        }
        delete_answer_files(deleted.context("task delete failed")?).await;
        self.send_tasks(id, Vec::new(), &tx).await;
        Ok(())
    }

    pub(super) async fn handle_task_set_enabled(
        &self,
        id: String,
        task: TaskId,
        enabled: bool,
        tx: EventSink,
    ) -> Result<(), TaskError> {
        let record = {
            let _pass = self.scheduler.hold().await;
            self.deps.store.set_enabled(task, enabled).await
        };
        self.scheduler.reschedule();
        self.events.rewatch();
        let record = record.context("task set_enabled failed")?;
        self.send_tasks(id, vec![record], &tx).await;
        Ok(())
    }

    pub(super) async fn handle_task_check_trigger(
        &self,
        id: String,
        task: Option<TaskId>,
        trigger: TaskTrigger,
        tx: EventSink,
    ) -> Result<(), TaskError> {
        let fires = self.check_trigger(task, trigger).await?;
        tx.reply(id, EventBody::TriggerFires { fires }).await;
        Ok(())
    }

    /// Run the checks [`Self::save_task`] makes on one trigger of task `task`, returning its
    /// next [`CHECKED_FIRES`] fire times.
    async fn check_trigger(
        &self,
        task: Option<TaskId>,
        trigger: TaskTrigger,
    ) -> Result<Vec<DateTime<Utc>>, TaskError> {
        let stored = match task {
            Some(task) => self.deps.store.get(task).await?.spec.triggers,
            None => Vec::new(),
        };
        let now = Local::now();
        let mut triggers = [trigger];
        check_triggers(&triggers, &stored, &now)?;
        let kept_writable = KeptWritable::dirs(&self.deps.config.tools.scratch).await;
        resolve_watched_paths(&mut triggers, &kept_writable).await?;
        check_chain(task, &triggers, &self.deps.store.list().await?)?;
        Ok(upcoming_fires(&triggers[0], &now, CHECKED_FIRES))
    }

    /// Send each record as an `EventBody::Task`, with its last finished run.
    pub(super) async fn send_tasks(&self, id: String, records: Vec<TaskRecord>, tx: &EventSink) {
        let mut last_runs = self
            .deps
            .store
            .last_finished_runs()
            .await
            .unwrap_or_else(|e| {
                warn!(target: "assistd::tasks", "reading last task runs failed: {e}");
                HashMap::new()
            });
        for record in records {
            let next_fire = reported_next_fire(&record);
            let _ = tx
                .send(Event::new(
                    id.clone(),
                    EventBody::Task {
                        task_id: record.id,
                        last_run: last_runs.remove(&record.id),
                        trigger_failure: self.events.watch_failure(record.id),
                        spec: record.spec,
                        next_fire,
                    },
                ))
                .await;
        }
    }

    /// Save `spec` as task `task`, or as a new task, once its mode is one the daemon allows and
    /// its triggers pass
    /// [`check_triggers`] against those it replaces and [`check_chain`], with its
    /// watched paths tilde-expanded and none holding a directory every turn writes in.
    async fn save_task(
        &self,
        task: Option<TaskId>,
        mut spec: TaskSpec,
    ) -> Result<TaskRecord, TaskError> {
        if spec.mode == PermissionMode::Auto && !self.deps.config.tools.allow_auto_mode {
            return Err(TaskError::AutoModeOff);
        }
        if let Some(handoff) = &spec.handoff
            && let Err(refused) = self.deps.sub_agents.check(handoff.clone()).await
            && !refused.names_missing_file()
        {
            return Err(refused.into());
        }
        let stored = match task {
            Some(task) => self.deps.store.get(task).await?.spec.triggers,
            None => Vec::new(),
        };
        check_triggers(&spec.triggers, &stored, &Local::now())?;
        let kept_writable = KeptWritable::dirs(&self.deps.config.tools.scratch).await;
        resolve_watched_paths(&mut spec.triggers, &kept_writable).await?;
        check_chain(task, &spec.triggers, &self.deps.store.list().await?)?;
        Ok(self.deps.store.save(task, spec).await?)
    }
}

/// When `record`'s triggers next fire: as recorded, or computed now when nothing is
/// recorded yet; `None` while it is disabled.
fn reported_next_fire(record: &TaskRecord) -> Option<DateTime<Utc>> {
    if !record.spec.enabled {
        return None;
    }
    record
        .next_fire
        .or_else(|| next_fire(&record.spec.triggers, &Local::now()))
}
