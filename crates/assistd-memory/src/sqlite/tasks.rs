//! The [`TaskStore`] over the `tasks` and `task_runs` tables.

use std::collections::HashMap;
use std::path::PathBuf;

use chrono::{DateTime, Utc};
use rusqlite::types::Type;
use rusqlite::{ErrorCode, OptionalExtension, Row, Transaction};
use serde::Serialize;
use serde::de::DeserializeOwned;

use assistd_ipc::{
    Handoff, KeptRuns, PermissionMode, SuspendReason, TaskId, TaskRunId, TaskRunRecord,
    TaskRunState, TaskSpec, TaskTrigger,
};

use crate::{
    BranchId, MemoryError, PrunedRuns, RecoveredQueue, Result, RunStart, SessionId, TaskAuthor,
    TaskRecord, TaskRunEnd, UndecodableTask, WaitingRun,
};

use super::connection::{Erasing, SqliteHandle};
use super::rows::decodable_rows;
use super::timestamp::{now_millis, optional_timestamp_at, timestamp_at};
use super::transcripts::session_answer_files;

mod session_tasks;

const TASK_COLUMNS: &str = "id, name, prompt, triggers, enabled, mode, allowed_hosts, announce, \
     next_fire_at, kept_runs, agent, agent_inputs, created_by, \
     (SELECT uuid FROM sessions s WHERE s.id = tasks.session_id), one_off, \
     allowed_apps";

const RUN_RECORD_COLUMNS: &str = "id, trigger, state, suspend_reason, failure, queued_at, \
     started_at, ended_at, reply, \
     (SELECT uuid FROM sessions s WHERE s.task_run_id = task_runs.id)";

const AUTHOR_USER: i64 = 0;
const AUTHOR_AGENT: i64 = 1;

const MODE_MANUAL: i64 = 0;
const MODE_ACCEPT_EDITS: i64 = 1;
const MODE_AUTO: i64 = 2;

const RUN_QUEUED: i64 = 0;
const RUN_RUNNING: i64 = 1;
const RUN_SUSPENDED: i64 = 2;
const RUN_NEEDS_INPUT: i64 = 3;
const RUN_SUCCEEDED: i64 = 4;
const RUN_FAILED: i64 = 5;
const RUN_CANCELLED: i64 = 6;

/// Persistent saved tasks and their runs.
#[derive(Debug, Clone)]
pub struct TaskStore {
    handle: SqliteHandle,
}

impl TaskStore {
    /// Store over the shared database handle.
    pub fn new(handle: SqliteHandle) -> Self {
        Self { handle }
    }

    /// Every task but the one-off ones, sorted by name; one whose stored row no longer
    /// decodes is left out.
    pub async fn list(&self) -> Result<Vec<TaskRecord>> {
        self.handle
            .read("task list", |c| {
                let mut stmt = c.prepare_cached(&format!(
                    "SELECT {TASK_COLUMNS} FROM tasks WHERE one_off = 0 ORDER BY name"
                ))?;
                decodable_rows(stmt.query([])?, "tasks", task_record)
            })
            .await
    }

    /// The tasks [`Self::list`] leaves out, sorted by stored name.
    pub async fn undecodable(&self) -> Result<Vec<UndecodableTask>> {
        self.handle
            .read("task undecodable", |c| {
                c.prepare_cached(&format!(
                    "SELECT {TASK_COLUMNS} FROM tasks WHERE one_off = 0 ORDER BY name"
                ))?
                .query_map([], undecodable_task)?
                .filter_map(Result::transpose)
                .collect()
            })
            .await
    }

    /// The task with `id`; [`MemoryError::TaskNotFound`] when there is none.
    pub async fn get(&self, id: TaskId) -> Result<TaskRecord> {
        self.handle
            .read("task get", move |c| {
                c.query_row(
                    &format!("SELECT {TASK_COLUMNS} FROM tasks WHERE id = ?1"),
                    [id.0],
                    task_record,
                )
                .optional()
            })
            .await?
            .ok_or(MemoryError::TaskNotFound(id))
    }

    /// Insert `spec` as a new task, or replace task `id` with it. Fails with
    /// [`MemoryError::TaskNameTaken`], or with [`MemoryError::TaskNotFound`] when `id` is
    /// no task or a one-off one.
    pub async fn save(&self, id: Option<TaskId>, spec: TaskSpec) -> Result<TaskRecord> {
        let name = spec.name.to_string();
        let now = now_millis();
        self.handle
            .try_write(move |tx| match id {
                None => insert_task(tx, spec, now),
                Some(id) => replace_task(tx, id, spec, now),
            })
            .await
            .map_err(|error| task_save_error(error, id, name))
    }

    /// Remove task `id`, its runs and their transcript sessions, sparing the active session,
    /// and truncate the WAL so they leave no trace; returns the saved relay answers the deleted
    /// sessions named, for the caller to delete. [`MemoryError::TaskNotFound`] when there is none.
    pub async fn delete(&self, id: TaskId) -> Result<Vec<PathBuf>> {
        self.handle
            .write_erasing("task delete", move |tx| {
                let released_answer_files = delete_run_sessions(tx, id)?;
                let deleted = tx.execute("DELETE FROM tasks WHERE id = ?1", [id.0])?;
                Ok(Erasing {
                    value: (deleted > 0).then_some(released_answer_files),
                    erased: deleted > 0,
                })
            })
            .await?
            .ok_or(MemoryError::TaskNotFound(id))
    }

    /// Set whether task `id`'s triggers fire; [`MemoryError::TaskNotFound`] when it is no
    /// task or a one-off one.
    pub async fn set_enabled(&self, id: TaskId, enabled: bool) -> Result<TaskRecord> {
        let now = now_millis();
        self.handle
            .try_write(move |tx| {
                tx.query_row(
                    &format!(
                        "UPDATE tasks SET enabled = ?2, next_fire_at = NULL, \
                         updated_at = MAX(?3, created_at) WHERE id = ?1 AND one_off = 0 \
                         RETURNING {TASK_COLUMNS}"
                    ),
                    rusqlite::params![id.0, enabled, now],
                    task_record,
                )
            })
            .await
            .map_err(MemoryError::sqlite_or_missing(
                "task set_enabled",
                MemoryError::TaskNotFound(id),
            ))
    }

    /// Record `next_fire` as when task `id`'s triggers next fire;
    /// [`MemoryError::TaskNotFound`] when there is none.
    pub async fn set_next_fire(&self, id: TaskId, next_fire: Option<DateTime<Utc>>) -> Result<()> {
        let updated = self
            .handle
            .write("task set_next_fire", move |tx| {
                update_next_fire(tx, id, next_fire)
            })
            .await?;
        if updated == 0 {
            return Err(MemoryError::TaskNotFound(id));
        }
        Ok(())
    }

    /// In one write, record `next_fire` for task `task` and queue a run of it that
    /// `trigger` started, unless one is already unfinished; returns the queued run.
    /// [`MemoryError::TaskNotFound`] when there is no such task.
    pub async fn fire(
        &self,
        task: TaskId,
        trigger: TaskTrigger,
        next_fire: Option<DateTime<Utc>>,
    ) -> Result<Option<TaskRunId>> {
        let now = now_millis();
        self.handle
            .try_write(move |tx| {
                if update_next_fire(tx, task, next_fire)? == 0 {
                    return Err(rusqlite::Error::QueryReturnedNoRows);
                }
                queue_coalesced(tx, task, &trigger, now)
            })
            .await
            .map_err(MemoryError::sqlite_or_missing(
                "task fire",
                MemoryError::TaskNotFound(task),
            ))
    }

    /// Queue a run of task `task` that `trigger` started, last in the queue, unless one is
    /// already unfinished; returns the queued run. [`MemoryError::TaskNotFound`] when there
    /// is no such task.
    pub async fn queue_unless_unfinished(
        &self,
        task: TaskId,
        trigger: TaskTrigger,
    ) -> Result<Option<TaskRunId>> {
        let now = now_millis();
        self.handle
            .try_write(move |tx| queue_coalesced(tx, task, &trigger, now))
            .await
            .map_err(missing_task_or("task queue_unless_unfinished", task))
    }

    /// Record a queued run of task `task` that `trigger` started, last in the queue;
    /// [`MemoryError::TaskNotFound`] when there is no such task.
    pub async fn queue_run(&self, task: TaskId, trigger: TaskTrigger) -> Result<TaskRunId> {
        let now = now_millis();
        self.handle
            .try_write(move |tx| insert_queued_run(tx, task, &trigger, false, now))
            .await
            .map_err(missing_task_or("task queue_run", task))
    }

    /// How run `run` began; [`MemoryError::TaskRunNotFound`] when there is none.
    pub async fn run_start(&self, run: TaskRunId) -> Result<RunStart> {
        self.handle
            .read("task run_start", move |c| {
                c.query_row(
                    "SELECT trigger, read_host FROM task_runs WHERE id = ?1",
                    [run.0],
                    |row| {
                        Ok(RunStart {
                            trigger: json_at(row, 0)?,
                            read_host: row.get(1)?,
                        })
                    },
                )
                .optional()
            })
            .await?
            .ok_or(MemoryError::TaskRunNotFound(run))
    }

    /// Record that run `run` read this machine; [`MemoryError::TaskRunNotFound`] when
    /// there is none.
    pub async fn set_run_read_host(&self, run: TaskRunId) -> Result<()> {
        let updated = self
            .handle
            .write("task set_run_read_host", move |tx| {
                tx.execute("UPDATE task_runs SET read_host = 1 WHERE id = ?1", [run.0])
            })
            .await?;
        run_updated(updated, run)
    }

    /// The transcript session run `run` started in and its current branch; `None` for a
    /// run that has not started.
    pub async fn run_session(&self, run: TaskRunId) -> Result<Option<(SessionId, BranchId)>> {
        self.handle
            .read("task run_session", move |c| {
                c.query_row(
                    "SELECT uuid, current_branch_id FROM sessions
                     WHERE task_run_id = ?1 AND current_branch_id IS NOT NULL",
                    [run.0],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()
            })
            .await
    }

    /// Mark waiting run `run` as running in transcript session `session`;
    /// [`MemoryError::TaskRunNotFound`] unless it is queued or suspended.
    pub async fn start_run(&self, run: TaskRunId, session: SessionId) -> Result<()> {
        let now = now_millis();
        let updated = self
            .handle
            .write("task start_run", move |tx| {
                let started = tx.execute(
                    "UPDATE task_runs
                     SET state = ?2, suspend_reason = NULL, started_at = MAX(?3, queued_at)
                     WHERE id = ?1 AND state IN (?4, ?5)",
                    rusqlite::params![run.0, RUN_RUNNING, now, RUN_QUEUED, RUN_SUSPENDED],
                )?;
                if started > 0 {
                    tx.execute(
                        "UPDATE sessions SET task_run_id = ?1 WHERE uuid = ?2",
                        rusqlite::params![run.0, session],
                    )?;
                }
                Ok(started)
            })
            .await?;
        run_updated(updated, run)
    }

    /// Mark running run `run` as awaiting input, or awaiting run `run` as running again when
    /// `needs_input` is false; [`MemoryError::TaskRunNotFound`] unless it was in the other state.
    pub async fn set_run_needs_input(&self, run: TaskRunId, needs_input: bool) -> Result<()> {
        let (from, to) = if needs_input {
            (RUN_RUNNING, RUN_NEEDS_INPUT)
        } else {
            (RUN_NEEDS_INPUT, RUN_RUNNING)
        };
        let updated = self
            .handle
            .write("task set_run_needs_input", move |tx| {
                tx.execute(
                    "UPDATE task_runs SET state = ?3 WHERE id = ?1 AND state = ?2",
                    rusqlite::params![run.0, from, to],
                )
            })
            .await?;
        run_updated(updated, run)
    }

    /// Mark waiting run `run` as suspended for `reason`, or as queued again when `None`;
    /// [`MemoryError::TaskRunNotFound`] unless it is queued or suspended.
    pub async fn set_run_waiting(
        &self,
        run: TaskRunId,
        reason: Option<SuspendReason>,
    ) -> Result<()> {
        let (state, reason_code) = match reason {
            Some(reason) => (RUN_SUSPENDED, Some(suspend_reason_code(reason))),
            None => (RUN_QUEUED, None),
        };
        let updated = self
            .handle
            .write("task set_run_waiting", move |tx| {
                tx.execute(
                    "UPDATE task_runs SET state = ?2, suspend_reason = ?3
                     WHERE id = ?1 AND state IN (?4, ?5) AND started_at IS NULL",
                    rusqlite::params![run.0, state, reason_code, RUN_QUEUED, RUN_SUSPENDED],
                )
            })
            .await?;
        run_updated(updated, run)
    }

    /// Place the waiting runs in `order` in the queue in that order.
    pub async fn reorder_queue(&self, order: Vec<TaskRunId>) -> Result<()> {
        self.handle
            .write("task reorder_queue", move |tx| {
                let mut stmt = tx.prepare_cached(
                    "UPDATE task_runs SET queue_pos = ?2 WHERE id = ?1 AND state IN (?3, ?4)",
                )?;
                for (pos, run) in (0_i64..).zip(&order) {
                    stmt.execute(rusqlite::params![run.0, pos, RUN_QUEUED, RUN_SUSPENDED])?;
                }
                Ok(())
            })
            .await
    }

    /// Record whether the task queue is paused.
    pub async fn set_queue_paused(&self, paused: bool) -> Result<()> {
        self.handle
            .write("task set_queue_paused", move |tx| {
                tx.execute(
                    "INSERT INTO task_queue (id, paused) VALUES (0, ?1)
                     ON CONFLICT (id) DO UPDATE SET paused = excluded.paused",
                    [paused],
                )
            })
            .await
            .map(drop)
    }

    /// Queue again, first, every run a restart cut off for the first time, fail with
    /// `reason` those one had cut off before, requeue every suspended run, and return the
    /// queue as it was left.
    pub async fn recover_queue(&self, reason: String) -> Result<RecoveredQueue> {
        let now = now_millis();
        self.handle
            .write("task recover_queue", move |tx| {
                fail_interrupted_runs(tx, &reason, now)?;
                requeue_interrupted_runs(tx)?;
                tx.execute(
                    "UPDATE task_runs SET state = ?1, suspend_reason = NULL WHERE state = ?2",
                    rusqlite::params![RUN_QUEUED, RUN_SUSPENDED],
                )?;
                Ok(RecoveredQueue {
                    waiting: waiting_runs(tx)?,
                    paused: tx
                        .query_row("SELECT paused FROM task_queue WHERE id = 0", [], |r| {
                            r.get(0)
                        })
                        .optional()?
                        .unwrap_or(false),
                })
            })
            .await
    }

    /// Record how unfinished run `run` ended; [`MemoryError::TaskRunNotFound`] when it has
    /// already finished or does not exist.
    pub async fn finish_run(&self, run: TaskRunId, end: TaskRunEnd) -> Result<()> {
        let now = now_millis();
        let (state, failure, reply) = match end {
            TaskRunEnd::Succeeded { reply } => (RUN_SUCCEEDED, None, Some(reply)),
            TaskRunEnd::Failed { reason } => (RUN_FAILED, Some(reason), None),
            TaskRunEnd::Cancelled => (RUN_CANCELLED, None, None),
        };
        let updated = self
            .handle
            .write("task finish_run", move |tx| {
                tx.execute(
                    "UPDATE task_runs
                     SET state = ?2, suspend_reason = NULL, failure = ?3, reply = ?4,
                         ended_at = MAX(?5, queued_at)
                     WHERE id = ?1 AND state NOT IN (?6, ?7, ?8)",
                    rusqlite::params![
                        run.0,
                        state,
                        failure,
                        reply,
                        now,
                        RUN_SUCCEEDED,
                        RUN_FAILED,
                        RUN_CANCELLED,
                    ],
                )
            })
            .await?;
        run_updated(updated, run)
    }

    /// How each task's latest finished run ended, for every task with one.
    pub async fn last_finished_runs(&self) -> Result<HashMap<TaskId, TaskRunState>> {
        self.handle
            .read("task last_finished_runs", |c| {
                c.prepare_cached(
                    "SELECT task_id, state, suspend_reason, failure FROM task_runs
                     WHERE id IN (SELECT MAX(id) FROM task_runs
                                  WHERE state IN (?1, ?2, ?3) GROUP BY task_id)",
                )?
                .query_map([RUN_SUCCEEDED, RUN_FAILED, RUN_CANCELLED], |row| {
                    Ok((TaskId(row.get(0)?), run_state_at(row, 1)?))
                })?
                .collect()
            })
            .await
    }

    /// Task `task`'s latest `limit` runs, newest first, leaving out any whose stored row no
    /// longer decodes; [`MemoryError::TaskNotFound`] when there is no such task.
    pub async fn runs(&self, task: TaskId, limit: u32) -> Result<Vec<TaskRunRecord>> {
        self.handle
            .read("task runs", move |c| {
                let exists = c
                    .query_row("SELECT 1 FROM tasks WHERE id = ?1", [task.0], |_| Ok(()))
                    .optional()?;
                if exists.is_none() {
                    return Ok(None);
                }
                let mut stmt = c.prepare_cached(&format!(
                    "SELECT {RUN_RECORD_COLUMNS} FROM task_runs WHERE task_id = ?1
                     ORDER BY id DESC LIMIT ?2"
                ))?;
                let rows = stmt.query(rusqlite::params![task.0, limit])?;
                decodable_rows(rows, "task_runs", run_record).map(Some)
            })
            .await?
            .ok_or(MemoryError::TaskNotFound(task))
    }

    /// Delete the finished runs each task keeps too many of, `default_keep` when it names no
    /// number, with their sessions, and each one-off task left with no run; a run whose session
    /// is `spare` or whose result is still owed stays. Truncates the WAL to leave no trace.
    pub async fn prune_runs(&self, default_keep: u32, spare: SessionId) -> Result<PrunedRuns> {
        self.handle
            .write_erasing("task prune_runs", move |tx| {
                let pruned = delete_runs_beyond(tx, default_keep, spare)?;
                Ok(Erasing {
                    erased: pruned.runs > 0,
                    value: pruned,
                })
            })
            .await
    }
}

/// Delete the sessions of task `task`'s runs, except the active session, returning the
/// answer files their sub-agent runs named.
fn delete_run_sessions(tx: &Transaction<'_>, task: TaskId) -> rusqlite::Result<Vec<PathBuf>> {
    let sessions: Vec<SessionId> = tx
        .prepare_cached(
            "SELECT s.uuid FROM sessions s JOIN task_runs r ON r.id = s.task_run_id
             WHERE r.task_id = ?1 AND s.id NOT IN (SELECT session_id FROM active_session)",
        )?
        .query_map([task.0], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    let mut released_answer_files = Vec::new();
    for session in sessions {
        released_answer_files.extend(session_answer_files(tx, session)?);
        tx.execute("DELETE FROM sessions WHERE uuid = ?1", [session])?;
    }
    Ok(released_answer_files)
}

/// Delete the finished runs [`runs_beyond`] lists, with their sessions, then each one-off
/// task left with no run.
fn delete_runs_beyond(
    tx: &Transaction<'_>,
    default_keep: u32,
    spare: SessionId,
) -> rusqlite::Result<PrunedRuns> {
    let mut pruned = PrunedRuns::default();
    for (run, session) in runs_beyond(tx, default_keep, spare)? {
        if let Some(session) = session {
            pruned
                .released_answer_files
                .extend(session_answer_files(tx, session)?);
            tx.execute("DELETE FROM sessions WHERE uuid = ?1", [session])?;
        }
        tx.execute("DELETE FROM task_runs WHERE id = ?1", [run.0])?;
        pruned.runs += 1;
    }
    tx.execute(
        "DELETE FROM tasks WHERE one_off = 1
           AND NOT EXISTS (SELECT 1 FROM task_runs r WHERE r.task_id = tasks.id)",
        [],
    )?;
    Ok(pruned)
}

/// Each task's finished runs beyond those it keeps, `default_keep` when it names none, with
/// their sessions; the one-off tasks' runs are counted together, as one task's would be.
/// Left out are a run whose session is `spare` and one not yet handed to its task's session.
fn runs_beyond(
    tx: &Transaction<'_>,
    default_keep: u32,
    spare: SessionId,
) -> rusqlite::Result<Vec<(TaskRunId, Option<SessionId>)>> {
    let mut select = tx.prepare_cached(
        "SELECT r.id, r.session_uuid
         FROM (SELECT x.id, COALESCE(t.kept_runs, ?4) AS kept,
                      t.session_id IS NOT NULL AND x.handed_at IS NULL AS owed,
                      (SELECT uuid FROM sessions s WHERE s.task_run_id = x.id) AS session_uuid,
                      ROW_NUMBER() OVER (
                          PARTITION BY CASE WHEN t.one_off = 0 THEN t.id END ORDER BY x.id DESC
                      ) AS newest
               FROM task_runs x JOIN tasks t ON t.id = x.task_id
               WHERE x.state IN (?1, ?2, ?3)) r
         WHERE r.newest > r.kept AND r.session_uuid IS NOT ?5 AND NOT r.owed",
    )?;
    select
        .query_map(
            rusqlite::params![
                RUN_SUCCEEDED,
                RUN_FAILED,
                RUN_CANCELLED,
                default_keep,
                spare
            ],
            |r| Ok((TaskRunId(r.get(0)?), r.get(1)?)),
        )?
        .collect()
}

/// A `task_runs` row selected as [`RUN_RECORD_COLUMNS`].
fn run_record(row: &Row<'_>) -> rusqlite::Result<TaskRunRecord> {
    Ok(TaskRunRecord {
        run: TaskRunId(row.get(0)?),
        trigger: json_at(row, 1)?,
        state: run_state_at(row, 2)?,
        queued_at: timestamp_at(row, 5)?,
        started_at: optional_timestamp_at(row, 6)?,
        ended_at: optional_timestamp_at(row, 7)?,
        reply: row.get(8)?,
        session_id: row.get(9)?,
    })
}

/// The run state stored in columns `idx` (state code), `idx + 1` (suspend reason) and
/// `idx + 2` (failure) of `row`.
pub(super) fn run_state_at(row: &Row<'_>, idx: usize) -> rusqlite::Result<TaskRunState> {
    let code: i64 = row.get(idx)?;
    let out_of_range = || {
        rusqlite::Error::FromSqlConversionFailure(
            idx,
            Type::Integer,
            Box::new(rusqlite::types::FromSqlError::OutOfRange(code)),
        )
    };
    Ok(match code {
        RUN_QUEUED => TaskRunState::Queued,
        RUN_RUNNING => TaskRunState::Running,
        RUN_SUSPENDED => TaskRunState::Suspended {
            reason: match row.get::<_, i64>(idx + 1)? {
                0 => SuspendReason::UserInteraction,
                1 => SuspendReason::GpuBusy,
                _ => return Err(out_of_range()),
            },
        },
        RUN_NEEDS_INPUT => TaskRunState::NeedsInput,
        RUN_SUCCEEDED => TaskRunState::Succeeded,
        RUN_FAILED => TaskRunState::Failed {
            reason: row.get(idx + 2)?,
        },
        RUN_CANCELLED => TaskRunState::Cancelled,
        _ => return Err(out_of_range()),
    })
}

/// Record `next_fire` on task `task`; returns how many rows changed.
fn update_next_fire(
    c: &rusqlite::Connection,
    task: TaskId,
    next_fire: Option<DateTime<Utc>>,
) -> rusqlite::Result<usize> {
    c.execute(
        "UPDATE tasks SET next_fire_at = ?2 WHERE id = ?1",
        rusqlite::params![task.0, next_fire.map(|at| at.timestamp_millis())],
    )
}

/// Map a failed insert of a run of `task` to [`MemoryError::TaskNotFound`] when no such
/// task exists, else to the SQLite error of `op`.
fn missing_task_or(
    op: &'static str,
    task: TaskId,
) -> impl FnOnce(tokio_rusqlite::Error) -> MemoryError {
    move |error| match &error {
        tokio_rusqlite::Error::Error(rusqlite::Error::SqliteFailure(failure, _))
            if failure.extended_code == rusqlite::ffi::SQLITE_CONSTRAINT_FOREIGNKEY =>
        {
            MemoryError::TaskNotFound(task)
        }
        _ => MemoryError::sqlite(op)(error),
    }
}

/// Queue a run of `task` that `trigger` started unless one is unfinished.
fn queue_coalesced(
    tx: &Transaction<'_>,
    task: TaskId,
    trigger: &TaskTrigger,
    now: i64,
) -> rusqlite::Result<Option<TaskRunId>> {
    if has_unfinished_run(tx, task)? {
        return Ok(None);
    }
    insert_queued_run(tx, task, trigger, false, now).map(Some)
}

/// Queue a run of `task` that `trigger` started, last in the queue; `read_host` is whether
/// its prompt may hold what was read from this machine.
fn insert_queued_run(
    c: &rusqlite::Connection,
    task: TaskId,
    trigger: &TaskTrigger,
    read_host: bool,
    now: i64,
) -> rusqlite::Result<TaskRunId> {
    c.query_row(
        "INSERT INTO task_runs (task_id, trigger, state, queued_at, queue_pos, read_host)
         VALUES (?1, ?2, ?3, ?4, (SELECT COALESCE(MAX(queue_pos), -1) + 1 FROM task_runs), ?5)
         RETURNING id",
        rusqlite::params![task.0, to_json(trigger)?, RUN_QUEUED, now, read_host],
        |r| r.get(0).map(TaskRunId),
    )
}

/// Whether a run of `task` is queued, running, suspended or awaiting input.
fn has_unfinished_run(tx: &Transaction<'_>, task: TaskId) -> rusqlite::Result<bool> {
    tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM task_runs WHERE task_id = ?1 AND state IN (?2, ?3, ?4, ?5))",
        rusqlite::params![
            task.0,
            RUN_QUEUED,
            RUN_RUNNING,
            RUN_SUSPENDED,
            RUN_NEEDS_INPUT
        ],
        |r| r.get(0),
    )
}

/// The queued runs in queue order.
fn waiting_runs(tx: &Transaction<'_>) -> rusqlite::Result<Vec<WaitingRun>> {
    let mut stmt =
        tx.prepare("SELECT id, task_id FROM task_runs WHERE state = ?1 ORDER BY queue_pos, id")?;
    stmt.query_map([RUN_QUEUED], |r| {
        Ok(WaitingRun {
            run: TaskRunId(r.get(0)?),
            task: TaskId(r.get(1)?),
        })
    })?
    .collect()
}

/// Fail with `reason` every run that started, has not finished and was queued again
/// after an earlier restart.
fn fail_interrupted_runs(tx: &Transaction<'_>, reason: &str, now: i64) -> rusqlite::Result<()> {
    tx.execute(
        "UPDATE task_runs
         SET state = ?1, suspend_reason = NULL, failure = ?2, ended_at = MAX(?3, queued_at)
         WHERE restarted = 1
           AND (state IN (?4, ?5) OR (state = ?6 AND started_at IS NOT NULL))",
        rusqlite::params![
            RUN_FAILED,
            reason,
            now,
            RUN_RUNNING,
            RUN_NEEDS_INPUT,
            RUN_SUSPENDED
        ],
    )?;
    Ok(())
}

/// Queue again, ahead of the runs waiting, every run that started and has not finished,
/// marking each as restarted.
fn requeue_interrupted_runs(tx: &Transaction<'_>) -> rusqlite::Result<()> {
    tx.execute(
        "UPDATE task_runs
         SET state = ?1, suspend_reason = NULL, started_at = NULL, restarted = 1,
             queue_pos = (SELECT COALESCE(MIN(queue_pos), 0) - 1 FROM task_runs)
         WHERE restarted = 0
           AND (state IN (?2, ?3) OR (state = ?4 AND started_at IS NOT NULL))",
        rusqlite::params![RUN_QUEUED, RUN_RUNNING, RUN_NEEDS_INPUT, RUN_SUSPENDED],
    )?;
    Ok(())
}

fn suspend_reason_code(reason: SuspendReason) -> i64 {
    match reason {
        SuspendReason::UserInteraction => 0,
        SuspendReason::GpuBusy => 1,
    }
}

fn run_updated(updated: usize, run: TaskRunId) -> Result<()> {
    if updated == 0 {
        return Err(MemoryError::TaskRunNotFound(run));
    }
    Ok(())
}

fn insert_task(tx: &Transaction<'_>, spec: TaskSpec, now: i64) -> rusqlite::Result<TaskRecord> {
    let (agent, inputs) = handoff_columns(spec.handoff.as_ref())?;
    let id = tx.query_row(
        "INSERT INTO tasks (name, prompt, triggers, enabled, mode, allowed_hosts, announce,
                            kept_runs, agent, agent_inputs, created_at, updated_at,
                            allowed_apps)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?11, ?12)
         RETURNING id",
        rusqlite::params![
            spec.name.as_str(),
            spec.prompt.as_str(),
            to_json(&spec.triggers)?,
            spec.enabled,
            mode_code(spec.mode),
            to_json(&spec.allowed_hosts)?,
            spec.announce,
            spec.kept_runs.map(u32::from),
            agent,
            inputs,
            now,
            to_json(&spec.allowed_apps)?,
        ],
        |r| r.get(0),
    )?;
    Ok(TaskRecord {
        id: TaskId(id),
        spec,
        next_fire: None,
        created_by: TaskAuthor::User,
        session: None,
        one_off: false,
    })
}

/// Overwrite task `id` with `spec`; `QueryReturnedNoRows` when it is no task or a one-off
/// one.
fn replace_task(
    tx: &Transaction<'_>,
    id: TaskId,
    spec: TaskSpec,
    now: i64,
) -> rusqlite::Result<TaskRecord> {
    let (agent, inputs) = handoff_columns(spec.handoff.as_ref())?;
    let (created_by, session) = tx.query_row(
        "UPDATE tasks SET name = ?2, prompt = ?3, triggers = ?4, enabled = ?5, mode = ?6,
                          allowed_hosts = ?7, announce = ?8, kept_runs = ?9, agent = ?10,
                          agent_inputs = ?11, next_fire_at = NULL,
                          updated_at = MAX(?12, created_at),
                          allowed_apps = ?13
         WHERE id = ?1 AND one_off = 0
         RETURNING created_by, (SELECT uuid FROM sessions s WHERE s.id = tasks.session_id)",
        rusqlite::params![
            id.0,
            spec.name.as_str(),
            spec.prompt.as_str(),
            to_json(&spec.triggers)?,
            spec.enabled,
            mode_code(spec.mode),
            to_json(&spec.allowed_hosts)?,
            spec.announce,
            spec.kept_runs.map(u32::from),
            agent,
            inputs,
            now,
            to_json(&spec.allowed_apps)?,
        ],
        |row| Ok((author_at(row, 0)?, row.get(1)?)),
    )?;
    Ok(TaskRecord {
        id,
        spec,
        next_fire: None,
        created_by,
        session,
        one_off: false,
    })
}

/// Map a failed save of the task named `name` to its typed error.
fn task_save_error(error: tokio_rusqlite::Error, id: Option<TaskId>, name: String) -> MemoryError {
    match (&error, id) {
        (tokio_rusqlite::Error::Error(rusqlite::Error::QueryReturnedNoRows), Some(id)) => {
            MemoryError::TaskNotFound(id)
        }
        (tokio_rusqlite::Error::Error(rusqlite::Error::SqliteFailure(failure, _)), _)
            if failure.code == ErrorCode::ConstraintViolation
                && failure.extended_code == rusqlite::ffi::SQLITE_CONSTRAINT_UNIQUE =>
        {
            MemoryError::TaskNameTaken(name)
        }
        _ => MemoryError::sqlite("task save")(error),
    }
}

fn task_record(row: &Row<'_>) -> rusqlite::Result<TaskRecord> {
    Ok(TaskRecord {
        id: TaskId(row.get(0)?),
        spec: TaskSpec {
            name: validated_text_at(row, 1)?,
            prompt: validated_text_at(row, 2)?,
            triggers: json_at(row, 3)?,
            enabled: row.get(4)?,
            mode: mode_at(row, 5)?,
            allowed_hosts: json_at(row, 6)?,
            allowed_apps: json_at(row, 15)?,
            announce: row.get(7)?,
            kept_runs: kept_runs_at(row, 9)?,
            handoff: handoff_at(row, 10)?,
        },
        next_fire: optional_timestamp_at(row, 8)?,
        created_by: author_at(row, 12)?,
        session: row.get(13)?,
        one_off: row.get(14)?,
    })
}

/// A `tasks` row selected as [`TASK_COLUMNS`] with why it fails to decode; `None` when
/// it decodes.
fn undecodable_task(row: &Row<'_>) -> rusqlite::Result<Option<UndecodableTask>> {
    let Err(error) = task_record(row) else {
        return Ok(None);
    };
    Ok(Some(UndecodableTask {
        id: TaskId(row.get(0)?),
        name: row.get(1)?,
        reason: match error {
            rusqlite::Error::FromSqlConversionFailure(_, _, source) => source.to_string(),
            other => other.to_string(),
        },
    }))
}

fn author_code(author: TaskAuthor) -> i64 {
    match author {
        TaskAuthor::User => AUTHOR_USER,
        TaskAuthor::Agent => AUTHOR_AGENT,
    }
}

fn author_at(row: &Row<'_>, idx: usize) -> rusqlite::Result<TaskAuthor> {
    match row.get(idx)? {
        AUTHOR_USER => Ok(TaskAuthor::User),
        AUTHOR_AGENT => Ok(TaskAuthor::Agent),
        code => Err(rusqlite::Error::FromSqlConversionFailure(
            idx,
            Type::Integer,
            Box::new(rusqlite::types::FromSqlError::OutOfRange(code)),
        )),
    }
}

fn mode_code(mode: PermissionMode) -> i64 {
    match mode {
        PermissionMode::Manual => MODE_MANUAL,
        PermissionMode::AcceptEdits => MODE_ACCEPT_EDITS,
        PermissionMode::Auto => MODE_AUTO,
    }
}

fn mode_at(row: &Row<'_>, idx: usize) -> rusqlite::Result<PermissionMode> {
    match row.get(idx)? {
        MODE_MANUAL => Ok(PermissionMode::Manual),
        MODE_ACCEPT_EDITS => Ok(PermissionMode::AcceptEdits),
        MODE_AUTO => Ok(PermissionMode::Auto),
        code => Err(rusqlite::Error::FromSqlConversionFailure(
            idx,
            Type::Integer,
            Box::new(rusqlite::types::FromSqlError::OutOfRange(code)),
        )),
    }
}

/// The kept-runs count in column `idx`, checked as [`KeptRuns`]; `None` when `NULL`.
fn kept_runs_at(row: &Row<'_>, idx: usize) -> rusqlite::Result<Option<KeptRuns>> {
    row.get::<_, Option<u32>>(idx)?
        .map(|count| {
            KeptRuns::try_from(count).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(idx, Type::Integer, Box::new(e))
            })
        })
        .transpose()
}

/// The handoff in columns `idx` and `idx + 1`: its agent, `None` when `NULL`, and its inputs.
fn handoff_at(row: &Row<'_>, idx: usize) -> rusqlite::Result<Option<Handoff>> {
    let Some(agent) = row.get::<_, Option<String>>(idx)? else {
        return Ok(None);
    };
    Ok(Some(Handoff {
        agent,
        inputs: json_at(row, idx + 1)?,
    }))
}

/// The `agent` and `agent_inputs` columns that hold `handoff`.
fn handoff_columns(handoff: Option<&Handoff>) -> rusqlite::Result<(Option<&str>, String)> {
    let inputs = handoff.map_or(&[][..], |handoff| &handoff.inputs);
    Ok((
        handoff.map(|handoff| handoff.agent.as_str()),
        to_json(&inputs)?,
    ))
}

/// The text in column `idx`, checked by `T`'s own conversion.
fn validated_text_at<T>(row: &Row<'_>, idx: usize) -> rusqlite::Result<T>
where
    T: TryFrom<String>,
    T::Error: std::error::Error + Send + Sync + 'static,
{
    T::try_from(row.get(idx)?)
        .map_err(|e| rusqlite::Error::FromSqlConversionFailure(idx, Type::Text, Box::new(e)))
}

fn json_at<T: DeserializeOwned>(row: &Row<'_>, idx: usize) -> rusqlite::Result<T> {
    from_json(idx, &row.get::<_, String>(idx)?)
}

fn from_json<T: DeserializeOwned>(idx: usize, json: &str) -> rusqlite::Result<T> {
    serde_json::from_str(json)
        .map_err(|e| rusqlite::Error::FromSqlConversionFailure(idx, Type::Text, Box::new(e)))
}

fn to_json<T: Serialize>(value: &T) -> rusqlite::Result<String> {
    serde_json::to_string(value).map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use assistd_ipc::{PermissionMode, RelayStepEnd, SuspendReason, TaskRunSummary, TaskTrigger};

    use super::*;
    use crate::{
        AgentRunRecord, PersistedAgentRun, PersistedMessage, RunKind, RunMessage,
        SqliteTranscriptStore, ToolOutcome, ToolTrace, TranscriptStore,
    };

    /// The returned temp dir must outlive the store.
    async fn fresh() -> (TaskStore, tempfile::TempDir) {
        let temp = tempfile::tempdir().unwrap();
        let handle = SqliteHandle::open(&temp.path().join("memory.db"))
            .await
            .unwrap();
        (TaskStore::new(handle), temp)
    }

    fn sample_spec(name: &str, prompt: &str) -> TaskSpec {
        TaskSpec {
            name: name.to_string().try_into().unwrap(),
            prompt: prompt.to_string().try_into().unwrap(),
            triggers: Vec::new(),
            enabled: true,
            mode: PermissionMode::AcceptEdits,
            allowed_hosts: vec!["example.org".to_string().try_into().unwrap()],
            allowed_apps: vec!["firefox".to_string().try_into().unwrap()],
            announce: true,
            kept_runs: None,
            handoff: Some(Handoff {
                agent: "file_review".to_string(),
                inputs: vec!["~/notes".to_string()],
            }),
        }
    }

    #[tokio::test]
    async fn save_refuses_a_taken_name_and_an_unknown_id() {
        let (store, _temp) = fresh().await;
        store.save(None, sample_spec("digest", "a")).await.unwrap();
        let other = store.save(None, sample_spec("other", "b")).await.unwrap();

        assert!(matches!(
            store.save(None, sample_spec("digest", "c")).await,
            Err(MemoryError::TaskNameTaken(name)) if name == "digest"
        ));
        assert!(matches!(
            store.save(Some(other.id), sample_spec("digest", "b")).await,
            Err(MemoryError::TaskNameTaken(_))
        ));
        assert!(matches!(
            store.save(Some(TaskId(999)), sample_spec("new", "d")).await,
            Err(MemoryError::TaskNotFound(TaskId(999)))
        ));
    }

    #[tokio::test]
    async fn a_run_session_is_listed_with_its_outcome_and_never_made_active() {
        let temp = tempfile::tempdir().unwrap();
        let handle = SqliteHandle::open(&temp.path().join("memory.db"))
            .await
            .unwrap();
        let tasks = TaskStore::new(handle.clone());
        let transcripts = SqliteTranscriptStore::new(handle);
        let task = tasks.save(None, sample_spec("digest", "a")).await.unwrap();
        let user_session = SessionId::new();
        transcripts
            .begin_active_session(user_session)
            .await
            .unwrap();

        let run = tasks.queue_run(task.id, TaskTrigger::Manual).await.unwrap();
        let run_session = SessionId::new();
        transcripts
            .begin_session_with_main_branch(run_session)
            .await
            .unwrap();
        tasks.start_run(run, run_session).await.unwrap();
        tasks
            .finish_run(run, TaskRunEnd::Succeeded { reply: "ok".into() })
            .await
            .unwrap();

        assert!(matches!(
            tasks.finish_run(run, TaskRunEnd::Cancelled).await,
            Err(MemoryError::TaskRunNotFound(id)) if id == run
        ));
        let active = transcripts.active_session().await.unwrap().unwrap();
        assert_eq!(active.session_id, user_session);
        let tags: Vec<_> = transcripts
            .list_branches()
            .await
            .unwrap()
            .into_iter()
            .map(|branch| (branch.session_id, branch.task_run))
            .collect();
        assert!(tags.contains(&(user_session, None)));
        assert!(tags.contains(&(
            run_session,
            Some(TaskRunSummary {
                task: task.id,
                run,
                task_name: task.spec.name.clone(),
                state: TaskRunState::Succeeded,
            })
        )));
    }

    #[tokio::test]
    async fn queue_order_and_pause_survive_a_reopen_and_a_run_cut_off_is_queued_again_once() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("memory.db");
        let tasks = TaskStore::new(SqliteHandle::open(&path).await.unwrap());
        let task = tasks
            .save(None, sample_spec("digest", "a"))
            .await
            .unwrap()
            .id;
        let mut runs = Vec::new();
        for _ in 0..5 {
            runs.push(tasks.queue_run(task, TaskTrigger::Manual).await.unwrap());
        }
        let [running, first, second, third, cancelled] = runs[..] else {
            unreachable!()
        };
        let session = SessionId::new();
        tasks.start_run(running, session).await.unwrap();
        tasks
            .set_run_waiting(first, Some(SuspendReason::GpuBusy))
            .await
            .unwrap();
        tasks
            .reorder_queue(vec![third, first, second])
            .await
            .unwrap();
        tasks
            .finish_run(cancelled, TaskRunEnd::Cancelled)
            .await
            .unwrap();
        let late = tasks.queue_run(task, TaskTrigger::Manual).await.unwrap();
        tasks.set_queue_paused(true).await.unwrap();
        drop(tasks);

        let reopened = TaskStore::new(SqliteHandle::open(&path).await.unwrap());
        let recovered = reopened
            .recover_queue("daemon stopped".into())
            .await
            .unwrap();
        let waiting: Vec<_> = recovered
            .waiting
            .iter()
            .map(|waiting| waiting.run)
            .collect();
        assert_eq!(waiting, [running, third, first, second, late]);
        assert!(recovered.paused);
        reopened.start_run(running, session).await.unwrap();
        drop(reopened);

        let reopened = TaskStore::new(SqliteHandle::open(&path).await.unwrap());
        let recovered = reopened
            .recover_queue("daemon stopped".into())
            .await
            .unwrap();
        let waiting: Vec<_> = recovered
            .waiting
            .iter()
            .map(|waiting| waiting.run)
            .collect();
        assert_eq!(
            waiting,
            [third, first, second, late],
            "a run cut off a second time is failed"
        );
        assert!(matches!(
            reopened.finish_run(running, TaskRunEnd::Cancelled).await,
            Err(MemoryError::TaskRunNotFound(_))
        ));
        reopened.start_run(first, SessionId::new()).await.unwrap();
    }

    #[tokio::test]
    async fn a_fire_coalesces_into_an_unfinished_run_and_records_the_next_fire() {
        let (store, _temp) = fresh().await;
        let task = store
            .save(None, sample_spec("digest", "summarize example.org"))
            .await
            .unwrap()
            .id;
        let next = DateTime::from_timestamp(1_800_000_000, 0);

        let first = store.fire(task, TaskTrigger::Manual, next).await.unwrap();
        assert!(first.is_some());
        assert_eq!(store.get(task).await.unwrap().next_fire, next);
        let coalesced = store.fire(task, TaskTrigger::Manual, None).await.unwrap();
        assert_eq!(coalesced, None);
        assert_eq!(store.get(task).await.unwrap().next_fire, None);

        store
            .finish_run(first.unwrap(), TaskRunEnd::Cancelled)
            .await
            .unwrap();
        assert!(
            store
                .fire(task, TaskTrigger::Manual, next)
                .await
                .unwrap()
                .is_some()
        );
        store.set_enabled(task, true).await.unwrap();
        assert_eq!(store.get(task).await.unwrap().next_fire, None);
    }

    /// Run task `task` to success in a new session holding one relay answer saved to `answer`.
    async fn finished_run_with_relay(
        tasks: &TaskStore,
        transcripts: &SqliteTranscriptStore,
        task: TaskId,
        answer: &str,
    ) -> SessionId {
        let run = tasks.queue_run(task, TaskTrigger::Manual).await.unwrap();
        let session = SessionId::new();
        let branch = transcripts
            .begin_session_with_main_branch(session)
            .await
            .unwrap();
        tasks.start_run(run, session).await.unwrap();
        let turn = transcripts
            .begin_turn(branch, PersistedMessage::user("go"))
            .await
            .unwrap()
            .turn;
        let outcome = ToolOutcome {
            exit_code: 0,
            duration_ms: 1,
        };
        let step = PersistedAgentRun {
            kind: RunKind::Step,
            description: "look".into(),
            task: "look".into(),
            agent: "web_research".into(),
            after: Vec::new(),
            record: Some(AgentRunRecord {
                end: RelayStepEnd::Answered {
                    answer_file: PathBuf::from(answer),
                    reused: false,
                },
                duration_ms: 1,
                tokens: None,
                messages: vec![RunMessage {
                    message: PersistedMessage::user("look"),
                    created_at: DateTime::UNIX_EPOCH,
                    trace: ToolTrace::default(),
                }],
                summary: None,
                handed_on: None,
            }),
        };
        let result = PersistedMessage::tool_result("done", "c-1", "relay", outcome, true);
        transcripts
            .append_tool_result(
                branch,
                turn,
                result,
                ToolTrace {
                    agent_runs: vec![step],
                    ..ToolTrace::default()
                },
            )
            .await
            .unwrap();
        tasks
            .finish_run(run, TaskRunEnd::Succeeded { reply: "ok".into() })
            .await
            .unwrap();
        session
    }

    #[tokio::test]
    async fn deleting_a_task_deletes_its_run_sessions_except_the_active_one() {
        let temp = tempfile::tempdir().unwrap();
        let handle = SqliteHandle::open(&temp.path().join("memory.db"))
            .await
            .unwrap();
        let tasks = TaskStore::new(handle.clone());
        let transcripts = SqliteTranscriptStore::new(handle);
        let task = tasks
            .save(None, sample_spec("digest", "a"))
            .await
            .unwrap()
            .id;
        let other = tasks
            .save(None, sample_spec("other", "b"))
            .await
            .unwrap()
            .id;
        let user_session = SessionId::new();
        transcripts
            .begin_active_session(user_session)
            .await
            .unwrap();
        finished_run_with_relay(&tasks, &transcripts, task, "/r/1").await;
        let viewed = finished_run_with_relay(&tasks, &transcripts, task, "/r/2").await;
        let other_run = finished_run_with_relay(&tasks, &transcripts, other, "/o/1").await;
        let viewed_main = transcripts.current_branch(viewed).await.unwrap().unwrap();
        transcripts
            .activate_branch(viewed, viewed_main)
            .await
            .unwrap();

        let released = tasks.delete(task).await.unwrap();

        assert_eq!(released, [PathBuf::from("/r/1")]);
        let holds_run: HashMap<_, _> = transcripts
            .list_branches()
            .await
            .unwrap()
            .into_iter()
            .map(|branch| (branch.session_id, branch.task_run.is_some()))
            .collect();
        assert_eq!(
            holds_run,
            HashMap::from([(user_session, false), (viewed, false), (other_run, true)])
        );
        let active = transcripts.active_session().await.unwrap().unwrap();
        assert_eq!(active.session_id, viewed);
    }

    #[tokio::test]
    async fn prune_keeps_each_tasks_newest_finished_runs_and_the_spared_session() {
        let temp = tempfile::tempdir().unwrap();
        let handle = SqliteHandle::open(&temp.path().join("memory.db"))
            .await
            .unwrap();
        let tasks = TaskStore::new(handle.clone());
        let transcripts = SqliteTranscriptStore::new(handle.clone());
        let task = tasks
            .save(None, sample_spec("digest", "a"))
            .await
            .unwrap()
            .id;
        let mut sessions = Vec::new();
        for answer in ["/r/1", "/r/2", "/r/3", "/r/4"] {
            sessions.push(finished_run_with_relay(&tasks, &transcripts, task, answer).await);
        }
        tasks.queue_run(task, TaskTrigger::Manual).await.unwrap();
        let weekly_spec = TaskSpec {
            kept_runs: Some(KeptRuns::try_from(2).unwrap()),
            ..sample_spec("weekly", "b")
        };
        let weekly = tasks.save(None, weekly_spec.clone()).await.unwrap().id;
        assert_eq!(tasks.get(weekly).await.unwrap().spec, weekly_spec);
        for answer in ["/w/1", "/w/2", "/w/3"] {
            finished_run_with_relay(&tasks, &transcripts, weekly, answer).await;
        }

        let mut pruned = tasks.prune_runs(1, sessions[1]).await.unwrap();

        assert_eq!(pruned.runs, 3);
        pruned.released_answer_files.sort();
        assert_eq!(
            pruned.released_answer_files,
            [
                PathBuf::from("/r/1"),
                PathBuf::from("/r/3"),
                PathBuf::from("/w/1")
            ]
        );
        let kept: Vec<_> = tasks
            .runs(task, 10)
            .await
            .unwrap()
            .into_iter()
            .map(|record| record.session_id)
            .collect();
        assert_eq!(
            kept,
            [
                None,
                Some(sessions[3].to_string()),
                Some(sessions[1].to_string())
            ]
        );
        let mut remaining = transcripts.relay_answer_files().await.unwrap();
        remaining.sort();
        assert_eq!(
            remaining,
            ["/r/2", "/r/4", "/w/2", "/w/3"].map(PathBuf::from)
        );
        let counts: (i64, i64) = handle
            .read("count sessions and messages", |c| {
                c.query_row(
                    "SELECT (SELECT COUNT(*) FROM sessions), (SELECT COUNT(*) FROM messages)",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
            })
            .await
            .unwrap();
        assert_eq!(counts, (4, 12));
    }

    #[tokio::test]
    async fn rows_that_no_longer_decode_are_left_out_of_every_list() {
        let temp = tempfile::tempdir().unwrap();
        let handle = SqliteHandle::open(&temp.path().join("memory.db"))
            .await
            .unwrap();
        let tasks = TaskStore::new(handle.clone());
        let transcripts = SqliteTranscriptStore::new(handle.clone());
        let kept = tasks.save(None, sample_spec("digest", "a")).await.unwrap();
        let misnamed = tasks.save(None, sample_spec("other", "b")).await.unwrap();
        let stale_run = tasks.queue_run(kept.id, TaskTrigger::Manual).await.unwrap();
        let run = tasks.queue_run(kept.id, TaskTrigger::Manual).await.unwrap();
        let misnamed_run = tasks
            .queue_run(misnamed.id, TaskTrigger::Manual)
            .await
            .unwrap();
        let run_session = SessionId::new();
        transcripts
            .begin_session_with_main_branch(run_session)
            .await
            .unwrap();
        tasks.start_run(misnamed_run, run_session).await.unwrap();
        let user_session = SessionId::new();
        transcripts
            .begin_session_with_main_branch(user_session)
            .await
            .unwrap();

        handle
            .write("store values this build rejects", move |tx| {
                tx.execute("UPDATE tasks SET name = ' ' WHERE id = ?1", [misnamed.id.0])?;
                tx.execute(
                    "UPDATE task_runs SET trigger = '{\"kind\":\"renamed\"}' WHERE id = ?1",
                    [stale_run.0],
                )
            })
            .await
            .unwrap();

        assert_eq!(tasks.list().await.unwrap(), std::slice::from_ref(&kept));
        let runs: Vec<_> = tasks
            .runs(kept.id, 10)
            .await
            .unwrap()
            .into_iter()
            .map(|record| record.run)
            .collect();
        assert_eq!(runs, [run]);
        let sessions: Vec<_> = transcripts
            .list_branches()
            .await
            .unwrap()
            .into_iter()
            .map(|branch| branch.session_id)
            .collect();
        assert_eq!(sessions, [user_session]);

        let undecodable: Vec<_> = tasks
            .undecodable()
            .await
            .unwrap()
            .into_iter()
            .map(|task| (task.id, task.name))
            .collect();
        assert_eq!(undecodable, [(misnamed.id, " ".to_string())]);
        tasks.delete(misnamed.id).await.unwrap();
        assert!(tasks.undecodable().await.unwrap().is_empty());
    }
}
