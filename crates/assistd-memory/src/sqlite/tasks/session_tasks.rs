//! The tasks of the [`TaskStore`] that belong to a session: one-off tasks queued as they
//! are saved, and the runs whose results that session's agent is handed.

use rusqlite::Row;

use assistd_ipc::{TaskId, TaskRunId, TaskSpec, TaskTrigger};

use crate::{OneOffTask, Result, SessionId, SessionTaskRun, TaskRecord};

use super::{
    TaskStore, author_code, decodable_rows, insert_queued_run, mode_code, now_millis, run_state_at,
    run_updated, to_json, validated_text_at,
};

impl TaskStore {
    /// Save `task` and queue its one run, last in the queue. Errors when its session is
    /// not saved.
    pub async fn queue_one_off(&self, task: OneOffTask) -> Result<(TaskRecord, TaskRunId)> {
        let now = now_millis();
        self.handle
            .write("task queue_one_off", move |tx| {
                let id = tx.query_row(
                    "INSERT INTO tasks (name, prompt, triggers, enabled, mode, allowed_hosts,
                                        allowed_apps, created_at, updated_at, created_by,
                                        session_id, one_off)
                     VALUES (?1, ?2, '[]', 1, ?3, ?4, ?5, ?6, ?6, ?7,
                             (SELECT id FROM sessions WHERE uuid = ?8), 1)
                     RETURNING id",
                    rusqlite::params![
                        task.name.as_str(),
                        task.prompt.as_str(),
                        mode_code(task.mode),
                        to_json(&task.allowed_hosts)?,
                        to_json(&task.allowed_apps)?,
                        now,
                        author_code(task.created_by),
                        task.session,
                    ],
                    |row| row.get(0).map(TaskId),
                )?;
                let run = insert_queued_run(tx, id, &TaskTrigger::Manual, task.read_host, now)?;
                Ok((one_off_record(id, task), run))
            })
            .await
    }

    /// The runs of the tasks of session `session` that are still kept, oldest first,
    /// leaving out any whose stored row no longer decodes.
    pub async fn session_runs(&self, session: SessionId) -> Result<Vec<SessionTaskRun>> {
        self.handle
            .read("task session_runs", move |c| {
                let mut stmt = c.prepare_cached(
                    "SELECT r.id, t.id, t.name, r.state, r.suspend_reason, r.failure, r.reply,
                            (SELECT uuid FROM sessions s WHERE s.task_run_id = r.id),
                            r.read_host, r.handed_at IS NOT NULL
                     FROM tasks t JOIN task_runs r ON r.task_id = t.id
                     WHERE t.session_id = (SELECT id FROM sessions WHERE uuid = ?1)
                     ORDER BY r.id",
                )?;
                decodable_rows(stmt.query([session])?, "task_runs", session_task_run)
            })
            .await
    }

    /// Record that the result of run `run` was handed to the agent of its task's session;
    /// [`MemoryError::TaskRunNotFound`](crate::MemoryError::TaskRunNotFound) when there is
    /// no such run.
    pub async fn mark_run_handed(&self, run: TaskRunId) -> Result<()> {
        let now = now_millis();
        let updated = self
            .handle
            .write("task mark_run_handed", move |tx| {
                tx.execute(
                    "UPDATE task_runs SET handed_at = COALESCE(handed_at, ?2) WHERE id = ?1",
                    rusqlite::params![run.0, now],
                )
            })
            .await?;
        run_updated(updated, run)
    }
}

/// The record of `task` as just inserted with id `id`.
fn one_off_record(id: TaskId, task: OneOffTask) -> TaskRecord {
    TaskRecord {
        id,
        spec: TaskSpec {
            name: task.name,
            prompt: task.prompt,
            triggers: Vec::new(),
            enabled: true,
            mode: task.mode,
            allowed_hosts: task.allowed_hosts,
            allowed_apps: task.allowed_apps,
            announce: false,
            kept_runs: None,
            handoff: None,
        },
        next_fire: None,
        created_by: task.created_by,
        session: Some(task.session),
        one_off: true,
    }
}

fn session_task_run(row: &Row<'_>) -> rusqlite::Result<SessionTaskRun> {
    Ok(SessionTaskRun {
        run: TaskRunId(row.get(0)?),
        task: TaskId(row.get(1)?),
        name: validated_text_at(row, 2)?,
        state: run_state_at(row, 3)?,
        reply: row.get(6)?,
        transcript: row.get(7)?,
        read_host: row.get(8)?,
        handed: row.get(9)?,
    })
}

#[cfg(test)]
mod tests {
    use assistd_ipc::{PermissionMode, TaskRunState};

    use super::*;
    use crate::{
        MemoryError, SqliteHandle, SqliteTranscriptStore, TaskAuthor, TaskRunEnd, TranscriptStore,
        WaitingRun,
    };

    fn one_off_from(session: SessionId, name: &str) -> OneOffTask {
        OneOffTask {
            name: name.to_string().try_into().unwrap(),
            prompt: "compare the three drafts".to_string().try_into().unwrap(),
            mode: PermissionMode::AcceptEdits,
            allowed_hosts: vec!["example.org".to_string().try_into().unwrap()],
            allowed_apps: vec!["firefox".to_string().try_into().unwrap()],
            created_by: TaskAuthor::Agent,
            session,
            read_host: false,
        }
    }

    #[tokio::test]
    async fn a_one_off_task_is_unlisted_runs_once_and_goes_only_after_its_result_is_handed_over() {
        let temp = tempfile::tempdir().unwrap();
        let handle = SqliteHandle::open(&temp.path().join("memory.db"))
            .await
            .unwrap();
        let tasks = TaskStore::new(handle.clone());
        let transcripts = SqliteTranscriptStore::new(handle);
        let session = SessionId::new();
        transcripts.begin_active_session(session).await.unwrap();

        let (answered_task, answered) = tasks
            .queue_one_off(one_off_from(session, "drafts"))
            .await
            .unwrap();
        let (_, failed) = tasks
            .queue_one_off(one_off_from(session, "drafts"))
            .await
            .unwrap();
        let (waiting_task, waiting) = tasks
            .queue_one_off(one_off_from(session, "sources"))
            .await
            .unwrap();
        assert_eq!(tasks.list().await.unwrap(), []);
        assert_eq!(tasks.get(answered_task.id).await.unwrap(), answered_task);
        assert!(matches!(
            tasks
                .save(Some(answered_task.id), answered_task.spec.clone())
                .await,
            Err(MemoryError::TaskNotFound(_))
        ));

        let reply = "the second draft".to_string();
        tasks
            .finish_run(answered, TaskRunEnd::Succeeded { reply })
            .await
            .unwrap();
        tasks.set_run_read_host(answered).await.unwrap();
        let reason = "the model server stopped".to_string();
        tasks
            .finish_run(failed, TaskRunEnd::Failed { reason })
            .await
            .unwrap();
        let recovered = tasks.recover_queue("daemon stopped".into()).await.unwrap();
        let still_queued = WaitingRun {
            run: waiting,
            task: waiting_task.id,
        };
        assert_eq!(recovered.waiting, [still_queued]);
        let unspared = SessionId::new();
        assert_eq!(tasks.prune_runs(1, unspared).await.unwrap().runs, 0);

        tasks.mark_run_handed(answered).await.unwrap();
        assert_eq!(tasks.prune_runs(1, unspared).await.unwrap().runs, 1);
        assert!(matches!(
            tasks.get(answered_task.id).await,
            Err(MemoryError::TaskNotFound(_))
        ));
        let kept: Vec<_> = tasks
            .session_runs(session)
            .await
            .unwrap()
            .into_iter()
            .map(|run| (run.run, run.state, run.handed))
            .collect();
        let failure = TaskRunState::Failed {
            reason: "the model server stopped".into(),
        };
        assert_eq!(
            kept,
            [
                (failed, failure, false),
                (waiting, TaskRunState::Queued, false)
            ]
        );
    }
}
