//! Sub-agent runs in `agent_runs`, their histories in the `messages` rows that name
//! them, and their summaries in `agent_run_summaries`.

use std::collections::HashMap;
use std::ffi::OsString;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::PathBuf;

use rusqlite::types::{FromSqlError, Type};
use rusqlite::{Connection, Row, Transaction};

use assistd_ipc::{Access, RelayMap, RelayStepEnd, RelayVerdict};

use crate::{
    AgentRunRecord, BranchId, BranchSummary, MessageId, PersistedAgentRun, RunKind, RunMessage,
    SessionId, ToolTrace, TurnId,
};

use super::{
    MESSAGE_COLUMN_COUNT, MESSAGE_COLUMNS, MessageRow, insert_accesses, insert_message,
    stored_message, summary_at, timestamp_at,
};

const OUTCOME_ANSWERED: i64 = 0;
const OUTCOME_FAILED: i64 = 1;

const VERDICT_ACCEPT: i64 = 0;
const VERDICT_REVISE: i64 = 1;

/// Selects the id of every run stored with a message of branch `?1`, and 0 as not nested.
const RUNS_ON_BRANCH: &str = "SELECT r.id, 0
     FROM branch_messages bm JOIN agent_runs r ON r.message_id = bm.message_id
     WHERE bm.branch_id = ?1";

/// Selects the id of every run stored with a message of turn `?1` that no branch
/// references, and 0 as not nested.
const RUNS_OF_UNREFERENCED_MESSAGES: &str = "SELECT r.id, 0
     FROM messages m JOIN agent_runs r ON r.message_id = m.id
     WHERE m.turn_id = ?1 AND m.run_id IS NULL
       AND NOT EXISTS (SELECT 1 FROM branch_messages bm WHERE bm.message_id = m.id)";

/// The tool result a call's runs are stored with, and what their messages share with it.
#[derive(Clone, Copy)]
pub(super) struct RunOwner {
    pub(super) message: MessageId,
    pub(super) session_rowid: i64,
    pub(super) turn: TurnId,
}

/// The `agent_runs` columns that say how a run ended, `NULL` where it has none.
#[derive(Default)]
struct EndColumns<'a> {
    outcome: Option<i64>,
    failure: Option<&'a str>,
    answer_file: Option<&'a [u8]>,
    duration_ms: Option<u64>,
    tokens: Option<u32>,
}

impl<'a> EndColumns<'a> {
    fn of(record: Option<&'a AgentRunRecord>) -> Self {
        let Some(record) = record else {
            return Self::default();
        };
        let (outcome, failure, answer_file) = match &record.end {
            RelayStepEnd::Answered { answer_file } => (
                OUTCOME_ANSWERED,
                None,
                Some(answer_file.as_os_str().as_bytes()),
            ),
            RelayStepEnd::Failed { message } => (OUTCOME_FAILED, Some(message.as_str()), None),
        };
        Self {
            outcome: Some(outcome),
            failure,
            answer_file,
            duration_ms: Some(record.duration_ms),
            tokens: record.tokens,
        }
    }
}

/// The `agent_runs` columns that say what a run is in its plan, `NULL` for a plain step.
#[derive(Default)]
struct KindColumns<'a> {
    map_step: Option<u32>,
    map_over: Option<&'a str>,
    map_join: Option<&'a str>,
    checked_step: Option<u32>,
    verdict: Option<i64>,
}

impl<'a> KindColumns<'a> {
    fn of(kind: &'a RunKind) -> Self {
        match kind {
            RunKind::Step => Self::default(),
            RunKind::Map(map) => Self {
                map_over: Some(&map.over),
                map_join: Some(&map.join),
                ..Self::default()
            },
            RunKind::Part { of } => Self {
                map_step: Some(*of),
                ..Self::default()
            },
            RunKind::Check { of, verdict } => Self {
                checked_step: Some(*of),
                verdict: verdict.map(|verdict| match verdict {
                    RelayVerdict::Accept => VERDICT_ACCEPT,
                    RelayVerdict::Revise => VERDICT_REVISE,
                }),
                ..Self::default()
            },
        }
    }
}

/// The rows of the runs on a branch, before each run is given its history and each of
/// its messages the runs stored with it.
struct RunRows {
    /// The runs stored with each message, in plan order, each with its id.
    runs: HashMap<MessageId, Vec<(i64, PersistedAgentRun)>>,
    /// The messages that are no run's own, in id order.
    roots: Vec<MessageId>,
    histories: HashMap<i64, Vec<(MessageId, RunMessage)>>,
    summaries: HashMap<i64, BranchSummary>,
}

impl RunRows {
    /// The rows of the runs on `branch`, at every depth.
    fn on_branch(tx: &Transaction<'_>, branch: BranchId) -> rusqlite::Result<Self> {
        let mut rows = Self {
            runs: HashMap::new(),
            roots: Vec::new(),
            histories: run_histories(tx, branch)?,
            summaries: run_summaries(tx, branch)?,
        };
        let mut select = tx.prepare_cached(&format!(
            "{} SELECT r.message_id, r.id, r.task, r.agent, r.outcome, r.failure, r.duration_ms,
                       r.tokens, r.answer_file, r.description, r.after, t.nested,
                       r.map_step, r.map_over, r.map_join, r.checked_step, r.verdict
             FROM tree_runs t JOIN agent_runs r ON r.id = t.id
             ORDER BY r.message_id, r.step",
            tree_runs(RUNS_ON_BRANCH)
        ))?;
        let stored = select.query_map(rusqlite::params![branch], |row| {
            Ok((run_row(row)?, row.get::<_, bool>(11)?))
        })?;
        for row in stored {
            let ((message, run_id, run), nested) = row?;
            if !nested && rows.roots.last() != Some(&message) {
                rows.roots.push(message);
            }
            rows.runs.entry(message).or_default().push((run_id, run));
        }
        Ok(rows)
    }

    /// Take the runs stored with `message`, each with its history, and under each tool
    /// result of that history the runs stored with it.
    fn take_runs_of(&mut self, message: MessageId) -> Vec<PersistedAgentRun> {
        let runs = self.runs.remove(&message).unwrap_or_default();
        runs.into_iter()
            .map(|(run_id, mut run)| {
                if let Some(record) = run.record.as_mut() {
                    record.summary = self.summaries.remove(&run_id);
                    record.messages = self.take_history_of(run_id);
                }
                run
            })
            .collect()
    }

    fn take_history_of(&mut self, run_id: i64) -> Vec<RunMessage> {
        let history = self.histories.remove(&run_id).unwrap_or_default();
        history
            .into_iter()
            .map(|(id, mut message)| {
                message.trace.agent_runs = self.take_runs_of(id);
                message
            })
            .collect()
    }
}

/// Store `runs` under `owner`'s tool result, numbering them from 1 in the order given,
/// each with its summary and its history, under whose tool results go the runs they
/// started.
pub(super) fn insert_agent_runs(
    tx: &Transaction<'_>,
    owner: RunOwner,
    runs: Vec<PersistedAgentRun>,
) -> rusqlite::Result<()> {
    for (index, run) in runs.into_iter().enumerate() {
        let columns = EndColumns::of(run.record.as_ref());
        let kind = KindColumns::of(&run.kind);
        let run_id: i64 = tx
            .prepare_cached(
                "INSERT INTO agent_runs
                    (message_id, step, task, agent, outcome, failure, duration_ms, tokens,
                     answer_file, description, after, map_step, map_over, map_join,
                     checked_step, verdict)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15,
                         ?16)
                 RETURNING id",
            )?
            .query_row(
                rusqlite::params![
                    owner.message,
                    index + 1,
                    run.task,
                    run.agent,
                    columns.outcome,
                    columns.failure,
                    columns.duration_ms,
                    columns.tokens,
                    columns.answer_file,
                    run.description,
                    after_json(&run.after)?,
                    kind.map_step,
                    kind.map_over,
                    kind.map_join,
                    kind.checked_step,
                    kind.verdict,
                ],
                |r| r.get(0),
            )?;
        if let Some(record) = run.record {
            insert_history(tx, owner, run_id, record.messages)?;
            insert_summary(tx, run_id, record.summary.as_ref())?;
        }
    }
    Ok(())
}

fn insert_history(
    tx: &Transaction<'_>,
    owner: RunOwner,
    run_id: i64,
    messages: Vec<RunMessage>,
) -> rusqlite::Result<()> {
    for run_message in messages {
        let RunMessage {
            message,
            created_at,
            trace,
        } = run_message;
        let row = MessageRow::new(message, created_at.timestamp_millis());
        let message = insert_message(tx, owner.session_rowid, owner.turn, Some(run_id), &row)?;
        insert_accesses(tx, message, &trace.accesses)?;
        insert_agent_runs(tx, RunOwner { message, ..owner }, trace.agent_runs)?;
    }
    Ok(())
}

fn insert_summary(
    tx: &Transaction<'_>,
    run_id: i64,
    summary: Option<&BranchSummary>,
) -> rusqlite::Result<()> {
    let Some(summary) = summary else {
        return Ok(());
    };
    tx.prepare_cached(
        "INSERT INTO agent_run_summaries
             (run_id, kept_from_seq, steps_folded_through, compacted_after_seq, content,
              duration_ms)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
    )?
    .execute(rusqlite::params![
        run_id,
        summary.kept_from_seq,
        summary.steps_folded_through,
        summary.compacted_after_seq,
        summary.content,
        summary.duration_ms
    ])?;
    Ok(())
}

/// A `WITH` clause naming `tree_runs(id, nested)`: the runs `roots` selects and every run
/// stored with a message of a run already in it, which is nested.
fn tree_runs(roots: &str) -> String {
    format!(
        "WITH RECURSIVE tree_runs(id, nested) AS (
             {roots}
             UNION ALL
             SELECT r.id, 1
             FROM tree_runs above
             JOIN messages m ON m.run_id = above.id
             JOIN agent_runs r ON r.message_id = m.id
         )"
    )
}

/// The runs stored with each message on `branch`, in plan order, each holding the runs
/// its own sub-agents started.
pub(super) fn branch_agent_runs(
    tx: &Transaction<'_>,
    branch: BranchId,
) -> rusqlite::Result<HashMap<MessageId, Vec<PersistedAgentRun>>> {
    let mut rows = RunRows::on_branch(tx, branch)?;
    let roots = std::mem::take(&mut rows.roots);
    Ok(roots
        .into_iter()
        .map(|message| (message, rows.take_runs_of(message)))
        .collect())
}

/// The history of every run on `branch`, keyed by run id, in order, each message with
/// its id.
fn run_histories(
    tx: &Transaction<'_>,
    branch: BranchId,
) -> rusqlite::Result<HashMap<i64, Vec<(MessageId, RunMessage)>>> {
    let mut accesses = run_accesses(tx, branch)?;
    let mut histories: HashMap<i64, Vec<(MessageId, RunMessage)>> = HashMap::new();
    let mut select = tx.prepare_cached(&format!(
        "{} SELECT {MESSAGE_COLUMNS}, m.run_id, m.created_at
         FROM tree_runs t JOIN messages m ON m.run_id = t.id
         ORDER BY m.id",
        tree_runs(RUNS_ON_BRANCH)
    ))?;
    let rows = select.query_map(rusqlite::params![branch], |row| {
        Ok((
            row.get::<_, i64>(MESSAGE_COLUMN_COUNT)?,
            timestamp_at(row, MESSAGE_COLUMN_COUNT + 1)?,
            stored_message(row)?,
        ))
    })?;
    for row in rows {
        let (run_id, created_at, (id, message)) = row?;
        let trace = ToolTrace {
            accesses: accesses.remove(&id).unwrap_or_default(),
            agent_runs: Vec::new(),
        };
        let run_message = RunMessage {
            message,
            created_at,
            trace,
        };
        histories.entry(run_id).or_default().push((id, run_message));
    }
    Ok(histories)
}

/// What each message of every run on `branch` is stored as having touched.
fn run_accesses(
    tx: &Transaction<'_>,
    branch: BranchId,
) -> rusqlite::Result<HashMap<MessageId, Vec<Access>>> {
    let mut accesses: HashMap<MessageId, Vec<Access>> = HashMap::new();
    let mut select = tx.prepare_cached(&format!(
        "{} SELECT a.message_id, a.action, a.target, a.label
         FROM tree_runs t
         JOIN messages m ON m.run_id = t.id
         JOIN accesses a ON a.message_id = m.id
         ORDER BY a.id",
        tree_runs(RUNS_ON_BRANCH)
    ))?;
    let rows = select.query_map(rusqlite::params![branch], |row| {
        Ok((row.get(0)?, access_at(row, 1)?))
    })?;
    for row in rows {
        let (message, access) = row?;
        accesses.entry(message).or_default().push(access);
    }
    Ok(accesses)
}

/// The summary of every run on `branch` that has one, keyed by run id.
fn run_summaries(
    tx: &Transaction<'_>,
    branch: BranchId,
) -> rusqlite::Result<HashMap<i64, BranchSummary>> {
    tx.prepare_cached(&format!(
        "{} SELECT s.run_id, s.kept_from_seq, s.steps_folded_through, s.compacted_after_seq,
                   s.content, s.duration_ms
         FROM tree_runs t JOIN agent_run_summaries s ON s.run_id = t.id",
        tree_runs(RUNS_ON_BRANCH)
    ))?
    .query_map(rusqlite::params![branch], |row| {
        Ok((row.get(0)?, summary_at(row, 1)?))
    })?
    .collect()
}

/// A run's message, id and contents, with no history yet.
fn run_row(row: &Row<'_>) -> rusqlite::Result<(MessageId, i64, PersistedAgentRun)> {
    let end = match row.get::<_, Option<i64>>(4)? {
        None => None,
        Some(OUTCOME_ANSWERED) => Some(RelayStepEnd::Answered {
            answer_file: path_from_bytes(row.get(8)?),
        }),
        Some(OUTCOME_FAILED) => Some(RelayStepEnd::Failed {
            message: row.get(5)?,
        }),
        Some(code) => return Err(out_of_range(4, code)),
    };
    let record = end
        .map(|end| -> rusqlite::Result<_> {
            Ok(AgentRunRecord {
                end,
                duration_ms: row.get(6)?,
                tokens: row.get(7)?,
                messages: Vec::new(),
                summary: None,
            })
        })
        .transpose()?;
    let run = PersistedAgentRun {
        kind: kind_at(row, 12)?,
        description: row.get(9)?,
        task: row.get(2)?,
        agent: row.get(3)?,
        after: after_at(row, 10)?,
        record,
    };
    Ok((row.get(0)?, row.get(1)?, run))
}

/// What a run is in its plan, from the `map_step`, `map_over`, `map_join`, `checked_step`
/// and `verdict` columns from `idx` on.
fn kind_at(row: &Row<'_>, idx: usize) -> rusqlite::Result<RunKind> {
    if let Some(of) = row.get(idx + 3)? {
        let verdict = match row.get::<_, Option<i64>>(idx + 4)? {
            None => None,
            Some(VERDICT_ACCEPT) => Some(RelayVerdict::Accept),
            Some(VERDICT_REVISE) => Some(RelayVerdict::Revise),
            Some(code) => return Err(out_of_range(idx + 4, code)),
        };
        return Ok(RunKind::Check { of, verdict });
    }
    Ok(
        match (row.get(idx)?, row.get(idx + 1)?, row.get(idx + 2)?) {
            (Some(of), _, _) => RunKind::Part { of },
            (None, Some(over), Some(join)) => RunKind::Map(RelayMap { over, join }),
            (None, _, _) => RunKind::Step,
        },
    )
}

/// `after` as the `agent_runs.after` JSON array.
fn after_json(after: &[u32]) -> rusqlite::Result<String> {
    serde_json::to_string(after).map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))
}

/// The step numbers stored as a JSON array at `idx`.
fn after_at(row: &Row<'_>, idx: usize) -> rusqlite::Result<Vec<u32>> {
    serde_json::from_str(&row.get::<_, String>(idx)?)
        .map_err(|e| rusqlite::Error::FromSqlConversionFailure(idx, Type::Text, Box::new(e)))
}

/// The access in the `action`, `target` and `label` columns from `idx` on.
fn access_at(row: &Row<'_>, idx: usize) -> rusqlite::Result<Access> {
    let target: Vec<u8> = row.get(idx + 1)?;
    let text = |target: Vec<u8>| {
        String::from_utf8(target).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(idx + 1, Type::Blob, Box::new(e))
        })
    };
    Ok(match row.get(idx)? {
        0 => Access::Read(path_from_bytes(target)),
        1 => Access::Wrote(path_from_bytes(target)),
        2 => Access::Fetched {
            url: text(target)?,
            title: row.get(idx + 2)?,
        },
        3 => Access::Recalled(text(target)?),
        4 => Access::Saved(text(target)?),
        code => return Err(out_of_range(idx, code)),
    })
}

/// The answer files of the runs stored with `turn`'s messages that no branch references,
/// and of every run below those.
pub(super) fn unreferenced_answer_files(
    tx: &Transaction<'_>,
    turn: TurnId,
) -> rusqlite::Result<Vec<PathBuf>> {
    let mut select = tx.prepare_cached(&format!(
        "{} SELECT r.answer_file
         FROM tree_runs t JOIN agent_runs r ON r.id = t.id
         WHERE r.answer_file IS NOT NULL",
        tree_runs(RUNS_OF_UNREFERENCED_MESSAGES)
    ))?;
    select
        .query_map(rusqlite::params![turn], |r| r.get(0).map(path_from_bytes))?
        .collect()
}

/// The answer files of every run in the session with uuid `session`.
pub(in crate::sqlite) fn session_answer_files(
    tx: &Transaction<'_>,
    session: SessionId,
) -> rusqlite::Result<Vec<PathBuf>> {
    let mut select = tx.prepare_cached(
        "SELECT r.answer_file
         FROM sessions s
         JOIN messages m ON m.session_id = s.id
         JOIN agent_runs r ON r.message_id = m.id
         WHERE s.uuid = ?1 AND r.answer_file IS NOT NULL",
    )?;
    select
        .query_map(rusqlite::params![session], |r| {
            r.get(0).map(path_from_bytes)
        })?
        .collect()
}

/// Every answer file a stored run names.
pub(super) fn all_answer_files(conn: &Connection) -> rusqlite::Result<Vec<PathBuf>> {
    let mut select =
        conn.prepare_cached("SELECT answer_file FROM agent_runs WHERE answer_file IS NOT NULL")?;
    select
        .query_map([], |r| r.get(0).map(path_from_bytes))?
        .collect()
}

fn path_from_bytes(bytes: Vec<u8>) -> PathBuf {
    PathBuf::from(OsString::from_vec(bytes))
}

fn out_of_range(idx: usize, code: i64) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(
        idx,
        Type::Integer,
        Box::new(FromSqlError::OutOfRange(code)),
    )
}
