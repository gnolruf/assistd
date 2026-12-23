//! `relay` calls in `relay_calls`, their sub-agent runs in `agent_runs`, the runs'
//! histories in the `messages` rows that name them, and their summaries in
//! `agent_run_summaries`.

use std::collections::HashMap;
use std::ffi::OsString;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::PathBuf;

use rusqlite::types::{FromSqlError, Type};
use rusqlite::{Connection, OptionalExtension, Row, Transaction};

use assistd_ipc::{Access, RelayCallId, RelayMap, RelayStepEnd, RelayVerdict};

use crate::{
    AgentRunRecord, BranchId, BranchSummary, EndedAgentRun, MessageId, NewRelayCall,
    PersistedAgentRun, PersistedToolCall, RunKind, RunMessage, SessionId, StoredRelayCall,
    ToolTrace, TurnId, UnansweredCall,
};

use super::{
    MESSAGE_COLUMN_COUNT, MESSAGE_COLUMNS, MessageRow, insert_accesses, insert_message,
    stored_message, summary_at, timestamp_at, tool_calls_at,
};

const OUTCOME_ANSWERED: i64 = 0;
const OUTCOME_FAILED: i64 = 1;

const VERDICT_ACCEPT: i64 = 0;
const VERDICT_REVISE: i64 = 1;

/// Selects the id of every run of a call whose tool result is on branch `?1`, and 0 as
/// not nested.
const RUNS_ON_BRANCH: &str = "SELECT r.id, 0
     FROM branch_messages bm
     JOIN relay_calls c ON c.message_id = bm.message_id
     JOIN agent_runs r ON r.call_id = c.id
     WHERE bm.branch_id = ?1";

/// Selects the id of every run of a call of turn `?1` that no branch reaches, and 0 as
/// not nested: a call whose tool result no branch references, and one with no tool
/// result once no branch references any message of the turn.
const RUNS_OF_UNREFERENCED_CALLS: &str = "SELECT r.id, 0
     FROM relay_calls c
     JOIN agent_runs r ON r.call_id = c.id
     LEFT JOIN messages m ON m.id = c.message_id
     WHERE c.turn_id = ?1
       AND CASE
           WHEN m.id IS NOT NULL THEN m.run_id IS NULL AND NOT EXISTS (
               SELECT 1 FROM branch_messages bm WHERE bm.message_id = m.id)
           ELSE NOT EXISTS (
               SELECT 1 FROM messages own JOIN branch_messages bm ON bm.message_id = own.id
               WHERE own.turn_id = ?1)
       END";

/// The columns [`run_row`] reads of an `agent_runs` row `r`.
const RUN_COLUMNS: &str = "
    r.id, r.task, r.agent, r.outcome, r.failure, r.duration_ms, r.tokens, r.answer_file,
    r.description, r.after, r.map_step, r.map_over, r.map_join, r.checked_step, r.verdict,
    r.report, r.reused";

/// How many columns [`RUN_COLUMNS`] names.
const RUN_COLUMN_COUNT: usize = 17;

/// The tool result a call's runs are stored with, and what their messages share with it.
#[derive(Clone, Copy)]
pub(super) struct ResultOwner {
    pub(super) message: MessageId,
    pub(super) session_rowid: i64,
    pub(super) turn: TurnId,
}

/// The call a run is stored under, and what the run's messages share with it.
#[derive(Clone, Copy)]
struct RunOwner {
    call: i64,
    session_rowid: i64,
    turn: TurnId,
}

impl RunOwner {
    /// The owner of the runs of stored call `call`; `None` when no such call is stored.
    fn of_call(tx: &Transaction<'_>, call: RelayCallId) -> rusqlite::Result<Option<Self>> {
        tx.prepare_cached("SELECT session_id, turn_id FROM relay_calls WHERE id = ?1")?
            .query_row(rusqlite::params![call.0], |r| {
                Ok(Self {
                    call: call.0,
                    session_rowid: r.get(0)?,
                    turn: r.get(1)?,
                })
            })
            .optional()
    }
}

/// The `agent_runs` columns that say how a run ended, `NULL` where it has none.
#[derive(Default)]
struct EndColumns<'a> {
    outcome: Option<i64>,
    failure: Option<&'a str>,
    answer_file: Option<&'a [u8]>,
    duration_ms: Option<u64>,
    tokens: Option<u32>,
    report: Option<&'a str>,
    reused: bool,
}

impl<'a> EndColumns<'a> {
    fn of(record: Option<&'a AgentRunRecord>) -> Self {
        let Some(record) = record else {
            return Self::default();
        };
        let (outcome, failure, answer_file, reused) = match &record.end {
            RelayStepEnd::Answered {
                answer_file,
                reused,
            } => (
                OUTCOME_ANSWERED,
                None,
                Some(answer_file.as_os_str().as_bytes()),
                *reused,
            ),
            RelayStepEnd::Failed { message } => {
                (OUTCOME_FAILED, Some(message.as_str()), None, false)
            }
        };
        Self {
            outcome: Some(outcome),
            failure,
            answer_file,
            duration_ms: Some(record.duration_ms),
            tokens: record.tokens,
            report: record.handed_on.as_deref(),
            reused,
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
                verdict: verdict.map(verdict_code),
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
            "{} SELECT {RUN_COLUMNS}, c.message_id, t.nested
             FROM tree_runs t
             JOIN agent_runs r ON r.id = t.id
             JOIN relay_calls c ON c.id = r.call_id
             ORDER BY c.message_id, r.step",
            tree_runs(RUNS_ON_BRANCH)
        ))?;
        let stored = select.query_map(rusqlite::params![branch], |row| {
            Ok((
                run_row(row)?,
                row.get::<_, MessageId>(RUN_COLUMN_COUNT)?,
                row.get::<_, bool>(RUN_COLUMN_COUNT + 1)?,
            ))
        })?;
        for row in stored {
            let ((run_id, run), message, nested) = row?;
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

/// Store `runs` as those of the call `owner`'s tool result answers, numbered from 1 in
/// the order given; nothing when there are none.
pub(super) fn insert_result_runs(
    tx: &Transaction<'_>,
    owner: ResultOwner,
    runs: Vec<PersistedAgentRun>,
) -> rusqlite::Result<()> {
    if runs.is_empty() {
        return Ok(());
    }
    let call = tx
        .prepare_cached(
            "INSERT INTO relay_calls (session_id, turn_id, message_id) VALUES (?1, ?2, ?3)
             RETURNING id",
        )?
        .query_row(
            rusqlite::params![owner.session_rowid, owner.turn, owner.message],
            |r| r.get(0),
        )?;
    let owner = RunOwner {
        call,
        session_rowid: owner.session_rowid,
        turn: owner.turn,
    };
    insert_agent_runs(tx, owner, 1, runs)
}

/// Store `call`, made in `turn` of `branch`'s session, with no runs and no tool result yet.
pub(super) fn begin_relay_call(
    tx: &Transaction<'_>,
    branch: BranchId,
    turn: TurnId,
    call: &NewRelayCall,
) -> rusqlite::Result<RelayCallId> {
    tx.prepare_cached(
        "INSERT INTO relay_calls (session_id, turn_id, tool_call_id, arguments)
         SELECT session_id, ?2, ?3, ?4 FROM branches WHERE id = ?1
         RETURNING id",
    )?
    .query_row(
        rusqlite::params![branch, turn, call.tool_call_id, call.arguments],
        |r| r.get(0).map(RelayCallId),
    )
}

/// Make `message` the tool result of stored call `call`, unless it has one.
pub(super) fn link_relay_call(
    tx: &Transaction<'_>,
    call: RelayCallId,
    message: MessageId,
) -> rusqlite::Result<()> {
    tx.prepare_cached(
        "UPDATE relay_calls SET message_id = ?2 WHERE id = ?1 AND message_id IS NULL",
    )?
    .execute(rusqlite::params![call.0, message])?;
    Ok(())
}

/// Store `runs` under stored call `call`, numbered on from the runs it holds; nothing
/// when no such call is stored.
pub(super) fn plan_agent_runs(
    tx: &Transaction<'_>,
    call: RelayCallId,
    runs: Vec<PersistedAgentRun>,
) -> rusqlite::Result<()> {
    let Some(owner) = RunOwner::of_call(tx, call)? else {
        return Ok(());
    };
    let held: usize = tx
        .prepare_cached("SELECT COALESCE(MAX(step), 0) FROM agent_runs WHERE call_id = ?1")?
        .query_row(rusqlite::params![call.0], |r| r.get(0))?;
    insert_agent_runs(tx, owner, held + 1, runs)
}

/// Record how the run `ended` names of stored call `call` ended: its outcome, its
/// history and its summary, in place of what an earlier end of it left. Nothing when
/// no such run is stored.
pub(super) fn end_agent_run(
    tx: &Transaction<'_>,
    call: RelayCallId,
    ended: EndedAgentRun,
) -> rusqlite::Result<()> {
    let Some(owner) = RunOwner::of_call(tx, call)? else {
        return Ok(());
    };
    let EndedAgentRun {
        step,
        verdict,
        record,
    } = ended;
    let columns = EndColumns::of(Some(&record));
    let run_id: Option<i64> = tx
        .prepare_cached(
            "UPDATE agent_runs
             SET outcome = ?3, failure = ?4, duration_ms = ?5, tokens = ?6, answer_file = ?7,
                 report = ?8, verdict = ?9, reused = ?10
             WHERE call_id = ?1 AND step = ?2
             RETURNING id",
        )?
        .query_row(
            rusqlite::params![
                call.0,
                step,
                columns.outcome,
                columns.failure,
                columns.duration_ms,
                columns.tokens,
                columns.answer_file,
                columns.report,
                verdict.map(verdict_code),
                columns.reused,
            ],
            |r| r.get(0),
        )
        .optional()?;
    let Some(run_id) = run_id else {
        return Ok(());
    };
    tx.prepare_cached("DELETE FROM messages WHERE run_id = ?1")?
        .execute([run_id])?;
    tx.prepare_cached("DELETE FROM agent_run_summaries WHERE run_id = ?1")?
        .execute([run_id])?;
    insert_history(tx, owner, run_id, record.messages)?;
    insert_summary(tx, run_id, record.summary.as_ref())
}

/// Store `handed_on` as what run `step` of stored call `call` hands on; nothing when no
/// such run is stored.
pub(super) fn hand_on_agent_run(
    tx: &Transaction<'_>,
    call: RelayCallId,
    step: u32,
    handed_on: &str,
) -> rusqlite::Result<()> {
    tx.prepare_cached("UPDATE agent_runs SET report = ?3 WHERE call_id = ?1 AND step = ?2")?
        .execute(rusqlite::params![call.0, step, handed_on])?;
    Ok(())
}

/// Store `runs` under `owner`'s call, numbering them from `first` in the order given,
/// each that ended with its summary and its history, under whose tool results go the
/// runs they started.
fn insert_agent_runs(
    tx: &Transaction<'_>,
    owner: RunOwner,
    first: usize,
    runs: Vec<PersistedAgentRun>,
) -> rusqlite::Result<()> {
    for (step, run) in (first..).zip(runs) {
        let columns = EndColumns::of(run.record.as_ref());
        let kind = KindColumns::of(&run.kind);
        let run_id: i64 = tx
            .prepare_cached(
                "INSERT INTO agent_runs
                    (call_id, step, task, agent, outcome, failure, duration_ms, tokens,
                     answer_file, description, after, map_step, map_over, map_join,
                     checked_step, verdict, report, reused)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15,
                         ?16, ?17, ?18)
                 RETURNING id",
            )?
            .query_row(
                rusqlite::params![
                    owner.call,
                    step,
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
                    columns.report,
                    columns.reused,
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
        let result = ResultOwner {
            message,
            session_rowid: owner.session_rowid,
            turn: owner.turn,
        };
        insert_result_runs(tx, result, trace.agent_runs)?;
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
/// of a call made in the history of a run already in it, which is nested.
fn tree_runs(roots: &str) -> String {
    format!(
        "WITH RECURSIVE tree_runs(id, nested) AS (
             {roots}
             UNION ALL
             SELECT r.id, 1
             FROM tree_runs above
             JOIN messages m ON m.run_id = above.id
             JOIN relay_calls c ON c.message_id = m.id
             JOIN agent_runs r ON r.call_id = c.id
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
            ..ToolTrace::default()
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

/// The run a row that opens with [`RUN_COLUMNS`] holds, with no history yet, and its id.
fn run_row(row: &Row<'_>) -> rusqlite::Result<(i64, PersistedAgentRun)> {
    let end = match row.get::<_, Option<i64>>(3)? {
        None => None,
        Some(OUTCOME_ANSWERED) => Some(RelayStepEnd::Answered {
            answer_file: path_from_bytes(row.get(7)?),
            reused: row.get(16)?,
        }),
        Some(OUTCOME_FAILED) => Some(RelayStepEnd::Failed {
            message: row.get(4)?,
        }),
        Some(code) => return Err(out_of_range(3, code)),
    };
    let record = end
        .map(|end| -> rusqlite::Result<_> {
            Ok(AgentRunRecord {
                end,
                duration_ms: row.get(5)?,
                tokens: row.get(6)?,
                messages: Vec::new(),
                summary: None,
                handed_on: row.get(15)?,
            })
        })
        .transpose()?;
    let run = PersistedAgentRun {
        kind: kind_at(row, 10)?,
        description: row.get(8)?,
        task: row.get(1)?,
        agent: row.get(2)?,
        after: after_at(row, 9)?,
        record,
    };
    Ok((row.get(0)?, run))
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

fn verdict_code(verdict: RelayVerdict) -> i64 {
    match verdict {
        RelayVerdict::Accept => VERDICT_ACCEPT,
        RelayVerdict::Revise => VERDICT_REVISE,
    }
}

/// Stored call `call` of `branch`'s session with its runs in number order, when it holds
/// the plan it was made with.
pub(super) fn stored_relay_call(
    tx: &Transaction<'_>,
    branch: BranchId,
    call: RelayCallId,
) -> rusqlite::Result<Option<StoredRelayCall>> {
    let arguments: Option<String> = tx
        .prepare_cached(
            "SELECT c.arguments
             FROM relay_calls c JOIN branches b ON b.session_id = c.session_id
             WHERE c.id = ?1 AND b.id = ?2 AND c.arguments IS NOT NULL",
        )?
        .query_row(rusqlite::params![call.0, branch], |r| r.get(0))
        .optional()?;
    let Some(arguments) = arguments else {
        return Ok(None);
    };
    let runs = tx
        .prepare_cached(&format!(
            "SELECT {RUN_COLUMNS} FROM agent_runs r WHERE r.call_id = ?1 ORDER BY r.step"
        ))?
        .query_map(rusqlite::params![call.0], |row| {
            run_row(row).map(|(_, run)| run)
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok(Some(StoredRelayCall { arguments, runs }))
}

/// The tool calls of the newest step on `branch` that no later message on it answers,
/// each with the stored `relay` call it started; none when anything but tool results
/// follows that step.
pub(super) fn unanswered_calls(
    tx: &Transaction<'_>,
    branch: BranchId,
) -> rusqlite::Result<Vec<UnansweredCall>> {
    let step = tx
        .prepare_cached(
            "SELECT m.id, m.turn_id, bm.seq, m.tool_calls
             FROM branch_messages bm JOIN messages m ON m.id = bm.message_id
             WHERE bm.branch_id = ?1 AND m.tool_calls IS NOT NULL
             ORDER BY bm.seq DESC LIMIT 1",
        )?
        .query_row(rusqlite::params![branch], |row| {
            let id: MessageId = row.get(0)?;
            let turn: TurnId = row.get(1)?;
            let seq: i64 = row.get(2)?;
            Ok((turn, seq, tool_calls_at(row, 3, id)?))
        })
        .optional()?;
    let Some((turn, seq, calls)) = step else {
        return Ok(Vec::new());
    };
    let answered: Vec<Option<String>> = tx
        .prepare_cached(
            "SELECT m.tool_call_id
             FROM branch_messages bm JOIN messages m ON m.id = bm.message_id
             WHERE bm.branch_id = ?1 AND bm.seq > ?2
             ORDER BY bm.seq",
        )?
        .query_map(rusqlite::params![branch, seq], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    if answered.iter().any(Option::is_none) {
        return Ok(Vec::new());
    }
    calls
        .into_iter()
        .filter(|call| !answered.contains(&Some(call.id.clone())))
        .map(|call| unanswered_call(tx, turn, call))
        .collect()
}

/// `call` of `turn` with the stored `relay` call it started that has no tool result.
fn unanswered_call(
    tx: &Transaction<'_>,
    turn: TurnId,
    call: PersistedToolCall,
) -> rusqlite::Result<UnansweredCall> {
    let relay = tx
        .prepare_cached(
            "SELECT id FROM relay_calls
             WHERE turn_id = ?1 AND tool_call_id = ?2 AND message_id IS NULL
             ORDER BY id DESC LIMIT 1",
        )?
        .query_row(rusqlite::params![turn, call.id], |r| {
            r.get(0).map(RelayCallId)
        })
        .optional()?;
    Ok(UnansweredCall { turn, call, relay })
}

/// The branches that hold a message of the turn of a stored call with no tool result.
pub(super) fn branches_with_cut_off_relays(conn: &Connection) -> rusqlite::Result<Vec<BranchId>> {
    conn.prepare_cached(
        "SELECT DISTINCT bm.branch_id
         FROM relay_calls c
         JOIN messages m ON m.turn_id = c.turn_id AND m.run_id IS NULL
         JOIN branch_messages bm ON bm.message_id = m.id
         WHERE c.message_id IS NULL
         ORDER BY bm.branch_id",
    )?
    .query_map([], |r| r.get(0))?
    .collect()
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
        5 => Access::Viewed {
            app: text(target)?,
            title: row.get(idx + 2)?,
        },
        code => return Err(out_of_range(idx, code)),
    })
}

/// The answer files of the runs of `turn`'s calls that no branch reaches, and of every
/// run below those. Read them before the turn's unreferenced messages are deleted.
pub(super) fn unreferenced_answer_files(
    tx: &Transaction<'_>,
    turn: TurnId,
) -> rusqlite::Result<Vec<PathBuf>> {
    let mut select = tx.prepare_cached(&format!(
        "{} SELECT DISTINCT r.answer_file
         FROM tree_runs t JOIN agent_runs r ON r.id = t.id
         WHERE r.answer_file IS NOT NULL",
        tree_runs(RUNS_OF_UNREFERENCED_CALLS)
    ))?;
    select
        .query_map(rusqlite::params![turn], |r| r.get(0).map(path_from_bytes))?
        .collect()
}

/// Delete the calls of `turn` that have no tool result, with their runs, once no branch
/// references any message of the turn.
pub(super) fn delete_unreferenced_calls(
    tx: &Transaction<'_>,
    turn: TurnId,
) -> rusqlite::Result<()> {
    tx.execute(
        "DELETE FROM relay_calls
         WHERE turn_id = ?1 AND message_id IS NULL
           AND NOT EXISTS (
               SELECT 1 FROM messages own JOIN branch_messages bm ON bm.message_id = own.id
               WHERE own.turn_id = ?1)",
        rusqlite::params![turn],
    )?;
    Ok(())
}

/// Those of `files` no stored run names any more.
pub(super) fn unnamed_answer_files(
    tx: &Transaction<'_>,
    files: Vec<PathBuf>,
) -> rusqlite::Result<Vec<PathBuf>> {
    let mut named = tx.prepare_cached("SELECT 1 FROM agent_runs WHERE answer_file = ?1 LIMIT 1")?;
    let mut unnamed = Vec::with_capacity(files.len());
    for file in files {
        if !named.exists([file.as_os_str().as_bytes()])? {
            unnamed.push(file);
        }
    }
    Ok(unnamed)
}

/// The answer files of every run in the session with uuid `session`.
pub(in crate::sqlite) fn session_answer_files(
    tx: &Transaction<'_>,
    session: SessionId,
) -> rusqlite::Result<Vec<PathBuf>> {
    let mut select = tx.prepare_cached(
        "SELECT DISTINCT r.answer_file
         FROM sessions s
         JOIN relay_calls c ON c.session_id = s.id
         JOIN agent_runs r ON r.call_id = c.id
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
    let mut select = conn.prepare_cached(
        "SELECT DISTINCT answer_file FROM agent_runs WHERE answer_file IS NOT NULL",
    )?;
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
