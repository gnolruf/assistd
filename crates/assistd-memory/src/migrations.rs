//! The schema of `memory.db`, applied through `rusqlite_migration`; each `M::up` is one
//! schema version.

use rusqlite::Connection;
use rusqlite_migration::{M, Migrations};

/// Version 1, the schema of what exists nowhere else: transcripts, memories and tasks;
/// timestamps are Unix ms. Composite foreign keys keep each branch, turn, and message
/// inside its session, and `AUTOINCREMENT` ids never recycle under a queued write or
/// embed job.
const SCHEMA_SQL: &str = r"
CREATE TABLE sessions (
    id                INTEGER PRIMARY KEY,
    uuid              TEXT NOT NULL UNIQUE,
    started_at        INTEGER NOT NULL,
    title             TEXT,
    current_branch_id INTEGER,
    task_run_id       INTEGER REFERENCES task_runs(id) ON DELETE SET NULL,
    FOREIGN KEY (id, current_branch_id) REFERENCES branches(session_id, id)
) STRICT;
CREATE INDEX idx_sessions_task_run ON sessions(task_run_id);

-- At most one row: the session the user's turns are on.
CREATE TABLE active_session (
    id         INTEGER PRIMARY KEY CHECK (id = 0),
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE
) STRICT;

CREATE TABLE branches (
    id               INTEGER PRIMARY KEY,
    session_id       INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    name             TEXT NOT NULL,
    parent_branch_id INTEGER,
    fork_point_seq   INTEGER CHECK (fork_point_seq IS NULL OR parent_branch_id IS NOT NULL),
    next_seq         INTEGER NOT NULL DEFAULT 0 CHECK (next_seq >= 0),
    created_at       INTEGER NOT NULL,
    UNIQUE (name, session_id),
    UNIQUE (session_id, id),
    FOREIGN KEY (session_id, parent_branch_id) REFERENCES branches(session_id, id)
) STRICT;
CREATE INDEX idx_branches_parent ON branches(session_id, parent_branch_id);

-- `incomplete` is set once a message of the turn failed to save.
CREATE TABLE turns (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    duration_ms      INTEGER CHECK (duration_ms >= 0),
    generated_tokens INTEGER CHECK (generated_tokens >= 0),
    incomplete       INTEGER NOT NULL DEFAULT 0 CHECK (incomplete IN (0, 1)),
    UNIQUE (session_id, id),
    CHECK ((duration_ms IS NULL) = (generated_tokens IS NULL))
) STRICT;

-- `role` is 0 user, 1 assistant, 2 tool. `tool_read_host` is set on a result whose call
-- could put data from this machine in it. A message with a `run_id` is part of that
-- sub-agent run's history and of no branch's.
CREATE TABLE messages (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_id          INTEGER NOT NULL,
    created_at       INTEGER NOT NULL,
    role             INTEGER NOT NULL CHECK (role BETWEEN 0 AND 2),
    content          TEXT NOT NULL,
    reasoning        TEXT,
    reasoning_ms     INTEGER CHECK (reasoning_ms >= 0),
    tool_calls       TEXT,
    tool_call_id     TEXT,
    tool_name        TEXT,
    tool_exit_code   INTEGER,
    tool_duration_ms INTEGER CHECK (tool_duration_ms >= 0),
    tool_read_host   INTEGER CHECK (tool_read_host IN (0, 1)),
    run_id           INTEGER REFERENCES agent_runs(id) ON DELETE CASCADE,
    FOREIGN KEY (session_id, turn_id) REFERENCES turns(session_id, id),
    CHECK (tool_calls IS NULL OR (role = 1 AND json_valid(tool_calls)
                                  AND json_type(tool_calls) = 'array'
                                  AND json_array_length(tool_calls) > 0)),
    CHECK (reasoning IS NULL OR (role = 1 AND reasoning <> '')),
    CHECK ((reasoning IS NULL) = (reasoning_ms IS NULL)),
    CHECK ((role = 2) = (tool_call_id IS NOT NULL)),
    CHECK ((role = 2) = (tool_name IS NOT NULL)),
    CHECK ((role = 2) = (tool_exit_code IS NOT NULL)),
    CHECK ((role = 2) = (tool_duration_ms IS NOT NULL)),
    CHECK ((role = 2) = (tool_read_host IS NOT NULL))
) STRICT;
CREATE INDEX idx_messages_session ON messages(session_id);
CREATE INDEX idx_messages_turn ON messages(turn_id);
CREATE INDEX idx_messages_run ON messages(run_id) WHERE run_id IS NOT NULL;

CREATE TABLE branch_messages (
    branch_id  INTEGER NOT NULL REFERENCES branches(id) ON DELETE CASCADE,
    seq        INTEGER NOT NULL,
    message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    PRIMARY KEY (branch_id, seq),
    CHECK (seq >= 0)
) STRICT, WITHOUT ROWID;
CREATE INDEX idx_branch_messages_message ON branch_messages(message_id);

CREATE TABLE branch_summaries (
    branch_id            INTEGER PRIMARY KEY REFERENCES branches(id) ON DELETE CASCADE,
    kept_from_seq        INTEGER NOT NULL CHECK (kept_from_seq >= 0),
    steps_folded_through INTEGER CHECK (steps_folded_through > kept_from_seq),
    compacted_after_seq  INTEGER NOT NULL CHECK (compacted_after_seq >= kept_from_seq),
    content              TEXT NOT NULL,
    duration_ms          INTEGER NOT NULL CHECK (duration_ms >= 0)
) STRICT;

-- What a tool result's call touched. `action` is 0 read, 1 wrote, 2 fetched, 3 recalled,
-- 4 saved, 5 viewed; `target` is a file's absolute path, a URL, a session's uuid, a
-- memory's key or an app's name, and `label` a fetched page's or a viewed window's title.
CREATE TABLE accesses (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    action     INTEGER NOT NULL CHECK (action BETWEEN 0 AND 5),
    target     BLOB NOT NULL CHECK (length(target) > 0),
    label      TEXT,
    CHECK (label IS NULL OR action IN (2, 5))
) STRICT;
CREATE INDEX idx_accesses_message ON accesses(message_id);
CREATE INDEX idx_accesses_target ON accesses(target);

-- One `relay` call that planned sub-agent runs. A call of a turn's own agent is written
-- when its plan starts: `tool_call_id` is the id the model gave the call, `arguments`
-- the plan it asked for as a later call resumes it, and `message_id` its tool result,
-- NULL until that is stored. A call a sub-agent made is written with that sub-agent's
-- history, under its tool result there, and holds neither.
CREATE TABLE relay_calls (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_id      INTEGER NOT NULL,
    message_id   INTEGER UNIQUE REFERENCES messages(id) ON DELETE CASCADE,
    tool_call_id TEXT,
    arguments    TEXT CHECK (json_valid(arguments)),
    FOREIGN KEY (session_id, turn_id) REFERENCES turns(session_id, id),
    CHECK ((tool_call_id IS NULL) = (arguments IS NULL)),
    CHECK (arguments IS NOT NULL OR message_id IS NOT NULL)
) STRICT;
CREATE INDEX idx_relay_calls_session ON relay_calls(session_id);
CREATE INDEX idx_relay_calls_turn ON relay_calls(turn_id);

-- One sub-agent run a `relay` call planned: the plan's steps in order, then the parts
-- its map steps turned into. `outcome` is 0 answered, 1 failed, NULL for a run that has
-- not ended; `answer_file` is where the whole answer was saved, which a run of a call
-- that resumed another shares with the run it was taken from; `report` is the report as
-- a resuming call hands it on, in JSON; `after` is the JSON array of the `step`s whose
-- reports it was handed. A map step holds its list as the call named it in `map_over`
-- and the task that joins the reports in `map_join`; a part holds in `map_step` the
-- `step` of the map it is one run of. A check of a step's answer holds that step's
-- `step` in `checked_step` and what it made of the answer in `verdict`: 0 accept,
-- 1 revise, NULL for none. Its messages are the `messages` rows that name it.
CREATE TABLE agent_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id     INTEGER NOT NULL REFERENCES relay_calls(id) ON DELETE CASCADE,
    step        INTEGER NOT NULL CHECK (step >= 1),
    description TEXT NOT NULL,
    task        TEXT NOT NULL,
    agent       TEXT NOT NULL CHECK (agent <> ''),
    after       TEXT NOT NULL CHECK (json_valid(after) AND json_type(after) = 'array'),
    outcome     INTEGER CHECK (outcome BETWEEN 0 AND 1),
    failure     TEXT,
    answer_file BLOB CHECK (length(answer_file) > 0),
    report      TEXT CHECK (json_valid(report)),
    reused      INTEGER NOT NULL DEFAULT 0 CHECK (reused BETWEEN 0 AND 1),
    duration_ms INTEGER CHECK (duration_ms >= 0),
    tokens      INTEGER CHECK (tokens >= 0),
    map_over    TEXT,
    map_join    TEXT,
    map_step    INTEGER CHECK (map_step >= 1),
    checked_step INTEGER CHECK (checked_step >= 1),
    verdict     INTEGER CHECK (verdict BETWEEN 0 AND 1),
    UNIQUE (call_id, step),
    CHECK ((map_over IS NULL) = (map_join IS NULL)),
    CHECK (map_step IS NULL OR map_over IS NULL),
    CHECK (checked_step IS NULL OR (map_step IS NULL AND map_over IS NULL)),
    CHECK (verdict IS NULL OR checked_step IS NOT NULL),
    CHECK ((outcome IS 1) = (failure IS NOT NULL)),
    CHECK ((outcome IS 0) = (answer_file IS NOT NULL)),
    CHECK (report IS NULL OR outcome IS 0),
    CHECK (reused = 0 OR outcome IS 0),
    CHECK ((outcome IS NULL) = (duration_ms IS NULL)),
    CHECK (outcome IS NOT NULL OR tokens IS NULL)
) STRICT;

-- The latest compaction summary of a run's history. Its seqs count the run's messages
-- from 0 in id order, and mean what those of `branch_summaries` do.
CREATE TABLE agent_run_summaries (
    run_id               INTEGER PRIMARY KEY REFERENCES agent_runs(id) ON DELETE CASCADE,
    kept_from_seq        INTEGER NOT NULL CHECK (kept_from_seq >= 0),
    steps_folded_through INTEGER CHECK (steps_folded_through > kept_from_seq),
    compacted_after_seq  INTEGER NOT NULL CHECK (compacted_after_seq >= kept_from_seq),
    content              TEXT NOT NULL,
    duration_ms          INTEGER NOT NULL CHECK (duration_ms >= 0)
) STRICT;

CREATE TABLE memories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    key        TEXT NOT NULL UNIQUE,
    value      TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    CHECK (updated_at >= created_at)
) STRICT;

-- `next_fire_at` is NULL until the scheduler computes it after a save, or when nothing
-- is due. `mode` is 0 manual, 1 accept edits, 2 auto. `kept_runs` is how many finished
-- runs the task keeps; NULL keeps the configured default. `agent` names the sub-agent
-- each run is handed to, NULL for none, and `agent_inputs` the paths it is shown.
-- `created_by` is who wrote the prompt, in the codes of `messages.role`: 0 the user, 1 an
-- agent. `session_id` is the session whose agent started the task and is handed its runs'
-- results, NULL for a task that reports to none. A `one_off` task is made for one run,
-- queued as the task is inserted, and is deleted when that run is pruned; only the other
-- tasks' names are unique.
CREATE TABLE tasks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL CHECK (name <> ''),
    prompt        TEXT NOT NULL CHECK (prompt <> ''),
    triggers      TEXT NOT NULL CHECK (json_valid(triggers) AND json_type(triggers) = 'array'),
    enabled       INTEGER NOT NULL CHECK (enabled IN (0, 1)),
    created_at    INTEGER NOT NULL,
    updated_at    INTEGER NOT NULL CHECK (updated_at >= created_at),
    next_fire_at  INTEGER,
    mode          INTEGER NOT NULL DEFAULT 0 CHECK (mode BETWEEN 0 AND 2),
    allowed_hosts TEXT NOT NULL DEFAULT '[]'
        CHECK (json_valid(allowed_hosts) AND json_type(allowed_hosts) = 'array'),
    allowed_apps  TEXT NOT NULL DEFAULT '[]'
        CHECK (json_valid(allowed_apps) AND json_type(allowed_apps) = 'array'),
    announce      INTEGER NOT NULL DEFAULT 0,
    kept_runs     INTEGER CHECK (kept_runs BETWEEN 1 AND 10000),
    agent         TEXT CHECK (agent <> ''),
    agent_inputs  TEXT NOT NULL DEFAULT '[]'
        CHECK (json_valid(agent_inputs) AND json_type(agent_inputs) = 'array'),
    created_by    INTEGER NOT NULL DEFAULT 0 CHECK (created_by IN (0, 1)),
    session_id    INTEGER REFERENCES sessions(id) ON DELETE CASCADE,
    one_off       INTEGER NOT NULL DEFAULT 0 CHECK (one_off IN (0, 1)),
    CHECK (created_by = 0 OR session_id IS NOT NULL),
    CHECK (one_off = 0 OR triggers = '[]')
) STRICT;
CREATE UNIQUE INDEX idx_tasks_kept_name ON tasks(name) WHERE one_off = 0;
CREATE INDEX idx_tasks_session ON tasks(session_id) WHERE session_id IS NOT NULL;

-- `state` codes follow `TaskRunState`'s variant order from 0 (queued), and the detail
-- columns are set only in the states that carry them. Queued runs start in `queue_pos`
-- order, those with equal positions in id order. `read_host` is whether the run's history
-- holds what was read from this machine: when queued what its prompt may carry, and once
-- it ends what it read as well. `handed_at` is when its result was given to the agent of
-- its task's session, NULL until then and for a task with none. `restarted` is set once
-- a daemon restart cut the run off and it was queued again, which happens once.
CREATE TABLE task_runs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id        INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    trigger        TEXT NOT NULL CHECK (json_valid(trigger)),
    state          INTEGER NOT NULL CHECK (state BETWEEN 0 AND 6),
    suspend_reason INTEGER CHECK (suspend_reason BETWEEN 0 AND 1),
    failure        TEXT,
    queued_at      INTEGER NOT NULL,
    started_at     INTEGER CHECK (started_at >= queued_at),
    ended_at       INTEGER CHECK (ended_at >= queued_at),
    reply          TEXT,
    queue_pos      INTEGER NOT NULL DEFAULT 0,
    read_host      INTEGER NOT NULL DEFAULT 0 CHECK (read_host IN (0, 1)),
    handed_at      INTEGER,
    restarted      INTEGER NOT NULL DEFAULT 0 CHECK (restarted IN (0, 1)),
    CHECK ((state = 2) = (suspend_reason IS NOT NULL)),
    CHECK ((state = 5) = (failure IS NOT NULL)),
    CHECK ((state = 4) = (reply IS NOT NULL)),
    CHECK ((state IN (4, 5, 6)) = (ended_at IS NOT NULL)),
    CHECK (state <> 0 OR started_at IS NULL)
) STRICT;
CREATE INDEX idx_task_runs_task ON task_runs(task_id);
CREATE INDEX idx_task_runs_queue_pos ON task_runs(queue_pos);
CREATE INDEX idx_task_runs_state_queue_pos ON task_runs(state, queue_pos);

-- Whether the task queue is paused; a missing row means it is not.
CREATE TABLE task_queue (
    id     INTEGER PRIMARY KEY CHECK (id = 0),
    paused INTEGER NOT NULL CHECK (paused IN (0, 1))
) STRICT;
";

fn migrations() -> Migrations<'static> {
    Migrations::new(vec![M::up(SCHEMA_SQL)])
}

/// Apply all pending migrations to `conn`; a no-op on an up-to-date database.
pub(crate) fn run(conn: &mut Connection) -> Result<(), rusqlite_migration::Error> {
    migrations().to_latest(conn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::Connection;

    fn open_in_memory() -> Connection {
        Connection::open_in_memory().expect("open :memory:")
    }

    #[test]
    fn run_is_idempotent() {
        let mut conn = open_in_memory();
        run(&mut conn).expect("first run");
        run(&mut conn).expect("second run no-op");

        let version: i64 = conn
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .unwrap();
        assert_eq!(version, 1);
    }
}
