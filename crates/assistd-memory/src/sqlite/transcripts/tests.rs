use std::path::Path;
use std::sync::Arc;

use assistd_ipc::{RelayMap, RelayStepEnd, RelayVerdict};
use assistd_utils::backlog::{Signals, drain};
use chrono::{DateTime, TimeDelta};
use tokio::sync::watch;

use super::*;
use crate::{
    AgentRunRecord, ChunkSource, EmbeddingQueue, MessageChunker, RunKind, RunMessage, Seq,
    SqliteSemanticStore,
};

const RELAY_ANSWER: &str = "/data/relays/s/relay-1.txt";

/// The returned temp dir must outlive the store.
async fn fresh_store() -> (SqliteTranscriptStore, tempfile::TempDir) {
    let temp = tempfile::tempdir().unwrap();
    let handle = SqliteHandle::open(&temp.path().join("memory.db"))
        .await
        .unwrap();
    (SqliteTranscriptStore::new(handle), temp)
}

/// Cut every saved message that has no chunks, as the daemon's chunker does when woken.
async fn chunk_saved_messages(handle: &SqliteHandle) {
    let (_keep_running, shutdown) = watch::channel(false);
    let signals = Signals {
        wake: Arc::default(),
        shutdown,
    };
    drain(&mut MessageChunker::new(handle.clone()), &signals)
        .await
        .unwrap();
}

/// The text of every message chunk that has no vector, in the order they were cut.
async fn message_chunk_texts(handle: &SqliteHandle) -> Vec<String> {
    let pending = SqliteSemanticStore::new(handle.clone())
        .chunks_missing_embedding(ChunkSource::Message, None, 10)
        .await
        .unwrap();
    pending.into_iter().map(|(_, text)| text).collect()
}

fn look_first() -> Reasoning {
    Reasoning {
        text: "look first".into(),
        duration_ms: 1200,
    }
}

fn contents(history: &[HistoryRow]) -> Vec<(PersistedRole, &str)> {
    history
        .iter()
        .map(|r| (r.message.role(), r.message.content.as_str()))
        .collect()
}

#[tokio::test]
async fn a_tool_turn_round_trips_with_its_stats_on_its_last_row() {
    let (store, _temp) = fresh_store().await;
    let session = SessionId::new();
    let branch = store.begin_session_with_main_branch(session).await.unwrap();
    let turn = store
        .begin_turn(branch, PersistedMessage::user("list files"))
        .await
        .unwrap()
        .turn;

    let outcome = ToolOutcome {
        exit_code: 2,
        duration_ms: 41,
    };
    let calls = vec![PersistedToolCall {
        id: "c-1".into(),
        name: "run".into(),
        arguments: serde_json::json!({"command": "ls"}),
    }];
    let call = store
        .append_message_to_branch(
            branch,
            turn,
            PersistedMessage::assistant_tool_calls("", calls.clone(), Some(look_first())),
        )
        .await
        .unwrap();
    let result = store
        .append_message_to_branch(
            branch,
            turn,
            PersistedMessage::tool_result("file1\nfile2", "c-1", "run", outcome, true),
        )
        .await
        .unwrap();
    chunk_saved_messages(&store.handle).await;
    assert_eq!(
        message_chunk_texts(&store.handle).await,
        ["list files"],
        "tool results are never chunked for embedding"
    );

    let stats = TurnStats {
        duration_ms: 5300,
        generated_tokens: 812,
    };
    store.record_turn_stats(turn, stats).await.unwrap();

    let history = store
        .load_branch(branch, HistoryScope::Whole)
        .await
        .unwrap()
        .rows;
    assert_eq!(
        history[1..],
        [
            HistoryRow {
                message_id: call.id,
                seq: Seq(1),
                message: PersistedMessage {
                    content: String::new(),
                    kind: MessageKind::Assistant {
                        reasoning: Some(look_first()),
                        tool_calls: calls,
                    },
                },
                turn_stats: None,
            },
            HistoryRow {
                message_id: result.id,
                seq: Seq(2),
                message: PersistedMessage {
                    content: "file1\nfile2".into(),
                    kind: MessageKind::Tool {
                        call_id: "c-1".into(),
                        tool_name: "run".into(),
                        outcome,
                        read_host: true,
                    },
                },
                turn_stats: Some(stats),
            },
        ]
    );
}

#[tokio::test]
async fn fork_creates_independent_branch_sharing_history() {
    let (store, _temp) = fresh_store().await;
    let session = SessionId::new();
    let main = store.begin_session_with_main_branch(session).await.unwrap();
    let turn = store
        .begin_turn(main, PersistedMessage::user("hello"))
        .await
        .unwrap()
        .turn;
    store
        .append_message_to_branch(main, turn, PersistedMessage::assistant_text("hi", None))
        .await
        .unwrap();

    let fork = store.fork_and_switch(main, "experiment").await.unwrap();
    assert_eq!(store.current_branch(session).await.unwrap(), Some(fork));
    assert!(matches!(
        store.fork_and_switch(main, "experiment").await,
        Err(MemoryError::BranchNameTaken(name)) if name == "experiment"
    ));
    let main_history = store
        .load_branch(main, HistoryScope::Whole)
        .await
        .unwrap()
        .rows;
    let fork_history = store
        .load_branch(fork, HistoryScope::Whole)
        .await
        .unwrap()
        .rows;
    assert_eq!(main_history.len(), 2);
    assert_eq!(
        fork_history, main_history,
        "fork references the same message rows"
    );

    let branches = store.list_branches().await.unwrap();
    let fork_info = branches.iter().find(|b| b.name == "experiment").unwrap();
    assert_eq!(fork_info.parent_branch_id, Some(main));
    assert_eq!(fork_info.parent_branch_name.as_deref(), Some("main"));
    assert_eq!(fork_info.fork_point_seq, Some(Seq(1)));
    assert_eq!(fork_info.message_count, 2);
    assert_eq!(
        fork_info.last_active_at, fork_info.created_at,
        "inherited messages predate the fork"
    );
}

#[tokio::test]
async fn branches_list_by_newest_message_not_session_start() {
    let (store, _temp) = fresh_store().await;
    let older = SessionId::new();
    let older_main = store.begin_session_with_main_branch(older).await.unwrap();
    let newer_main = store
        .begin_session_with_main_branch(SessionId::new())
        .await
        .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    store
        .begin_turn(older_main, PersistedMessage::user("back"))
        .await
        .unwrap();

    let branches = store.list_branches().await.unwrap();
    let order: Vec<_> = branches.iter().map(|b| b.branch_id).collect();
    assert_eq!(order, [older_main, newer_main]);
    assert!(branches[0].last_active_at > branches[1].created_at);
}

#[tokio::test]
async fn append_to_one_branch_does_not_show_on_the_other() {
    let (store, _temp) = fresh_store().await;
    let session = SessionId::new();
    let main = store.begin_session_with_main_branch(session).await.unwrap();
    store
        .begin_turn(main, PersistedMessage::user("q"))
        .await
        .unwrap();
    let fork = store.fork_and_switch(main, "alt").await.unwrap();
    store
        .begin_turn(fork, PersistedMessage::user("alt q"))
        .await
        .unwrap();
    let main_history = store
        .load_branch(main, HistoryScope::Whole)
        .await
        .unwrap()
        .rows;
    let fork_history = store
        .load_branch(fork, HistoryScope::Whole)
        .await
        .unwrap()
        .rows;
    assert_eq!(contents(&main_history), [(PersistedRole::User, "q")]);
    assert_eq!(
        contents(&fork_history),
        [(PersistedRole::User, "q"), (PersistedRole::User, "alt q")]
    );
}

#[tokio::test]
async fn undo_removes_only_the_last_turn() {
    let (store, _temp) = fresh_store().await;
    let session = SessionId::new();
    let main = store.begin_session_with_main_branch(session).await.unwrap();
    let t1 = store
        .begin_turn(main, PersistedMessage::user("first"))
        .await
        .unwrap()
        .turn;
    store
        .append_message_to_branch(main, t1, PersistedMessage::assistant_text("a", None))
        .await
        .unwrap();

    let t2 = store
        .begin_turn(main, PersistedMessage::user("second"))
        .await
        .unwrap()
        .turn;
    store
        .append_message_to_branch(main, t2, PersistedMessage::assistant_text("b", None))
        .await
        .unwrap();

    let outcome = store.undo_last_turn(main).await.unwrap();
    assert_eq!(
        outcome,
        UndoOutcome {
            removed_messages: 2,
            last_user_text: Some("second".into()),
            released_answer_files: Vec::new(),
        }
    );

    let history = store
        .load_branch(main, HistoryScope::Whole)
        .await
        .unwrap()
        .rows;
    assert_eq!(
        contents(&history),
        [
            (PersistedRole::User, "first"),
            (PersistedRole::Assistant, "a")
        ]
    );

    store
        .begin_turn(main, PersistedMessage::user("third"))
        .await
        .unwrap();
    let seqs: Vec<Seq> = store
        .load_branch(main, HistoryScope::Whole)
        .await
        .unwrap()
        .rows
        .iter()
        .map(|row| row.seq)
        .collect();
    assert_eq!(
        seqs,
        [Seq(0), Seq(1), Seq(4)],
        "undo must not free a seq for reuse"
    );
}

#[tokio::test]
async fn summary_follows_kept_turns_forks_and_undo() {
    let (store, _temp) = fresh_store().await;
    let session = SessionId::new();
    let branch = store.begin_session_with_main_branch(session).await.unwrap();
    for question in ["one", "two", "three"] {
        let turn = store
            .begin_turn(branch, PersistedMessage::user(question))
            .await
            .unwrap()
            .turn;
        store
            .append_message_to_branch(
                branch,
                turn,
                PersistedMessage::assistant_text("answer", None),
            )
            .await
            .unwrap();
    }
    let summary = BranchSummary {
        kept_from_seq: Seq(2),
        steps_folded_through: None,
        compacted_after_seq: Seq(5),
        content: "turn one".into(),
        duration_ms: 4200,
    };
    store
        .record_branch_summary(branch, summary.clone())
        .await
        .unwrap();
    let expected = Some(summary);
    assert_eq!(
        store
            .load_branch(branch, HistoryScope::Whole)
            .await
            .unwrap()
            .summary,
        expected
    );
    let unsummarized: Vec<Seq> = store
        .load_branch(branch, HistoryScope::Unsummarized)
        .await
        .unwrap()
        .rows
        .iter()
        .map(|row| row.seq)
        .collect();
    assert_eq!(unsummarized, [Seq(2), Seq(3), Seq(4), Seq(5)]);

    let fork = store.fork_and_switch(branch, "alt").await.unwrap();
    assert_eq!(
        store
            .load_branch(fork, HistoryScope::Whole)
            .await
            .unwrap()
            .summary,
        expected
    );

    store.undo_last_turn(branch).await.unwrap();
    store.undo_last_turn(branch).await.unwrap();
    assert_eq!(
        store
            .load_branch(branch, HistoryScope::Whole)
            .await
            .unwrap()
            .summary,
        expected
    );
    store.undo_last_turn(branch).await.unwrap();
    assert_eq!(
        store
            .load_branch(branch, HistoryScope::Whole)
            .await
            .unwrap()
            .summary,
        None
    );
    assert_eq!(
        store
            .load_branch(fork, HistoryScope::Whole)
            .await
            .unwrap()
            .summary,
        expected
    );
}

#[tokio::test]
async fn resolve_branch_prefers_given_session_or_qualified_prefix() {
    let (store, _temp) = fresh_store().await;
    let s1 = SessionId::new();
    let b1 = store.begin_session_with_main_branch(s1).await.unwrap();
    let s2 = SessionId::new();
    let b2 = store.begin_session_with_main_branch(s2).await.unwrap();
    let bare = store.resolve_branch("main", Some(s1)).await.unwrap();
    assert_eq!(bare, Some((s1, b1)));
    let prefix = s2.to_string()[..8].to_ascii_uppercase();
    let qualified = store
        .resolve_branch(&format!("{prefix}/main"), None)
        .await
        .unwrap();
    assert_eq!(qualified, Some((s2, b2)));
    let wildcard = store.resolve_branch("%/main", None).await.unwrap();
    assert_eq!(wildcard, None);
}

#[tokio::test]
async fn the_active_session_follows_every_switch_not_session_age() {
    let (store, _temp) = fresh_store().await;
    let active = |session_id, current_branch_id| {
        Some(ResumeCandidate {
            session_id,
            current_branch_id,
        })
    };
    assert_eq!(store.active_session().await.unwrap(), None);

    let older = SessionId::new();
    let older_main = store.begin_active_session(older).await.unwrap();
    let newer = SessionId::new();
    let newer_main = store.begin_active_session(newer).await.unwrap();
    assert_eq!(
        store.active_session().await.unwrap(),
        active(newer, newer_main)
    );

    store.activate_branch(older, older_main).await.unwrap();
    let background = SessionId::new();
    store
        .begin_session_with_main_branch(background)
        .await
        .unwrap();
    assert_eq!(
        store.active_session().await.unwrap(),
        active(older, older_main)
    );

    let fork = store.fork_and_switch(older_main, "alt").await.unwrap();
    assert_eq!(store.active_session().await.unwrap(), active(older, fork));

    store.clear_active_session().await.unwrap();
    assert_eq!(store.active_session().await.unwrap(), None);
}

fn run_message(message: PersistedMessage) -> RunMessage {
    RunMessage {
        message,
        created_at: DateTime::UNIX_EPOCH,
        trace: ToolTrace::default(),
    }
}

/// The run a sub-agent's own `relay` call started, which answered after a `relay` call of
/// its own whose one run never started.
fn nested_agent_runs() -> Vec<PersistedAgentRun> {
    let outcome = ToolOutcome {
        exit_code: 1,
        duration_ms: 3,
    };
    let unstarted = PersistedAgentRun {
        kind: RunKind::Step,
        description: "ask the archive".into(),
        task: "ask the archive".into(),
        agent: "web_research".into(),
        after: Vec::new(),
        record: None,
    };
    let messages = vec![
        run_message(PersistedMessage::user("look in the old notes")),
        RunMessage {
            message: PersistedMessage::tool_result("[error] relay", "c-3", "relay", outcome, false),
            created_at: DateTime::UNIX_EPOCH,
            trace: ToolTrace {
                agent_runs: vec![unstarted],
                ..ToolTrace::default()
            },
        },
        run_message(PersistedMessage::assistant_text("Not there either.", None)),
    ];
    vec![PersistedAgentRun {
        kind: RunKind::Step,
        description: "old notes".into(),
        task: "look in the old notes".into(),
        agent: "file_review".into(),
        after: Vec::new(),
        record: Some(AgentRunRecord {
            end: RelayStepEnd::Answered {
                answer_file: PathBuf::from("/data/relays/s/relay-2.txt"),
                reused: false,
            },
            duration_ms: 7000,
            tokens: Some(1200),
            messages,
            summary: None,
            handed_on: None,
        }),
    }]
}

/// A plan of three runs: one that answered after two steps, a compaction and a `relay`
/// call of its own, one that failed before its first step, and one that never started.
fn agent_runs() -> Vec<PersistedAgentRun> {
    let call = PersistedToolCall {
        id: "c-1".into(),
        name: "run".into(),
        arguments: serde_json::json!({"command": "grep -rn key /q/input"}),
    };
    let grep_outcome = ToolOutcome {
        exit_code: 1,
        duration_ms: 12,
    };
    let relay_outcome = ToolOutcome {
        exit_code: 0,
        duration_ms: 7100,
    };
    let messages = vec![
        run_message(PersistedMessage::user("fetch the notes on the spare key")),
        run_message(PersistedMessage::assistant_tool_calls(
            "",
            vec![call],
            Some(look_first()),
        )),
        RunMessage {
            message: PersistedMessage::tool_result("none", "c-1", "run", grep_outcome, true),
            created_at: DateTime::UNIX_EPOCH + TimeDelta::milliseconds(1_500),
            trace: ToolTrace {
                accesses: vec![
                    Access::Read("/q/input/notes.md".into()),
                    Access::fetched("https://example.com/keys", Some("Keys")),
                    Access::viewed("firefox", Some("Keys - Mozilla Firefox")),
                ],
                ..ToolTrace::default()
            },
        },
        RunMessage {
            message: PersistedMessage::tool_result("no", "c-2", "relay", relay_outcome, true),
            created_at: DateTime::UNIX_EPOCH,
            trace: ToolTrace {
                agent_runs: nested_agent_runs(),
                ..ToolTrace::default()
            },
        },
        run_message(PersistedMessage::assistant_text("Nothing matched.", None)),
    ];
    let summary = BranchSummary {
        kept_from_seq: Seq(0),
        steps_folded_through: Some(Seq(2)),
        compacted_after_seq: Seq(2),
        content: "grep found nothing".into(),
        duration_ms: 900,
    };
    vec![
        PersistedAgentRun {
            kind: RunKind::Step,
            description: "fetch notes".into(),
            task: "fetch the notes".into(),
            agent: "web_research".into(),
            after: Vec::new(),
            record: Some(AgentRunRecord {
                end: RelayStepEnd::Answered {
                    answer_file: PathBuf::from("/data/relays/s/relay-1.txt"),
                    reused: false,
                },
                duration_ms: 41_000,
                tokens: Some(9000),
                messages,
                summary: Some(summary),
                handed_on: None,
            }),
        },
        PersistedAgentRun {
            kind: RunKind::Step,
            description: "compare".into(),
            task: "compare them".into(),
            agent: "file_review".into(),
            after: Vec::new(),
            record: Some(AgentRunRecord {
                end: RelayStepEnd::Failed {
                    message: "server crashed".into(),
                },
                duration_ms: 500,
                tokens: None,
                messages: Vec::new(),
                summary: None,
                handed_on: None,
            }),
        },
        PersistedAgentRun {
            kind: RunKind::Map(RelayMap {
                over: "~/notes/*.md".into(),
                join: "merge the summaries".into(),
            }),
            description: "summarise".into(),
            task: "summarise".into(),
            agent: "file_review".into(),
            after: vec![1, 2],
            record: None,
        },
        PersistedAgentRun {
            kind: RunKind::Part { of: 3 },
            description: "~/notes/a.md".into(),
            task: "~/notes/a.md".into(),
            agent: "file_review".into(),
            after: Vec::new(),
            record: None,
        },
        PersistedAgentRun {
            kind: RunKind::Check {
                of: 1,
                verdict: Some(RelayVerdict::Revise),
            },
            description: "check, round 1".into(),
            task: "every note names its source".into(),
            agent: "file_review".into(),
            after: vec![1],
            record: None,
        },
    ]
}

async fn count_rows(store: &SqliteTranscriptStore, table: &'static str) -> i64 {
    store
        .handle
        .read("count rows", move |c| {
            c.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))
        })
        .await
        .unwrap()
}

#[tokio::test]
async fn agent_runs_round_trip_off_the_branch_unchunked_follow_forks_and_go_with_undo() {
    let (store, _temp) = fresh_store().await;
    let branch = store
        .begin_session_with_main_branch(SessionId::new())
        .await
        .unwrap();
    let turn = store
        .begin_turn(branch, PersistedMessage::user("research it"))
        .await
        .unwrap()
        .turn;
    let outcome = ToolOutcome {
        exit_code: 1,
        duration_ms: 42_000,
    };
    let result =
        PersistedMessage::tool_result("[error] relay: step 2", "c-1", "relay", outcome, true);
    let appended = store
        .append_tool_result(
            branch,
            turn,
            result,
            ToolTrace {
                agent_runs: agent_runs(),
                ..ToolTrace::default()
            },
        )
        .await
        .unwrap();

    let runs = store.load_agent_runs(branch).await.unwrap();
    assert_eq!(runs.get(&appended.id), Some(&agent_runs()));
    assert_eq!(
        runs.len(),
        1,
        "a nested run is held by the run that started it"
    );
    let answer_files =
        ["relay-1.txt", "relay-2.txt"].map(|name| Path::new("/data/relays/s").join(name));
    let mut named = store.relay_answer_files().await.unwrap();
    named.sort();
    assert_eq!(named, answer_files);
    let history = store
        .load_branch(branch, HistoryScope::Whole)
        .await
        .unwrap();
    assert_eq!(
        contents(&history.rows),
        [
            (PersistedRole::User, "research it"),
            (PersistedRole::Tool, "[error] relay: step 2"),
        ],
        "a run's messages are on no branch"
    );
    chunk_saved_messages(&store.handle).await;
    assert_eq!(message_chunk_texts(&store.handle).await, ["research it"]);
    let access_chunks = SqliteSemanticStore::new(store.handle.clone())
        .chunks_missing_embedding(ChunkSource::Access, None, 10)
        .await
        .unwrap();
    assert!(access_chunks.is_empty(), "{access_chunks:?}");

    let fork = store.fork_and_switch(branch, "fork").await.unwrap();
    let undone = store.undo_last_turn(branch).await.unwrap();
    assert_eq!(undone.last_user_text.as_deref(), Some("research it"));
    let forked = store.load_agent_runs(fork).await.unwrap();
    assert_eq!(forked.get(&appended.id), Some(&agent_runs()));
    assert!(
        undone.released_answer_files.is_empty(),
        "the fork still holds it"
    );

    let mut undone = store.undo_last_turn(fork).await.unwrap();
    undone.released_answer_files.sort();
    assert_eq!(undone.released_answer_files, answer_files);
    for table in [
        "relay_calls",
        "agent_runs",
        "agent_run_summaries",
        "messages",
        "accesses",
        "turns",
    ] {
        assert_eq!(count_rows(&store, table).await, 0, "{table}");
    }
}

fn planned_run(task: &str) -> PersistedAgentRun {
    PersistedAgentRun {
        kind: RunKind::Step,
        description: task.into(),
        task: task.into(),
        agent: "file_review".into(),
        after: Vec::new(),
        record: None,
    }
}

fn ended_run(step: u32, end: RelayStepEnd, said: &str) -> EndedAgentRun {
    let handed_on = matches!(end, RelayStepEnd::Answered { .. }).then(|| r#"{"answer":1}"#.into());
    EndedAgentRun {
        step,
        verdict: None,
        record: AgentRunRecord {
            end,
            duration_ms: 900,
            tokens: None,
            messages: vec![run_message(PersistedMessage::assistant_text(said, None))],
            summary: None,
            handed_on,
        },
    }
}

fn relay_result(call_id: &str) -> PersistedMessage {
    let outcome = ToolOutcome {
        exit_code: -1,
        duration_ms: 0,
    };
    PersistedMessage::tool_result("[error] relay: cut off", call_id, "relay", outcome, false)
}

/// A stored `relay` call of two steps in a new turn on a new branch, asked for as tool
/// call `c-1` beside a `run` call `c-2`: its first step failed, was started once more and
/// answered into [`RELAY_ANSWER`], and neither call has a result.
async fn call_cut_off(store: &SqliteTranscriptStore) -> (BranchId, TurnId, RelayCallId) {
    let branch = store
        .begin_session_with_main_branch(SessionId::new())
        .await
        .unwrap();
    let opened = store.begin_turn(branch, PersistedMessage::user("research it"));
    let turn = opened.await.unwrap().turn;
    let requested = |id: &str, name: &str| PersistedToolCall {
        id: id.into(),
        name: name.into(),
        arguments: serde_json::Value::Null,
    };
    let step = PersistedMessage::assistant_tool_calls(
        "",
        vec![requested("c-1", "relay"), requested("c-2", "run")],
        None,
    );
    store
        .append_message_to_branch(branch, turn, step)
        .await
        .unwrap();
    let call = store
        .begin_relay_call(branch, turn, new_relay_call("c-1"))
        .await
        .unwrap();
    let plan = vec![planned_run("first"), planned_run("second")];
    store.plan_agent_runs(call, plan).await.unwrap();
    let failed = RelayStepEnd::Failed {
        message: "server crashed".into(),
    };
    let answered = RelayStepEnd::Answered {
        answer_file: RELAY_ANSWER.into(),
        reused: false,
    };
    for ended in [
        ended_run(1, failed, "first try"),
        ended_run(1, answered, "second try"),
    ] {
        store.end_agent_run(call, ended).await.unwrap();
    }
    (branch, turn, call)
}

fn new_relay_call(tool_call_id: &str) -> NewRelayCall {
    NewRelayCall {
        tool_call_id: tool_call_id.into(),
        arguments: r#"{"steps":[{},{}]}"#.into(),
    }
}

#[tokio::test]
async fn a_call_stored_as_it_runs_is_found_cut_off_and_read_to_resume_until_it_has_a_result() {
    let (store, _temp) = fresh_store().await;
    let (branch, turn, call) = call_cut_off(&store).await;

    let unanswered = store.unanswered_calls(branch).await.unwrap();
    let cut_off: Vec<_> = unanswered
        .iter()
        .map(|call| (call.call.id.as_str(), call.relay, call.turn))
        .collect();
    assert_eq!(cut_off, [("c-1", Some(call), turn), ("c-2", None, turn)]);
    let cut_off_on = store.branches_with_cut_off_relays().await.unwrap();
    assert_eq!(cut_off_on, [branch]);
    let stored = store.relay_call(branch, call).await.unwrap().unwrap();
    assert_eq!(stored.arguments, r#"{"steps":[{},{}]}"#);
    let reports: Vec<_> = stored
        .runs
        .iter()
        .map(|run| run.record.as_ref().and_then(|r| r.handed_on.as_deref()))
        .collect();
    assert_eq!(reports, [Some(r#"{"answer":1}"#), None]);
    let other = store
        .begin_session_with_main_branch(SessionId::new())
        .await
        .unwrap();
    assert_eq!(store.relay_call(other, call).await.unwrap(), None);

    let linked = ToolTrace {
        relay_call: Some(call),
        ..ToolTrace::default()
    };
    let result = store
        .append_tool_result(branch, turn, relay_result("c-1"), linked)
        .await
        .unwrap();
    let runs = store.load_agent_runs(branch).await.unwrap();
    let said: Vec<Vec<&str>> = runs[&result.id]
        .iter()
        .map(|run| {
            let messages = run.record.iter().flat_map(|record| &record.messages);
            messages.map(|m| m.message.content.as_str()).collect()
        })
        .collect();
    assert_eq!(said, [vec!["second try"], vec![]]);
    let unanswered = store.unanswered_calls(branch).await.unwrap();
    assert_eq!(unanswered.len(), 1, "{unanswered:?}");
    let cut_off_on = store.branches_with_cut_off_relays().await.unwrap();
    assert!(cut_off_on.is_empty(), "{cut_off_on:?}");
}

#[tokio::test]
async fn an_answer_file_a_resumed_call_took_over_is_released_with_the_last_call_that_names_it() {
    let (store, _temp) = fresh_store().await;
    let (branch, _turn, _call) = call_cut_off(&store).await;
    let later = store.begin_turn(branch, PersistedMessage::user("go on"));
    let later = later.await.unwrap().turn;
    assert!(store.unanswered_calls(branch).await.unwrap().is_empty());
    let resumed = store
        .begin_relay_call(branch, later, new_relay_call("c-3"))
        .await
        .unwrap();
    let plan = vec![planned_run("first")];
    store.plan_agent_runs(resumed, plan).await.unwrap();
    let answered = RelayStepEnd::Answered {
        answer_file: RELAY_ANSWER.into(),
        reused: false,
    };
    let taken_over = ended_run(1, answered, "");
    store.end_agent_run(resumed, taken_over).await.unwrap();

    let undone = store.undo_last_turn(branch).await.unwrap();
    assert!(
        undone.released_answer_files.is_empty(),
        "the call it resumed still names the file"
    );
    let undone = store.undo_last_turn(branch).await.unwrap();
    assert_eq!(undone.released_answer_files, [PathBuf::from(RELAY_ANSWER)]);
    assert_eq!(count_rows(&store, "relay_calls").await, 0);
}

#[tokio::test]
async fn a_message_saved_without_chunks_has_them_after_the_next_start() {
    let (store, temp) = fresh_store().await;
    let branch = store
        .begin_session_with_main_branch(SessionId::new())
        .await
        .unwrap();
    store
        .begin_turn(branch, PersistedMessage::user("where is the spare key"))
        .await
        .unwrap();
    store.handle.close().await.unwrap();

    let handle = SqliteHandle::open(&temp.path().join("memory.db"))
        .await
        .unwrap();
    assert!(message_chunk_texts(&handle).await.is_empty());
    chunk_saved_messages(&handle).await;
    chunk_saved_messages(&handle).await;
    assert_eq!(
        message_chunk_texts(&handle).await,
        ["where is the spare key"]
    );
}

#[tokio::test]
async fn a_message_whose_tool_calls_no_longer_decode_loads_without_them() {
    let (store, _temp) = fresh_store().await;
    let branch = store
        .begin_session_with_main_branch(SessionId::new())
        .await
        .unwrap();
    let turn = store
        .begin_turn(branch, PersistedMessage::user("list files"))
        .await
        .unwrap()
        .turn;
    let calls = vec![PersistedToolCall {
        id: "c-1".into(),
        name: "run".into(),
        arguments: serde_json::json!({"command": "ls"}),
    }];
    let call = store
        .append_message_to_branch(
            branch,
            turn,
            PersistedMessage::assistant_tool_calls("looking", calls, None),
        )
        .await
        .unwrap();
    store
        .append_message_to_branch(branch, turn, PersistedMessage::assistant_text("done", None))
        .await
        .unwrap();

    store
        .handle
        .write("store tool calls this build rejects", move |tx| {
            tx.execute(
                "UPDATE messages SET tool_calls = '[{\"renamed\":1}]' WHERE id = ?1",
                [call.id],
            )
        })
        .await
        .unwrap();

    let history = store
        .load_branch(branch, HistoryScope::Whole)
        .await
        .unwrap()
        .rows;
    assert_eq!(
        contents(&history),
        [
            (PersistedRole::User, "list files"),
            (PersistedRole::Assistant, "looking"),
            (PersistedRole::Assistant, "done"),
        ]
    );
    assert_eq!(
        history[1].message,
        PersistedMessage::assistant_text("looking", None)
    );
}

/// Every `accesses` row as `(message, action, target, label)`, in the order stored.
async fn stored_accesses(
    store: &SqliteTranscriptStore,
) -> Vec<(MessageId, i64, Vec<u8>, Option<String>)> {
    store
        .handle
        .read("stored accesses", |c| {
            c.prepare("SELECT message_id, action, target, label FROM accesses ORDER BY id")?
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
                .collect()
        })
        .await
        .unwrap()
}

#[tokio::test]
async fn what_a_tool_call_touched_is_stored_with_its_result_until_no_branch_holds_it() {
    let (store, _temp) = fresh_store().await;
    let branch = store
        .begin_session_with_main_branch(SessionId::new())
        .await
        .unwrap();
    let turn = store
        .begin_turn(
            branch,
            PersistedMessage::user("read the lease, then the page"),
        )
        .await
        .unwrap()
        .turn;
    let outcome = ToolOutcome {
        exit_code: 0,
        duration_ms: 7,
    };
    let trace = ToolTrace {
        accesses: vec![
            Access::Read(PathBuf::from("/home/u/lease.pdf")),
            Access::Fetched {
                url: "https://example.com/tenancy".into(),
                title: Some("Tenancy law".into()),
            },
            Access::Viewed {
                app: "firefox".into(),
                title: Some("Tenancy law - Mozilla Firefox".into()),
            },
        ],
        ..ToolTrace::default()
    };
    let result = PersistedMessage::tool_result("both read", "c-1", "run", outcome, true);
    let appended = store
        .append_tool_result(branch, turn, result, trace)
        .await
        .unwrap();

    let stored = [
        (appended.id, 0, b"/home/u/lease.pdf".to_vec(), None),
        (
            appended.id,
            2,
            b"https://example.com/tenancy".to_vec(),
            Some("Tenancy law".to_string()),
        ),
        (
            appended.id,
            5,
            b"firefox".to_vec(),
            Some("Tenancy law - Mozilla Firefox".to_string()),
        ),
    ];
    assert_eq!(stored_accesses(&store).await, stored);

    let fork = store.fork_and_switch(branch, "fork").await.unwrap();
    store.undo_last_turn(branch).await.unwrap();
    assert_eq!(stored_accesses(&store).await, stored, "the fork holds it");

    store.undo_last_turn(fork).await.unwrap();
    assert!(stored_accesses(&store).await.is_empty());
}
