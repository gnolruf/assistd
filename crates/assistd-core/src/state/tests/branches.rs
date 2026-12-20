use chrono::DateTime;
use serde_json::{Value, json};

use assistd_ipc::{RelayStepEnd, RelayStepPlan, RelayVerdict};
use assistd_memory::{
    AgentRunRecord, PersistedAgentRun, RunKind, RunMessage, ToolOutcome, ToolTrace,
};

use super::*;
use crate::relay::tests::{leave_in_out, relay_tool};

fn history(events: &[Event]) -> Vec<(Role, &str)> {
    events
        .iter()
        .filter_map(|e| match &e.body {
            EventBody::HistoryEntry { role, content, .. } => Some((*role, content.as_str())),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn fork_creates_branch_and_switches() {
    let (state, conv, session, main_branch) = fresh_branch_state().await;
    let (res, events) = dispatch(
        &state,
        Request::new(
            "rq",
            RequestBody::Fork {
                name: "experiment".into(),
            },
        ),
    )
    .await;
    res.unwrap();
    assert_eq!(events.last(), Some(&done("rq")));

    let (active_session, active_branch) = state.session_ctx.current().await;
    assert_eq!(active_session, session);
    let active_branch = active_branch.expect("fork lands on a saved branch");
    assert_ne!(active_branch, main_branch);
    assert_eq!(
        conv.current_branch(session).await.unwrap(),
        Some(active_branch)
    );
    assert!(
        events.iter().any(|e| matches!(
            &e.body,
            EventBody::BranchSwitched { branch_id, name, parent_branch_name, .. }
                if *branch_id == Some(active_branch.0)
                    && name == "experiment"
                    && parent_branch_name.as_deref() == Some("main")
        )),
        "{events:?}"
    );
}

#[tokio::test]
async fn branches_lists_active_session_first() {
    let (state, conv, _session, main_branch) = fresh_branch_state().await;
    conv.fork_and_switch(main_branch, "alt").await.unwrap();
    conv.begin_session_with_main_branch(SessionId::new())
        .await
        .unwrap();

    let (res, events) = dispatch(&state, Request::new("rq", RequestBody::Branches)).await;
    res.unwrap();
    let infos: Vec<_> = events
        .iter()
        .filter_map(|e| match &e.body {
            EventBody::BranchInfo {
                name,
                is_active_session,
                ..
            } => Some((name.as_str(), *is_active_session)),
            _ => None,
        })
        .collect();
    assert_eq!(infos, [("alt", true), ("main", true), ("main", false)]);
    assert_eq!(events.last(), Some(&done("rq")));
}

#[tokio::test]
async fn switch_replays_history_into_event_stream() {
    let (state, conv, _, main_branch) = fresh_branch_state().await;
    append_turn(&conv, main_branch, "hello", "world").await;
    conv.fork_and_switch(main_branch, "alt").await.unwrap();

    let (res, events) = dispatch(
        &state,
        Request::new(
            "rq",
            RequestBody::Switch {
                target: "alt".into(),
            },
        ),
    )
    .await;
    res.unwrap();
    assert!(
        matches!(events.first(), Some(Event { body: EventBody::BranchSwitched { name, .. }, .. }) if name == "alt"),
        "{events:?}"
    );
    assert_eq!(
        history(&events),
        [(Role::User, "hello"), (Role::Assistant, "world")]
    );
    assert_eq!(events.last(), Some(&done("rq")));
}

#[tokio::test]
async fn resume_or_new_with_huge_window_resumes_instead_of_panicking() {
    let (state, conv, _, main_branch) = fresh_branch_state().await;
    append_turn(&conv, main_branch, "hello", "world").await;

    let (res, events) = dispatch(
        &state,
        Request::new(
            "rq",
            RequestBody::ResumeOrNew {
                recency_secs: i64::MAX as u64,
            },
        ),
    )
    .await;
    res.unwrap();
    assert_eq!(
        history(&events),
        [(Role::User, "hello"), (Role::Assistant, "world")],
        "an unbounded window must keep the branch"
    );
    assert_eq!(events.last(), Some(&done("rq")));
}

#[tokio::test]
async fn undo_drops_last_turn_and_emits_count() {
    let (state, conv, _, main_branch) = fresh_branch_state().await;
    append_turn(&conv, main_branch, "first", "a").await;
    append_turn(&conv, main_branch, "second", "b").await;

    let (res, events) = dispatch(&state, Request::new("rq", RequestBody::Undo)).await;
    res.unwrap();
    let applied = events
        .iter()
        .find_map(|e| match &e.body {
            EventBody::UndoApplied {
                removed_messages,
                last_user_text,
            } => Some((*removed_messages, last_user_text.as_deref())),
            _ => None,
        })
        .expect("expected UndoApplied");
    assert_eq!(applied, (2, Some("second")));

    let remaining: Vec<_> = conv
        .load_branch(main_branch, HistoryScope::Whole)
        .await
        .unwrap()
        .rows
        .into_iter()
        .map(|r| r.message.content)
        .collect();
    assert_eq!(remaining, ["first", "a"]);
}

#[tokio::test]
async fn branch_operations_do_not_wait_for_the_model_lane() {
    let (state, _conv, _session, _branch) = fresh_branch_state().await;
    let task_run_lane = state
        .turns
        .deps
        .admission
        .task_queue
        .queue_refine()
        .granted()
        .await
        .expect("the main lane was free");
    for request in [
        Request::new("undo", RequestBody::Undo),
        Request::new("new", RequestBody::NewSession),
    ] {
        let (res, _) = tokio::time::timeout(Duration::from_secs(5), dispatch(&state, request))
            .await
            .expect("a branch operation waited behind the model lane");
        res.unwrap();
    }
    drop(task_run_lane);
}

#[tokio::test]
async fn new_session_writes_no_rows_until_the_first_message() {
    let (state, conv, session, _branch) = fresh_branch_state().await;
    let (res, events) = dispatch(&state, Request::new("rq", RequestBody::NewSession)).await;
    res.unwrap();

    let (unsaved_session, unsaved_branch) = state.session_ctx.current().await;
    assert_ne!(unsaved_session, session);
    assert_eq!(unsaved_branch, None);
    assert_eq!(
        events,
        [
            Event::new(
                "rq",
                EventBody::BranchSwitched {
                    branch_id: None,
                    session_id: unsaved_session.to_string(),
                    session_title: None,
                    name: "main".into(),
                    parent_branch_name: None,
                    fork_point_seq: None
                }
            ),
            done("rq"),
        ]
    );
    assert_eq!(conv.list_branches().await.unwrap().len(), 1);

    let (res, _) = dispatch(&state, query("q", "hello")).await;
    res.unwrap();
    state.transcript.drain_inflight().await;

    let (saved_session, saved_branch) = state.session_ctx.current().await;
    assert_eq!(saved_session, unsaved_session);
    let saved_branch = saved_branch.expect("the first message saves the session");
    assert_eq!(
        conv.current_branch(saved_session).await.unwrap(),
        Some(saved_branch)
    );
    assert_eq!(conv.list_branches().await.unwrap().len(), 2);
    let rows = conv
        .load_branch(saved_branch, HistoryScope::Whole)
        .await
        .unwrap()
        .rows;
    assert_eq!(
        rows.first().map(|row| row.message.content.as_str()),
        Some("hello")
    );
}

#[tokio::test]
async fn resume_or_new_keeps_an_unsaved_session() {
    let (state, conv, _session, _branch) = fresh_branch_state().await;
    let (res, _) = dispatch(&state, Request::new("new", RequestBody::NewSession)).await;
    res.unwrap();
    let (unsaved_session, _) = state.session_ctx.current().await;

    let (res, events) = dispatch(
        &state,
        Request::new("rq", RequestBody::ResumeOrNew { recency_secs: 0 }),
    )
    .await;
    res.unwrap();

    let (session, branch) = state.session_ctx.current().await;
    assert_eq!(session, unsaved_session);
    assert_eq!(branch, None);
    assert!(
        matches!(
            events.first(),
            Some(Event { body: EventBody::BranchSwitched { branch_id: None, session_id, .. }, .. })
                if *session_id == unsaved_session.to_string()
        ),
        "{events:?}"
    );
    assert_eq!(events.last(), Some(&done("rq")));
    assert_eq!(conv.list_branches().await.unwrap().len(), 1);
}

#[tokio::test]
async fn narration_from_a_truncated_step_is_not_persisted() {
    let backend = scripted([Step::truncated().saying("Cut off mid-")], "All done.");
    let (state, conv, _session, branch) = branch_state_with(backend, echo_tools()).await;
    let (res, _) = dispatch(&state, query("rq", "go")).await;
    res.unwrap();
    state.transcript.drain_inflight().await;

    let rows = conv
        .load_branch(branch, HistoryScope::Whole)
        .await
        .unwrap()
        .rows;
    let shape: Vec<_> = rows
        .iter()
        .map(|r| (r.message.role(), r.message.content.as_str()))
        .collect();
    assert_eq!(
        shape,
        [
            (PersistedRole::User, "go"),
            (PersistedRole::Assistant, "All done.")
        ]
    );
}

#[tokio::test]
async fn step_with_parallel_calls_persists_as_one_assistant_row() {
    let backend = scripted(
        [Step::tool_calls(vec![
            run_call("call-a", "echo a"),
            run_call("call-b", "echo b"),
        ])
        .saying("Checking both.")],
        "All done.",
    );
    let (state, conv, _session, branch) = branch_state_with(backend, echo_tools()).await;
    let (res, _) = dispatch(&state, query("rq", "go")).await;
    res.unwrap();
    state.transcript.drain_inflight().await;

    let rows = conv
        .load_branch(branch, HistoryScope::Whole)
        .await
        .unwrap()
        .rows;
    let shape_ignoring_tool_output: Vec<_> = rows
        .iter()
        .map(|r| {
            let role = r.message.role();
            let content = (role != PersistedRole::Tool).then_some(r.message.content.as_str());
            (role, content, tool_call_id(r))
        })
        .collect();
    assert_eq!(
        shape_ignoring_tool_output,
        [
            (PersistedRole::User, Some("go"), None),
            (PersistedRole::Assistant, Some("Checking both."), None),
            (PersistedRole::Tool, None, Some("call-a")),
            (PersistedRole::Tool, None, Some("call-b")),
            (PersistedRole::Assistant, Some("All done."), None),
        ]
    );

    let ids: Vec<_> = tool_calls(&rows[1])
        .iter()
        .map(|call| call.id.as_str())
        .collect();
    assert_eq!(ids, ["call-a", "call-b"]);
    assert!(tool_calls(&rows[4]).is_empty());
}

#[tokio::test]
async fn a_tool_result_is_saved_with_whether_its_call_read_this_machine() {
    let not_offered = ToolCall {
        id: "call-b".into(),
        name: "gone".into(),
        arguments: serde_json::json!({}),
    };
    let backend = scripted(
        [Step::tool_calls(vec![
            run_call("call-a", "echo a"),
            not_offered,
        ])],
        "All done.",
    );
    let (state, conv, _session, branch) = branch_state_with(backend, echo_tools()).await;
    let (res, _) = dispatch(&state, query("rq", "go")).await;
    res.unwrap();
    state.transcript.drain_inflight().await;

    let rows = conv
        .load_branch(branch, HistoryScope::Whole)
        .await
        .unwrap()
        .rows;
    let read_host: Vec<_> = rows
        .iter()
        .filter_map(|row| match &row.message.kind {
            MessageKind::Tool {
                call_id, read_host, ..
            } => Some((call_id.as_str(), *read_host)),
            MessageKind::User | MessageKind::Assistant { .. } => None,
        })
        .collect();
    assert_eq!(read_host, [("call-a", true), ("call-b", false)]);
}

fn tool_calls(row: &HistoryRow) -> &[PersistedToolCall] {
    match &row.message.kind {
        MessageKind::Assistant { tool_calls, .. } => tool_calls,
        MessageKind::User | MessageKind::Tool { .. } => &[],
    }
}

/// One thing a client is shown of a relay's sub-agents, streamed or replayed.
#[derive(Debug, PartialEq)]
enum RelayShown {
    Planned(Vec<RelayStepPlan>),
    Expanded(u32, Vec<RelayStepPlan>),
    Checked(u32, RelayStepPlan),
    Verdict(u32, RelayVerdict),
    Started(u32),
    Said(String),
    Ran {
        args: Option<Value>,
        output: String,
        exit_code: i64,
    },
    Ended(u32, RelayStepEnd),
}

/// What `events` show of a relay's sub-agents, with each reply's deltas joined.
fn relay_shown(events: &[Event]) -> Vec<RelayShown> {
    let mut shown = Vec::new();
    let mut call_args = None;
    for event in events {
        match (event.agent.as_slice(), &event.body) {
            ([], EventBody::RelayPlanned { steps }) => {
                shown.push(RelayShown::Planned(steps.clone()));
            }
            ([], EventBody::RelayMapExpanded { step, parts }) => {
                shown.push(RelayShown::Expanded(*step, parts.clone()));
            }
            ([], EventBody::RelayCheckPlanned { step, check }) => {
                shown.push(RelayShown::Checked(*step, check.clone()));
            }
            ([], EventBody::RelayCheckVerdict { check, verdict }) => {
                shown.push(RelayShown::Verdict(*check, *verdict));
            }
            ([], EventBody::RelayStepStarted { step, .. }) => {
                shown.push(RelayShown::Started(*step));
            }
            ([], EventBody::RelayStepEnded { step, end, .. }) => {
                shown.push(RelayShown::Ended(*step, end.clone()));
            }
            ([_], EventBody::Delta { text }) => match shown.last_mut() {
                Some(RelayShown::Said(said)) => said.push_str(text),
                _ => shown.push(RelayShown::Said(text.clone())),
            },
            ([_], EventBody::ToolCall { args, .. }) => call_args = Some(args.clone()),
            ([_], EventBody::ToolResult { result, .. }) => shown.push(RelayShown::Ran {
                args: call_args.take(),
                output: result.output.clone(),
                exit_code: result.exit_code.into(),
            }),
            ([_], EventBody::HistoryEntry { role, content, .. })
                if *role == Role::Assistant && !content.is_empty() =>
            {
                shown.push(RelayShown::Said(content.clone()));
            }
            (
                [_],
                EventBody::HistoryEntry {
                    role: Role::Tool,
                    content,
                    tool_args,
                    exit_code,
                    ..
                },
            ) => shown.push(RelayShown::Ran {
                args: tool_args.clone(),
                output: content.clone(),
                exit_code: exit_code.unwrap_or_default(),
            }),
            _ => {}
        }
    }
    shown
}

#[tokio::test]
async fn a_relay_turn_replays_its_sub_agent_as_streamed_and_undo_leaves_nothing_of_it() {
    let dir = tempfile::tempdir().unwrap();
    let notes = dir.path().join("notes.txt");
    std::fs::write(&notes, "buy milk").unwrap();
    let read_the_notes = run_call("c-1", "cat ../input/notes.txt | write copy.txt");
    let writing = Gate::new();
    let sub_agent = ScriptedBackend::new([Step::tool_calls([read_the_notes])
        .saying("Reading the notes.")
        .waiting_at(&writing)])
    .then_replying("The notes say to buy milk.");
    let relay_call = ToolCall {
        id: "c-relay".into(),
        name: "relay".into(),
        arguments: json!({
            "description": "test",
            "task": "say what the notes ask for",
            "inputs": [notes],
            "agent": "file_review",
        }),
    };
    let backend = Arc::new(
        ScriptedBackend::new([Step::tool_calls([relay_call])])
            .then_replying("Buy milk.")
            .handing_out([Arc::new(sub_agent) as Arc<dyn LlmBackend>]),
    );
    let mut tools = ToolRegistry::default();
    tools.register(relay_tool(&backend, dir.path()));
    let (state, conv, _session, branch) = branch_state_with(backend, Arc::new(tools)).await;

    let ((res, streamed), ()) = tokio::join!(
        dispatch(&state, query("rq", "what do the notes ask for?")),
        leave_in_out(dir.path(), &writing, &[("copy.txt", "buy milk")])
    );
    res.unwrap();
    state.transcript.drain_inflight().await;
    let switch = RequestBody::Switch {
        target: "main".into(),
    };
    let (res, replayed) = dispatch(&state, Request::new("rs", switch)).await;
    res.unwrap();

    let shown = relay_shown(&streamed);
    let [
        RelayShown::Planned(plan),
        RelayShown::Started(1),
        RelayShown::Said(narration),
        RelayShown::Ran { .. },
        RelayShown::Said(answer),
        RelayShown::Ended(1, RelayStepEnd::Answered { answer_file, .. }),
    ] = shown.as_slice()
    else {
        panic!("{shown:?}");
    };
    assert_eq!(plan.len(), 1);
    assert_eq!(
        (narration.as_str(), answer.as_str()),
        ("Reading the notes.", "The notes say to buy milk.")
    );
    assert_eq!(relay_shown(&replayed), shown);
    let kept_copy = answer_file.with_extension("out").join("copy.txt");
    assert!(answer_file.exists());
    assert_eq!(std::fs::read_to_string(&kept_copy).unwrap(), "buy milk");

    let (res, _) = dispatch(&state, Request::new("ru", RequestBody::Undo)).await;
    res.unwrap();
    assert!(conv.load_agent_runs(branch).await.unwrap().is_empty());
    assert!(!answer_file.exists());
    assert!(!kept_copy.exists());
}

#[tokio::test]
async fn a_reviewed_step_replays_each_check_with_its_verdict_and_every_answer_it_gave() {
    let dir = tempfile::tempdir().unwrap();
    let checker = |notes: &str, verdict: &str| {
        ScriptedBackend::default()
            .then_replying(notes)
            .answering_schemas(json!({ "verdict": verdict }).to_string())
    };
    let sub_agents = [
        ScriptedBackend::new([
            Step::reply("It is at line 12."),
            Step::reply("It is at line 21."),
        ]),
        checker("Line 12 is a comment.", "revise"),
        checker("Line 21 holds the write.", "accept"),
    ]
    .map(|sub_agent| Arc::new(sub_agent) as Arc<dyn LlmBackend>);
    let relay_call = ToolCall {
        id: "c-relay".into(),
        name: "relay".into(),
        arguments: json!({
            "description": "find it",
            "task": "find the write",
            "inputs": [],
            "agent": "file_review",
            "review": {"agent": "file_review", "check": "the line exists"},
        }),
    };
    let backend = Arc::new(
        ScriptedBackend::new([Step::tool_calls([relay_call])])
            .then_replying("Line 21.")
            .handing_out(sub_agents),
    );
    let mut tools = ToolRegistry::default();
    tools.register(relay_tool(&backend, dir.path()));
    let (state, _conv, _session, _branch) = branch_state_with(backend, Arc::new(tools)).await;

    let (res, streamed) = dispatch(&state, query("rq", "where is the write?")).await;
    res.unwrap();
    state.transcript.drain_inflight().await;
    let switch = RequestBody::Switch {
        target: "main".into(),
    };
    let (res, replayed) = dispatch(&state, Request::new("rs", switch)).await;
    res.unwrap();

    let shown = relay_shown(&streamed);
    let [
        RelayShown::Planned(_),
        RelayShown::Started(1),
        RelayShown::Said(first_answer),
        RelayShown::Checked(1, first_check),
        RelayShown::Started(2),
        RelayShown::Said(_),
        RelayShown::Verdict(2, RelayVerdict::Revise),
        RelayShown::Ended(2, RelayStepEnd::Answered { .. }),
        RelayShown::Said(second_answer),
        RelayShown::Checked(1, _),
        RelayShown::Started(3),
        RelayShown::Said(_),
        RelayShown::Verdict(3, RelayVerdict::Accept),
        RelayShown::Ended(3, RelayStepEnd::Answered { .. }),
        RelayShown::Ended(1, RelayStepEnd::Answered { .. }),
    ] = shown.as_slice()
    else {
        panic!("{shown:?}");
    };
    assert_eq!(
        (first_answer.as_str(), second_answer.as_str()),
        ("It is at line 12.", "It is at line 21.")
    );
    assert_eq!(
        (first_check.task.as_str(), first_check.after.as_slice()),
        ("the line exists", &[1][..])
    );
    let replayed = relay_shown(&replayed);
    let [
        RelayShown::Planned(_),
        RelayShown::Checked(1, _),
        RelayShown::Checked(1, _),
        RelayShown::Started(1),
        RelayShown::Said(_),
        RelayShown::Said(_),
        RelayShown::Ended(1, RelayStepEnd::Answered { .. }),
        RelayShown::Started(2),
        RelayShown::Said(_),
        RelayShown::Verdict(2, RelayVerdict::Revise),
        RelayShown::Ended(2, RelayStepEnd::Answered { .. }),
        RelayShown::Started(3),
        RelayShown::Said(_),
        RelayShown::Verdict(3, RelayVerdict::Accept),
        RelayShown::Ended(3, RelayStepEnd::Answered { .. }),
    ] = replayed.as_slice()
    else {
        panic!("{replayed:?}");
    };
}

/// A run that answered with `reply` after a `relay` call of its own that started `own`.
fn answered_run(reply: &str, own: Vec<PersistedAgentRun>) -> PersistedAgentRun {
    let outcome = ToolOutcome {
        exit_code: 0,
        duration_ms: 5,
    };
    let message = |message, agent_runs| RunMessage {
        message,
        created_at: DateTime::UNIX_EPOCH,
        trace: ToolTrace {
            agent_runs,
            ..ToolTrace::default()
        },
    };
    let mut messages = vec![message(PersistedMessage::user("the task"), Vec::new())];
    if !own.is_empty() {
        let relayed = PersistedMessage::tool_result("its report", "c-own", "relay", outcome, false);
        messages.push(message(relayed, own));
    }
    messages.push(message(
        PersistedMessage::assistant_text(reply, None),
        Vec::new(),
    ));
    PersistedAgentRun {
        kind: RunKind::Step,
        description: reply.into(),
        task: "the task".into(),
        agent: "file_review".into(),
        after: Vec::new(),
        record: Some(AgentRunRecord {
            end: RelayStepEnd::Answered {
                answer_file: "/data/relay.txt".into(),
                reused: false,
            },
            duration_ms: 9,
            tokens: None,
            messages,
            summary: None,
            handed_on: None,
        }),
    }
}

#[tokio::test]
async fn a_stored_relay_replays_the_runs_its_sub_agents_started_under_the_path_to_each() {
    let (state, conv, _session, branch) = fresh_branch_state().await;
    let turn = conv
        .begin_turn(branch, PersistedMessage::user("review it"))
        .await
        .unwrap()
        .turn;
    let outcome = ToolOutcome {
        exit_code: 0,
        duration_ms: 40,
    };
    let relayed = PersistedMessage::tool_result("the report", "c-1", "relay", outcome, false);
    let runs = vec![
        answered_run("Skipped.", Vec::new()),
        answered_run("Outer.", vec![answered_run("Inner.", Vec::new())]),
    ];
    let trace = ToolTrace {
        agent_runs: runs,
        ..ToolTrace::default()
    };
    conv.append_tool_result(branch, turn, relayed, trace)
        .await
        .unwrap();

    let switch = RequestBody::Switch {
        target: "main".into(),
    };
    let (res, replayed) = dispatch(&state, Request::new("rs", switch)).await;
    res.unwrap();

    let relayed: Vec<(Vec<u32>, String)> = replayed
        .iter()
        .filter_map(|event| {
            let shown = match &event.body {
                EventBody::RelayPlanned { steps } => format!("planned {}", steps.len()),
                EventBody::RelayStepStarted { step, sub_agent } => {
                    format!("started {step} as {sub_agent}")
                }
                EventBody::RelayStepEnded { step, .. } => format!("ended {step}"),
                EventBody::HistoryEntry { content, .. } => content.clone(),
                _ => return None,
            };
            let path = event.agent.iter().map(|agent| agent.0).collect();
            Some((path, shown))
        })
        .skip(2)
        .collect();
    let expected = [
        (vec![], "planned 2"),
        (vec![], "started 1 as 1"),
        (vec![1], "Skipped."),
        (vec![], "ended 1"),
        (vec![], "started 2 as 2"),
        (vec![2], "its report"),
        (vec![2], "planned 1"),
        (vec![2], "started 1 as 1"),
        (vec![2, 1], "Inner."),
        (vec![2], "ended 1"),
        (vec![2], "Outer."),
        (vec![], "ended 2"),
    ]
    .map(|(path, shown)| (path, shown.to_string()));
    assert_eq!(relayed, expected);
}

#[tokio::test]
async fn a_relay_with_a_join_replays_the_plan_it_streamed() {
    let dir = tempfile::tempdir().unwrap();
    let sub_agents = ["Prices found.", "Reviews found.", "Compared."].map(|answer| {
        Arc::new(ScriptedBackend::default().then_replying(answer)) as Arc<dyn LlmBackend>
    });
    let step = |task: &str, after: Value| json!({"description": task, "task": task, "inputs": [], "agent": "file_review", "after": after});
    let relay_call = ToolCall {
        id: "c-relay".into(),
        name: "relay".into(),
        arguments: json!({"steps": [
            step("find the prices", json!([])),
            step("find the reviews", json!([])),
            step("compare them", json!([1, 2])),
        ]}),
    };
    let backend = Arc::new(
        ScriptedBackend::new([Step::tool_calls([relay_call])])
            .then_replying("Compared.")
            .handing_out(sub_agents),
    );
    let mut tools = ToolRegistry::default();
    tools.register(relay_tool(&backend, dir.path()));
    let (state, _conv, _session, _branch) = branch_state_with(backend, Arc::new(tools)).await;

    let (res, streamed) = dispatch(&state, query("rq", "which is the better buy?")).await;
    res.unwrap();
    state.transcript.drain_inflight().await;
    let switch = RequestBody::Switch {
        target: "main".into(),
    };
    let (res, replayed) = dispatch(&state, Request::new("rs", switch)).await;
    res.unwrap();

    let shown = relay_shown(&streamed);
    let Some(RelayShown::Planned(plan)) = shown.first() else {
        panic!("{shown:?}");
    };
    let after: Vec<&[u32]> = plan.iter().map(|step| step.after.as_slice()).collect();
    assert_eq!(after, [&[][..], &[], &[1, 2]]);
    assert_eq!(relay_shown(&replayed), shown);
}

#[tokio::test]
async fn a_relay_with_a_map_replays_the_parts_it_streamed() {
    let dir = tempfile::tempdir().unwrap();
    let sub_agents = ["One.", "Two.", "Three.", "One and two.", "All three."].map(|answer| {
        Arc::new(ScriptedBackend::default().then_replying(answer)) as Arc<dyn LlmBackend>
    });
    let relay_call = ToolCall {
        id: "c-relay".into(),
        name: "relay".into(),
        arguments: json!({
            "description": "sum up",
            "task": "summarise the chapter",
            "agent": "file_review",
            "over": ["chapter one", "chapter two", "chapter three"],
            "join": "merge the summaries",
        }),
    };
    let backend = Arc::new(
        ScriptedBackend::new([Step::tool_calls([relay_call])])
            .then_replying("Summed up.")
            .handing_out(sub_agents),
    );
    let mut tools = ToolRegistry::default();
    tools.register(relay_tool(&backend, dir.path()));
    let (state, _conv, _session, _branch) = branch_state_with(backend, Arc::new(tools)).await;

    let (res, streamed) = dispatch(&state, query("rq", "what is the book about?")).await;
    res.unwrap();
    state.transcript.drain_inflight().await;
    let switch = RequestBody::Switch {
        target: "main".into(),
    };
    let (res, replayed) = dispatch(&state, Request::new("rs", switch)).await;
    res.unwrap();

    let shown = relay_shown(&streamed);
    let [
        RelayShown::Planned(plan),
        RelayShown::Expanded(1, parts),
        ..,
        RelayShown::Ended(1, RelayStepEnd::Answered { .. }),
    ] = shown.as_slice()
    else {
        panic!("{shown:?}");
    };
    let [map] = plan.as_slice() else {
        panic!("{plan:?}");
    };
    assert!(map.map.is_some(), "{map:?}");
    assert_eq!(parts.len(), 5);
    assert_eq!(relay_shown(&replayed), shown);
}
