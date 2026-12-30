use std::path::{Path, PathBuf};

use assistd_ipc::{
    ConfirmSource, EventBody, Handoff, Hello, PlanVerdict, Question, QuestionAnswer, RequestBody,
    TaskName, TaskRunId, TaskRunState,
};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
use tokio::net::UnixListener;
use tokio::task::JoinHandle;

use super::*;

fn test_app() -> (App, mpsc::Receiver<ChatEvent>) {
    test_app_at(PathBuf::from("/tmp/assistd-test-nonexistent.sock"))
}

fn test_app_at(socket: PathBuf) -> (App, mpsc::Receiver<ChatEvent>) {
    let (tx, rx) = mpsc::channel::<ChatEvent>(16);
    let ipc = Arc::new(IpcClient::with_path(socket));
    let app = App::new(
        ipc,
        tx,
        "test-model".into(),
        true,
        false,
        None,
        PathBuf::from("/tmp/assistd-test-nonexistent.toml"),
    );
    (app, rx)
}

fn typed(c: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE)
}

fn delta(text: &str) -> Event {
    Event::new("r", EventBody::Delta { text: text.into() })
}

fn done() -> Event {
    Event::new("r", EventBody::Done)
}

fn delta_for(id: &str, text: &str) -> Event {
    Event::new(id, EventBody::Delta { text: text.into() })
}

fn transcription_for(id: &str, text: &str) -> Event {
    Event::new(id, EventBody::Transcription { text: text.into() })
}

fn rendered(app: &mut App) -> Vec<String> {
    let (lines, _) = app.output.render_view(80, 80, &Theme::default());
    lines
        .iter()
        .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
        .collect()
}

fn line_index(lines: &[String], needle: &str) -> usize {
    lines
        .iter()
        .position(|l| l.contains(needle))
        .unwrap_or_else(|| panic!("{needle:?} missing from {lines:#?}"))
}

fn start_typed_turn(app: &mut App, id: &str, prompt: &str) {
    app.begin_turn(prompt, Vec::new());
    app.active_reply = Some(ActiveReply {
        id: id.into(),
        writer: None,
        drawn: true,
    });
}

fn reply(event: Event) -> ChatEvent {
    ChatEvent::Wire {
        stream: WireStream::Reply,
        event,
    }
}

fn status(event: Event) -> ChatEvent {
    ChatEvent::Wire {
        stream: WireStream::Status,
        event,
    }
}

/// Accept one dialog connection, greet it, read its request line, then stream
/// `events` back after a pause in which the query driver sees its writer
/// channel close with nothing readable.
fn mock_daemon(socket: &Path, events: Vec<Event>) -> JoinHandle<()> {
    let listener = UnixListener::bind(socket).unwrap();
    tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let (read, mut write) = stream.into_split();
        let mut reader = tokio::io::BufReader::new(read);
        let hello = serde_json::to_string(&Hello::current()).unwrap();
        write.write_all((hello + "\n").as_bytes()).await.unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        for ev in events {
            let mut out = serde_json::to_string(&ev).unwrap();
            out.push('\n');
            write.write_all(out.as_bytes()).await.unwrap();
        }
    })
}

#[test]
fn branch_wire_error_releases_the_in_flight_op() {
    let (mut app, _rx) = test_app();
    app.reply_started_at = Some(Instant::now());
    app.in_flight_branch_op = Some(BranchOp::Fork);
    app.on_chat_event(ChatEvent::WireError {
        stream: WireStream::Branch,
        message: "branch connect: no such file".into(),
    });
    assert!(app.in_flight_branch_op.is_none());
    assert!(app.generating(), "a branch failure must not end the reply");
}

#[test]
fn status_stream_done_does_not_end_the_reply() {
    let (mut app, _rx) = test_app();
    app.reply_started_at = Some(Instant::now());
    app.on_chat_event(reply(delta("hi")));
    app.on_chat_event(status(done()));
    assert!(app.generating());
    app.on_chat_event(reply(done()));
    assert!(!app.generating());
}

#[test]
fn voice_turn_spoken_over_a_typed_reply_waits_its_turn() {
    let (mut app, _rx) = test_app();
    start_typed_turn(&mut app, "typed", "typed question");
    app.on_chat_event(reply(delta_for("typed", "typed ")));
    app.on_chat_event(reply(transcription_for("voice", "spoken question")));
    app.on_chat_event(reply(delta_for("typed", "answer")));
    let lines = rendered(&mut app);
    assert!(
        lines.iter().any(|l| l.contains("typed answer")),
        "the transcript must not split the typed block: {lines:#?}",
    );

    app.on_chat_event(reply(Event::new("typed", EventBody::Done)));
    assert!(!app.generating());

    app.on_chat_event(reply(delta_for("voice", "spoken answer")));
    assert!(
        app.generating(),
        "the voice turn runs once the typed one ends"
    );
    let lines = rendered(&mut app);
    let typed = line_index(&lines, "typed answer");
    let spoken_q = line_index(&lines, "spoken question");
    let spoken_a = line_index(&lines, "spoken answer");
    assert!(typed < spoken_q, "transcript must not split the reply");
    assert!(spoken_q < spoken_a);

    app.on_chat_event(reply(Event::new("voice", EventBody::Done)));
    assert!(!app.generating());
}

#[test]
fn another_turns_terminal_events_leave_the_owner_alone() {
    let (mut app, _rx) = test_app();
    start_typed_turn(&mut app, "typed", "typed question");
    app.on_chat_event(reply(delta_for("typed", "half ")));

    app.on_chat_event(reply(Event::new("other", EventBody::Done)));
    assert!(app.generating(), "a foreign Done must not end the reply");
    app.on_chat_event(reply(Event::new(
        "other",
        EventBody::Error {
            message: "voice turn rejected".into(),
        },
    )));
    assert!(app.generating(), "a foreign Error must not end the reply");
    assert_eq!(app.notice(), Some("voice turn rejected"));

    app.on_chat_event(reply(delta_for("typed", "written")));
    let lines = rendered(&mut app);
    assert!(
        lines.iter().any(|l| l.contains("half written")),
        "the owner's block stayed open: {lines:#?}",
    );
}

#[test]
fn a_transcript_is_dropped_when_its_turn_never_runs() {
    let (mut app, _rx) = test_app();
    start_typed_turn(&mut app, "typed", "typed question");
    app.on_chat_event(reply(transcription_for("voice", "spoken question")));
    app.on_chat_event(reply(Event::new(
        "voice",
        EventBody::Error {
            message: "no capacity".into(),
        },
    )));
    app.on_chat_event(reply(Event::new("typed", EventBody::Done)));

    app.on_chat_event(reply(delta_for("later", "unrelated")));
    let lines = rendered(&mut app);
    assert!(
        !lines.iter().any(|l| l.contains("spoken question")),
        "a turn that never ran must not replay its transcript: {lines:#?}",
    );
}

#[test]
fn bus_turn_from_another_client_renders_with_its_transcript() {
    let (mut app, _rx) = test_app();
    app.on_chat_event(ChatEvent::Bus(transcription_for("ptt", "spoken question")));
    app.on_chat_event(ChatEvent::Bus(delta_for("ptt", "spoken answer")));
    assert!(app.generating());
    let lines = rendered(&mut app);
    assert!(line_index(&lines, "spoken question") < line_index(&lines, "spoken answer"));

    app.on_chat_event(ChatEvent::Bus(Event::new("ptt", EventBody::Done)));
    assert!(!app.generating());
}

#[tokio::test]
async fn losing_the_bus_mid_turn_frees_the_input_but_keeps_this_chats_own_reply() {
    let (mut app, _rx) = test_app();
    app.on_chat_event(ChatEvent::Bus(transcription_for("ptt", "spoken question")));
    app.on_chat_event(ChatEvent::Bus(delta_for("ptt", "spoken answer")));
    app.on_chat_event(ChatEvent::BusLost);
    assert!(
        !app.generating(),
        "a bus turn's Done cannot arrive once the bus is gone"
    );

    app.type_ahead = TypeAheadGuard::default();
    for c in "typed question".chars() {
        app.on_key(typed(c));
    }
    app.on_key(key(KeyCode::Enter));
    assert!(app.generating(), "the next submit must start a query");

    app.on_chat_event(ChatEvent::BusLost);
    assert!(
        app.generating(),
        "the chat's own query stream still carries its reply"
    );
}

#[test]
fn a_queued_reply_says_what_it_waits_behind_until_its_turn_has_the_model() {
    let (mut app, _rx) = test_app();
    start_typed_turn(&mut app, "typed", "typed question");
    app.on_chat_event(reply(Event::new("typed", EventBody::Queued { behind: 2 })));
    assert_eq!(app.queued_behind, Some(2));

    let model_request = EventBody::ContextSize {
        tokens: 10,
        total: 10,
    };
    app.on_chat_event(reply(Event::new("typed", model_request)));
    assert_eq!(app.queued_behind, None);
    assert!(app.generating());
}

#[test]
fn bus_copies_of_this_chats_query_are_ignored() {
    let (mut app, _rx) = test_app();
    app.remember_own_turn("typed");
    start_typed_turn(&mut app, "typed", "typed question");
    app.on_chat_event(reply(delta_for("typed", "answer")));
    app.on_chat_event(ChatEvent::Bus(delta_for("typed", "echo")));
    app.on_chat_event(ChatEvent::Bus(Event::new("typed", EventBody::Done)));

    assert!(
        app.generating(),
        "only the dialog's own Done ends the reply"
    );
    let lines = rendered(&mut app);
    assert!(
        !lines.iter().any(|l| l.contains("echo")),
        "the bus copy must not be drawn twice: {lines:#?}",
    );
}

#[test]
fn bus_terminal_events_of_unseen_requests_are_ignored() {
    let (mut app, _rx) = test_app();
    app.on_chat_event(ChatEvent::Bus(Event::new("poll", EventBody::Done)));
    app.on_chat_event(ChatEvent::Bus(Event::new(
        "wake",
        EventBody::Error {
            message: "already active".into(),
        },
    )));
    assert!(app.active_reply.is_none());
    assert_eq!(app.notice(), None);
}

#[tokio::test]
async fn query_driver_outlives_its_writer_channel() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("mock.sock");
    let server = mock_daemon(&socket, vec![delta("hi"), done()]);

    let (mut app, mut rx) = test_app_at(socket);
    app.spawn_query("hi".into(), Vec::new(), None);
    app.active_reply = None;

    let mut terminal = false;
    while !terminal {
        match tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("query driver stalled once the writer channel closed")
        {
            Some(ChatEvent::Wire { event, .. }) => terminal = event.is_terminal(),
            other => panic!("unexpected chat event: {other:?}"),
        }
    }
    server.await.unwrap();
}

#[tokio::test]
async fn capabilities_are_refetched_only_when_the_model_comes_up() {
    let (mut app, _rx) = test_app();
    let presence = |state| status(Event::new("p", EventBody::Presence { state }));
    app.on_chat_event(presence(PresenceState::Active));
    assert!(app.tasks.is_empty(), "first report is not a transition");
    app.on_chat_event(presence(PresenceState::Active));
    assert!(app.tasks.is_empty(), "still active");
    app.on_chat_event(presence(PresenceState::Waking));
    assert!(app.tasks.is_empty(), "not up yet");
    app.on_chat_event(presence(PresenceState::Active));
    assert_eq!(app.tasks.len(), 1, "came up from waking");
}

fn open_prompt_offering(app: &mut App, always_allow: Vec<String>) {
    app.open_confirmation(
        "c1".into(),
        ConfirmationRequest {
            tool: "bash".into(),
            terms: Vec::new(),
            script: "rm -rf /tmp/junk".into(),
            matched_pattern: "rm -rf".into(),
            always: AlwaysAllow::for_good(always_allow),
            source: ConfirmSource::Main,
        },
    );
}

/// An app with an open prompt offering "always" for `always_allow`, whose
/// answers land on the returned writer.
fn app_with_prompt(
    always_allow: Vec<String>,
) -> (App, mpsc::Receiver<ChatEvent>, mpsc::Receiver<Request>) {
    let (mut app, rx) = test_app();
    let (writer_tx, writer_rx) = mpsc::channel(4);
    app.active_reply = Some(ActiveReply {
        id: "r".into(),
        writer: Some(writer_tx),
        drawn: true,
    });
    open_prompt_offering(&mut app, always_allow);
    app.type_ahead = TypeAheadGuard::default();
    (app, rx, writer_rx)
}

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

/// The `(allow, always)` of the next answer on the writer, which must carry no message.
async fn confirm_answer(writer_rx: &mut mpsc::Receiver<Request>) -> (bool, bool) {
    let (allow, always, message) = confirm_response(writer_rx).await;
    assert_eq!(message, None);
    (allow, always)
}

/// The `(allow, always, message)` of the next answer on the writer.
async fn confirm_response(writer_rx: &mut mpsc::Receiver<Request>) -> (bool, bool, Option<String>) {
    match tokio::time::timeout(Duration::from_secs(5), writer_rx.recv()).await {
        Ok(Some(Request {
            body:
                RequestBody::ConfirmResponse {
                    confirm_id,
                    allow,
                    always,
                    message,
                },
            ..
        })) => {
            assert_eq!(confirm_id, "c1");
            (allow, always, message)
        }
        other => panic!("expected a ConfirmResponse, got {other:?}"),
    }
}

#[tokio::test]
async fn a_typed_message_denies_the_prompt_and_is_sent_only_from_its_own_row() {
    let (mut app, _rx, mut writer_rx) = app_with_prompt(Vec::new());
    for ev in "3y 1".chars().map(typed).chain([key(KeyCode::Enter)]) {
        app.on_key(ev);
    }
    assert_eq!(
        confirm_response(&mut writer_rx).await,
        (false, false, Some("y 1".to_string()))
    );

    let (mut app, _rx, mut writer_rx) = app_with_prompt(Vec::new());
    for ev in [
        typed('3'),
        typed('o'),
        key(KeyCode::Up),
        key(KeyCode::Up),
        key(KeyCode::Enter),
    ] {
        app.on_key(ev);
    }
    assert_eq!(confirm_answer(&mut writer_rx).await, (true, false));
}

#[tokio::test]
async fn prompt_answers_match_the_numbered_choices_on_screen() {
    let offering_cargo = || vec!["cargo".to_string()];
    for (always_allow, keys, expected) in [
        (Vec::new(), vec![key(KeyCode::Enter)], (true, false)),
        (Vec::new(), vec![typed('1')], (true, false)),
        (Vec::new(), vec![typed('2')], (false, false)),
        (
            Vec::new(),
            vec![key(KeyCode::Down), key(KeyCode::Enter)],
            (false, false),
        ),
        (
            Vec::new(),
            vec![typed('3'), key(KeyCode::Enter)],
            (false, false),
        ),
        (offering_cargo(), vec![key(KeyCode::Enter)], (true, false)),
        (offering_cargo(), vec![typed('2')], (true, true)),
        (offering_cargo(), vec![typed('3')], (false, false)),
        (
            offering_cargo(),
            vec![key(KeyCode::Down), key(KeyCode::Enter)],
            (true, true),
        ),
        (offering_cargo(), vec![key(KeyCode::Esc)], (false, false)),
        (
            offering_cargo(),
            vec![KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)],
            (false, false),
        ),
    ] {
        let (mut app, _rx, mut writer_rx) = app_with_prompt(always_allow.clone());
        for ev in &keys {
            app.on_key(*ev);
        }
        assert!(app.confirmation.is_none(), "{always_allow:?} {keys:?}");
        assert_eq!(
            confirm_answer(&mut writer_rx).await,
            expected,
            "{always_allow:?} {keys:?}"
        );
    }
}

#[tokio::test]
async fn keys_typed_as_a_prompt_opens_go_to_the_input_line_instead_of_answering() {
    let (mut app, _rx) = test_app();
    let (writer_tx, mut writer_rx) = mpsc::channel(4);
    app.active_reply = Some(ActiveReply {
        id: "r".into(),
        writer: Some(writer_tx),
        drawn: true,
    });
    open_prompt_offering(&mut app, Vec::new());
    for ev in [typed('s'), typed('1'), key(KeyCode::Enter), typed('2')] {
        app.on_key(ev);
    }
    assert!(app.confirmation.is_some(), "type-ahead answered the prompt");
    assert!(writer_rx.try_recv().is_err());
    assert_eq!(app.input.buffer(), "s12");

    app.on_key(key(KeyCode::Esc));
    assert!(app.confirmation.is_none(), "Esc always declines");
    assert_eq!(confirm_answer(&mut writer_rx).await, (false, false));

    app.on_chat_event(reply(Event::new(
        "r",
        EventBody::PlanReview {
            review_id: "v".into(),
            plan: "1. tidy".into(),
        },
    )));
    app.on_key(key(KeyCode::Enter));
    app.on_key(typed('1'));
    assert!(app.plan_review.is_some(), "type-ahead accepted the plan");
    assert!(writer_rx.try_recv().is_err());
}

#[tokio::test]
async fn prompt_swallows_typing_without_answering() {
    let (mut app, _rx, mut writer_rx) = app_with_prompt(vec!["cargo".into()]);
    for c in ['y', 'a', 'x', '0', '5'] {
        app.on_key(typed(c));
    }
    app.on_key(key(KeyCode::Tab));
    assert!(app.confirmation.as_ref().is_some_and(|p| p.expanded));
    assert!(app.input.buffer().is_empty());
    assert!(writer_rx.try_recv().is_err());
}

#[tokio::test]
async fn shift_tab_switches_the_open_turn_to_accept_edits_without_answering_its_prompt() {
    let (mut app, _rx, mut writer_rx) = app_with_prompt(Vec::new());
    app.on_key(key(KeyCode::BackTab));
    assert_eq!(app.mode, ChatMode::Act(PermissionMode::AcceptEdits));
    assert!(app.confirmation.is_some(), "the shown prompt stays open");
    match tokio::time::timeout(Duration::from_secs(5), writer_rx.recv()).await {
        Ok(Some(Request {
            body: RequestBody::SetPermissionMode { mode, .. },
            ..
        })) => {
            assert_eq!(mode, PermissionMode::AcceptEdits);
        }
        other => panic!("expected SetPermissionMode, got {other:?}"),
    }
}

#[test]
fn shift_tab_offers_auto_only_when_the_daemon_allows_it_and_ends_in_plan_mode() {
    let (mut app, _rx) = test_app();
    let cycle = |app: &mut App, presses: usize| {
        (0..presses)
            .map(|_| {
                app.on_key(key(KeyCode::BackTab));
                app.mode
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        cycle(&mut app, 3),
        [
            ChatMode::Act(PermissionMode::AcceptEdits),
            ChatMode::Plan,
            ChatMode::Act(PermissionMode::Manual)
        ]
    );
    app.offer_auto_mode(true);
    assert_eq!(
        cycle(&mut app, 4),
        [
            ChatMode::Act(PermissionMode::AcceptEdits),
            ChatMode::Act(PermissionMode::Auto),
            ChatMode::Plan,
            ChatMode::Act(PermissionMode::Manual)
        ]
    );
    app.mode = ChatMode::Act(PermissionMode::Auto);
    app.offer_auto_mode(false);
    assert_eq!(app.mode, ChatMode::Act(PermissionMode::Manual));
}

/// The verdict the open plan review sent on the reply's connection.
async fn sent_verdict(writer_rx: &mut mpsc::Receiver<Request>) -> PlanVerdict {
    match tokio::time::timeout(Duration::from_secs(5), writer_rx.recv()).await {
        Ok(Some(Request {
            body: RequestBody::PlanVerdict { verdict, .. },
            ..
        })) => verdict,
        other => panic!("expected PlanVerdict, got {other:?}"),
    }
}

#[tokio::test]
async fn a_plan_is_sent_back_with_typed_feedback_or_accepted_into_its_mode() {
    let (mut app, _rx) = test_app();
    let (writer_tx, mut writer_rx) = mpsc::channel(4);
    app.active_reply = Some(ActiveReply {
        id: "r".into(),
        writer: Some(writer_tx),
        drawn: true,
    });
    let review = |app: &mut App| {
        app.on_chat_event(reply(Event::new(
            "r",
            EventBody::PlanReview {
                review_id: "v".into(),
                plan: "1. tidy".into(),
            },
        )));
        app.type_ahead = TypeAheadGuard::default();
    };
    review(&mut app);
    assert_eq!(app.mode, ChatMode::Plan);
    for c in "skip it".chars() {
        app.on_key(typed(c));
    }
    app.on_key(key(KeyCode::Enter));
    assert_eq!(
        sent_verdict(&mut writer_rx).await,
        PlanVerdict::KeepPlanning {
            feedback: Some("skip it".into())
        }
    );
    assert_eq!(app.mode, ChatMode::Plan);
    review(&mut app);
    for c in "1 is wrong".chars() {
        app.on_key(typed(c));
    }
    assert!(writer_rx.try_recv().is_err(), "a digit accepted the plan");
    assert_eq!(app.mode, ChatMode::Plan);
    app.on_key(key(KeyCode::Enter));
    assert_eq!(
        sent_verdict(&mut writer_rx).await,
        PlanVerdict::KeepPlanning {
            feedback: Some("1 is wrong".into())
        }
    );
    review(&mut app);
    app.on_key(key(KeyCode::Enter));
    assert_eq!(
        sent_verdict(&mut writer_rx).await,
        PlanVerdict::KeepPlanning { feedback: None }
    );
    review(&mut app);
    app.on_key(key(KeyCode::Up));
    app.on_key(typed('1'));
    assert_eq!(
        sent_verdict(&mut writer_rx).await,
        PlanVerdict::Accept {
            mode: PermissionMode::AcceptEdits
        }
    );
    assert_eq!(app.mode, ChatMode::Act(PermissionMode::AcceptEdits));
    assert!(app.plan_review.is_none());
}

/// The answers the open questions sent on the reply's connection.
async fn sent_answers(writer_rx: &mut mpsc::Receiver<Request>) -> Vec<QuestionAnswer> {
    match tokio::time::timeout(Duration::from_secs(5), writer_rx.recv()).await {
        Ok(Some(Request {
            body: RequestBody::AnswerQuestions { raise_id, answers },
            ..
        })) => {
            assert_eq!(raise_id, "q");
            answers
        }
        other => panic!("expected AnswerQuestions, got {other:?}"),
    }
}

#[tokio::test]
async fn answers_are_sent_from_the_submit_page_as_last_changed_and_esc_skips_the_rest() {
    let (mut app, _rx) = test_app();
    let (writer_tx, mut writer_rx) = mpsc::channel(4);
    app.active_reply = Some(ActiveReply {
        id: "r".into(),
        writer: Some(writer_tx),
        drawn: true,
    });
    let ask = |app: &mut App| {
        let question = |text: &str, options: [&str; 2]| Question {
            text: text.into(),
            options: options.map(String::from).into(),
        };
        app.on_chat_event(reply(Event::new(
            "r",
            EventBody::Questions {
                raise_id: "q".into(),
                questions: vec![
                    question("Which branch?", ["main", "develop"]),
                    question("Which tag?", ["v1", "v2"]),
                ],
            },
        )));
        app.type_ahead = TypeAheadGuard::default();
    };
    let answered = |text: &str| QuestionAnswer::Answered { text: text.into() };

    ask(&mut app);
    app.on_key(typed('2'));
    app.on_key(typed('3'));
    app.on_key(key(KeyCode::Enter));
    let shown = app.question.as_ref().and_then(|q| q.shown_question());
    assert_eq!(
        shown.map(|(number, _)| number),
        Some(2),
        "nothing was typed to answer with"
    );
    for c in "v2 beta".chars() {
        app.on_key(typed(c));
    }
    app.on_key(key(KeyCode::Enter));
    assert!(
        writer_rx.try_recv().is_err(),
        "sent before it was submitted"
    );
    app.on_key(key(KeyCode::Left));
    app.on_key(key(KeyCode::Left));
    app.on_key(typed('1'));
    app.on_key(key(KeyCode::Right));
    app.on_key(key(KeyCode::Enter));
    assert_eq!(
        sent_answers(&mut writer_rx).await,
        [answered("main"), answered("v2 beta")]
    );
    assert!(app.question.is_none());

    ask(&mut app);
    app.on_key(typed('2'));
    app.on_key(key(KeyCode::Esc));
    assert_eq!(
        sent_answers(&mut writer_rx).await,
        [answered("develop"), QuestionAnswer::Skipped]
    );
}

#[tokio::test]
async fn second_prompt_is_denied_while_one_is_open() {
    let (mut app, _rx, mut writer_rx) = app_with_prompt(Vec::new());
    open_prompt_offering(&mut app, Vec::new());
    assert_eq!(confirm_answer(&mut writer_rx).await, (false, false));
    assert!(app.confirmation.is_some(), "the first prompt stays open");
}

#[test]
fn prompt_closes_when_the_turn_ends() {
    let (mut app, _rx) = test_app();
    app.on_chat_event(reply(delta("hi")));
    open_prompt_offering(&mut app, Vec::new());
    app.on_chat_event(reply(done()));
    assert!(
        app.confirmation.is_none(),
        "a finished turn cannot be answered"
    );
}

#[test]
fn tool_call_then_result_creates_one_block_with_command() {
    let (mut app, _rx) = test_app();
    app.on_chat_event(reply(Event::new(
        "c1",
        EventBody::ToolCall {
            name: "run".into(),
            args: serde_json::json!({"command": "ls /tmp"}),
        },
    )));
    let running = rendered(&mut app);
    assert!(running.contains(&"▎ $ ls /tmp".to_string()), "{running:#?}");
    assert!(
        running.contains(&"▎ running… (0s)".to_string()),
        "{running:#?}"
    );
    app.on_chat_event(reply(Event::new(
        "c1",
        EventBody::ToolResult {
            name: "run".into(),
            result: assistd_ipc::ToolReport {
                output: "a\nb\n[exit:0 | 5ms]".into(),
                duration_ms: 5,
                ..assistd_ipc::ToolReport::default()
            },
        },
    )));
    let lines = rendered(&mut app);
    assert!(!lines.iter().any(|l| l.contains("running…")), "{lines:#?}");
    assert_eq!(lines.iter().filter(|l| l.contains("$ ls /tmp")).count(), 1);
    assert!(lines.contains(&"▎ $ ls /tmp".to_string()), "{lines:#?}");
    assert!(
        lines.iter().any(|l| l.ends_with("[exit:0 | 5ms]")),
        "{lines:#?}"
    );
}

fn type_str(app: &mut App, s: &str) {
    for c in s.chars() {
        app.on_key(typed(c));
    }
}

#[test]
fn tab_accepts_selection_and_fills_buffer() {
    let (mut app, _rx) = test_app();
    type_str(&mut app, "/f");
    app.on_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
    assert_eq!(app.input.buffer(), "/fork");
    assert!(app.completion_suggestions().is_empty());
}

fn picker_entry(name: &str, session: &str, title: &str, active: bool) -> BranchListEntry {
    BranchListEntry {
        name: name.into(),
        parent_branch_name: None,
        fork_point_seq: None,
        message_count: 0,
        is_current_in_session: active,
        is_active_session: active,
        session_short: session.into(),
        session_title: Some(title.into()),
        last_active_at: None,
        task_run: None,
    }
}

#[test]
fn resume_search_targets_the_selected_match_not_the_unfiltered_row() {
    let (mut app, _rx) = test_app();
    app.branches_buffer = vec![
        picker_entry("main", "aaaaaaaa", "Cat names", false),
        picker_entry("main", "bbbbbbbb", "Tax return", true),
        picker_entry("fix", "cccccccc", "Tax return", false),
    ];
    app.in_flight_branch_op = Some(BranchOp::ResumePicker);
    app.on_chat_event(ChatEvent::Wire {
        stream: WireStream::Branch,
        event: done(),
    });
    let target = |app: &App| match &app.panel {
        Some(Panel::Resume(picker)) => picker.current_target(),
        _ => None,
    };
    assert_eq!(target(&app).as_deref(), Some("bbbbbbbb/main"));
    type_str(&mut app, "TAX fi");
    assert_eq!(target(&app).as_deref(), Some("cccccccc/fix"));
    app.on_key(key(KeyCode::Down));
    assert_eq!(target(&app).as_deref(), Some("cccccccc/fix"));
}

fn suggested(app: &App) -> Vec<&str> {
    app.completion_suggestions()
        .iter()
        .map(|suggestion| suggestion.label.as_str())
        .collect()
}

fn offered(name: &str, reads_files: bool) -> OfferedAgent {
    OfferedAgent {
        name: name.into(),
        description: "When to pick it.".into(),
        reads_files,
    }
}

#[test]
fn a_mention_hands_the_message_to_its_agent_with_the_paths_it_names() {
    let (app, _rx) = test_app();
    let app = app.with_agents(vec![
        offered("rust_review", true),
        offered("web_research", false),
    ]);

    assert_eq!(
        app.handoff_named_by("check @~/app/src with @rust_review and @/etc/hosts"),
        Ok(Some(Handoff {
            agent: "rust_review".into(),
            inputs: vec!["~/app/src".into(), "/etc/hosts".into()],
        }))
    );
    assert_eq!(
        app.handoff_named_by("mail me@rust_review or @someone about @~/notes"),
        Ok(None)
    );
    assert!(
        app.handoff_named_by("@rust_review then @web_research")
            .is_err()
    );
}

#[tokio::test]
async fn accepting_an_agent_that_reads_files_goes_on_to_the_paths_it_is_shown() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("src")).unwrap();
    std::fs::write(dir.path().join("src/lib.rs"), "").unwrap();
    std::fs::write(dir.path().join("notes.md"), "").unwrap();
    std::fs::write(dir.path().join(".hidden"), "").unwrap();
    let root = dir.path().to_str().unwrap();
    let tab = KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE);
    let (app, _rx) = test_app();
    let mut app = app.with_agents(vec![
        offered("rust_review", true),
        offered("web_research", false),
    ]);

    type_str(&mut app, "look @");
    assert_eq!(suggested(&app)[..2], ["@rust_review", "@web_research"]);
    type_str(&mut app, "r");
    assert_eq!(suggested(&app), ["@rust_review"]);
    app.on_key(tab);
    assert_eq!(app.input.buffer(), "look @rust_review @");

    app.input.set_buffer(format!("look @rust_review @{root}/"));
    app.refresh_completion();
    assert_eq!(suggested(&app), ["notes.md", "src/"]);
    app.on_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
    app.on_key(tab);
    assert_eq!(suggested(&app), ["lib.rs"]);
    app.on_key(tab);
    assert_eq!(
        app.input.buffer(),
        format!("look @rust_review @{root}/src/lib.rs ")
    );
    assert!(suggested(&app).is_empty());

    app.input.set_buffer("look @rust_review @lib".to_owned());
    app.on_paths_indexed(vec!["src/".into(), "src/lib.rs".into()]);
    assert_eq!(suggested(&app), ["src/lib.rs"]);
    app.on_key(tab);
    assert_eq!(app.input.buffer(), "look @rust_review @src/lib.rs ");
}

#[tokio::test]
async fn a_mentioned_image_is_read_and_sent_with_the_message_instead_of_handed_over() {
    let dir = tempfile::tempdir().unwrap();
    let image = dir.path().join("dot.png");
    image::RgbImage::new(1, 1).save(&image).unwrap();
    let notes = dir.path().join("notes.md");
    let (app, mut rx) = test_app();
    let mut app = app.with_agents(vec![offered("rust_review", true)]);

    app.submit_typed(&format!(
        "@rust_review compare @{} with @{}",
        image.display(),
        notes.display()
    ));
    assert!(!app.generating(), "the message waits for the image");
    let ChatEvent::ImagesLoaded(message) = rx.recv().await.unwrap() else {
        panic!("the image was not read");
    };
    assert_eq!(
        message.handoff.as_ref().map(|handoff| &handoff.inputs),
        Some(&vec![notes.display().to_string()])
    );
    assert_eq!(message.images.len(), 1);

    app.on_chat_event(ChatEvent::ImagesLoaded(message));
    assert!(app.generating());

    let (mut app, mut rx) = test_app();
    app.submit_typed(&format!("what is @{}/missing.png", dir.path().display()));
    let refused = rx.recv().await.unwrap();
    app.on_chat_event(refused);
    assert!(!app.generating());
    assert!(app.input.buffer().ends_with("missing.png"));
}

#[tokio::test]
async fn enter_takes_the_selected_path_and_sends_a_bare_directory_only_once_the_popup_is_dismissed()
{
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("src")).unwrap();
    std::fs::write(dir.path().join("src/lib.rs"), "").unwrap();
    let root = dir.path().to_str().unwrap();
    let (app, _rx) = test_app();
    let mut app = app.with_agents(vec![offered("rust_review", true)]);

    app.input.set_buffer(format!("@rust_review @{root}/"));
    app.refresh_completion();
    app.on_key(key(KeyCode::Enter));
    assert_eq!(app.input.buffer(), format!("@rust_review @{root}/src/"));
    assert!(
        !app.generating(),
        "a path still being completed is not sent"
    );

    app.on_key(key(KeyCode::Esc));
    app.on_key(key(KeyCode::Enter));
    assert!(app.generating());
    assert_eq!(app.input.buffer(), "");
}

#[test]
fn an_offline_daemon_limits_slash_commands_to_those_that_run_locally() {
    let (mut app, _rx) = test_app();
    app.on_chat_event(ChatEvent::BusLost);
    app.type_ahead = TypeAheadGuard::default();
    app.on_key(typed('/'));
    assert_eq!(suggested(&app), ["/agents", "/exit", "/settings"]);

    for c in "new".chars() {
        app.on_key(typed(c));
    }
    app.on_key(key(KeyCode::Enter));
    assert!(
        app.in_flight_branch_op.is_none(),
        "/new must not reach the daemon"
    );
    assert_eq!(
        app.notice(),
        Some("/new needs the daemon, which is offline")
    );
}

#[tokio::test]
async fn a_run_end_of_the_shown_session_asks_for_a_turn_that_draws_nothing_with_no_result() {
    let (mut app, _rx) = test_app();
    app.daemon_reachable = true;
    let shown = EventBody::BranchSwitched {
        branch_id: Some(1),
        session_id: "shown".into(),
        session_title: None,
        name: "main".into(),
        parent_branch_name: None,
        fork_point_seq: None,
    };
    app.on_chat_event(ChatEvent::Wire {
        stream: WireStream::Branch,
        event: Event::new("b", shown),
    });
    let ended_in = |session: &str| {
        let ended = EventBody::BackgroundRunEnded {
            run: TaskRunId(1),
            task_name: TaskName::try_from("release".to_string()).unwrap(),
            session_id: session.into(),
            state: TaskRunState::Succeeded,
            reply: Some("tagged".into()),
        };
        ChatEvent::Bus(Event::new("task-run-1", ended))
    };

    app.on_chat_event(ended_in("another"));
    assert!(!app.generating(), "another session's run started a turn");

    app.on_chat_event(ended_in("shown"));
    let asked = app.active_reply.as_ref().map(|reply| reply.id.clone());
    let asked = asked.expect("no turn was asked for");
    app.on_chat_event(reply(Event::new(asked, EventBody::Done)));
    assert!(!app.generating());
    let lines = rendered(&mut app);
    line_index(&lines, "background run 1");
    assert!(
        !lines.iter().any(|l| l.contains("Worked for")),
        "{lines:#?}"
    );
}
