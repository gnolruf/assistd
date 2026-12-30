//! Reducer for daemon events. Several streams feed it at once, so reply
//! events are gated on the turn that owns the output pane.

use std::time::Instant;

use assistd_ipc::{
    DocumentActivity, Event, EventBody, ListenPhase, PresenceState, StartupComponent, StatusKind,
    TaskName, TaskRunId, TaskRunState, TurnStats, VoiceCaptureState,
};
use assistd_utils::time::saturating_millis;

use super::super::output::PromptImage;
use super::super::ui::turn_summary;
use super::{
    ActiveReply, AlwaysAllow, AnswerTo, App, BranchListEntry, BranchOp, ChatEvent, ChatMode,
    ConfirmationRequest, MessageWithImages, OWN_TURN_MEMORY, QueuedTranscription, WakeWordStream,
    WireStream,
};

impl App {
    pub(crate) fn on_chat_event(&mut self, ev: ChatEvent) {
        match ev {
            ChatEvent::Wire { stream, event } => self.on_wire_event(stream, event),
            ChatEvent::WireError {
                stream: WireStream::Tasks,
                message,
            } => self.fail_tasks_stream(&message),
            ChatEvent::WireError { stream, message } => {
                self.output.push_error(&format!("[wire error] {message}"));
                self.fail_stream(stream);
            }
            ChatEvent::Bus(event) => self.on_bus_event(event),
            ChatEvent::BusLost => self.on_bus_lost(),
            ChatEvent::BusRestored => self.on_bus_restored(),
            ChatEvent::ImagesLoaded(message) => {
                let MessageWithImages {
                    text,
                    handoff,
                    images,
                } = *message;
                self.submit_query(text, handoff, images);
            }
            ChatEvent::ImageRefused { text, refusal } => self.on_image_refused(text, &refusal),
            ChatEvent::PathsIndexed(indexed) => self.on_paths_indexed(indexed),
        }
    }

    /// Record a query id so the bus copy of its events is ignored.
    pub(super) fn remember_own_turn(&mut self, id: &str) {
        if self.own_turn_ids.len() == OWN_TURN_MEMORY {
            self.own_turn_ids.pop_front();
        }
        self.own_turn_ids.push_back(id.to_string());
    }

    /// End the turn shown from the bus, whose `Done` can no longer arrive; a reply
    /// this chat's own query stream carries is left to that stream.
    fn on_bus_lost(&mut self) {
        self.on_daemon_unreachable();
        self.queued_transcription = None;
        if self
            .active_reply
            .as_ref()
            .is_some_and(|reply| reply.writer.is_none())
        {
            self.finish_reply();
        }
    }

    /// Replay the daemon's transcript to cover what was missed while the bus was down.
    /// A chat that has shown no session yet joins one as it does at startup.
    fn on_bus_restored(&mut self) {
        self.on_daemon_reachable();
        if self.generating() || self.in_flight_branch_op.is_some() {
            return;
        }
        if self.shown_session.is_some() {
            self.spawn_branch_replay();
        } else {
            self.spawn_resume_or_new();
        }
    }

    /// Re-read the capabilities on reconnect, since the daemon may have restarted
    /// with another model or none was known at startup.
    fn on_daemon_reachable(&mut self) {
        if !std::mem::replace(&mut self.daemon_reachable, true) {
            self.spawn_capabilities_refresh();
        }
    }

    /// Drop the indicator state the daemon last reported, which may no longer hold.
    fn on_daemon_unreachable(&mut self) {
        self.daemon_reachable = false;
        self.refresh_completion();
        self.document_activity = DocumentActivity::default();
        self.presence_state = None;
        self.listening = VoiceCaptureState::Idle;
        self.wake_word_heard = false;
    }

    /// Route a bus event, drawing turns this chat did not start like its own replies.
    /// A `Done` or `Error` counts only when it closes the turn on screen, since every
    /// client's one-shot requests end with one.
    fn on_bus_event(&mut self, ev: Event) {
        if matches!(ev.body, EventBody::Transcription { .. }) {
            self.wake_word_heard = false;
        }
        if matches!(ev.body, EventBody::SessionTitle { .. }) {
            self.on_wire_event(WireStream::Status, ev);
            return;
        }
        if let EventBody::TaskQueue { snapshot } = ev.body {
            self.on_task_queue(snapshot);
            return;
        }
        if let EventBody::DocumentActivity { activity } = ev.body {
            self.document_activity = activity;
            return;
        }
        if matches!(ev.body, EventBody::BackgroundRunEnded { .. }) {
            self.on_wire_event(WireStream::Status, ev);
            return;
        }
        if let EventBody::Readiness {
            component: StartupComponent::Mcp { server },
            state,
        } = ev.body
        {
            self.on_mcp_readiness(server, state);
            return;
        }
        let id = ev.id.as_str();
        if self.own_turn_ids.iter().any(|own| own == id) {
            return;
        }
        let closes_shown_turn = self.active_reply.as_ref().is_some_and(|r| r.id == id)
            || self
                .queued_transcription
                .as_ref()
                .is_some_and(|q| q.id == id);
        if matches!(ev.body, EventBody::Done | EventBody::Error { .. }) && !closes_shown_turn {
            return;
        }
        self.on_wire_event(WireStream::Reply, ev);
    }

    fn on_wire_event(&mut self, stream: WireStream, ev: Event) {
        match stream {
            WireStream::WakeWord(wake_word_stream) => {
                self.on_wake_word_event(wake_word_stream, ev);
                return;
            }
            WireStream::Tasks => {
                self.on_tasks_event(ev);
                return;
            }
            WireStream::Reply | WireStream::Branch | WireStream::Status => {}
        }
        if matches!(stream, WireStream::Reply) && !self.accept_reply_event(&ev) {
            return;
        }
        if !ev.agent.is_empty() {
            self.output.apply_sub_agent_event(&ev.agent, ev.body);
            return;
        }
        let now = Instant::now();
        match ev.body {
            EventBody::Done => self.finish_stream(stream, now),
            EventBody::Error { message } => {
                self.output.push_error(&message);
                self.fail_stream(stream);
            }
            turn @ (EventBody::Delta { .. }
            | EventBody::ReasoningDelta { .. }
            | EventBody::StepDiscarded
            | EventBody::ToolCall { .. }
            | EventBody::ToolResult { .. }
            | EventBody::RelayPlanned { .. }
            | EventBody::RelayMapExpanded { .. }
            | EventBody::RelayCheckPlanned { .. }
            | EventBody::RelayCheckVerdict { .. }
            | EventBody::RelayStepStarted { .. }
            | EventBody::RelayStepEnded { .. }
            | EventBody::ConfirmRequest { .. }
            | EventBody::PlanReview { .. }
            | EventBody::Questions { .. }
            | EventBody::PlanModeEntered
            | EventBody::Transcription { .. }) => self.on_turn_event(turn),
            state @ (EventBody::Presence { .. }
            | EventBody::VoiceState { .. }
            | EventBody::ListenState { .. }
            | EventBody::WakeWordDetected
            | EventBody::VoiceOutputState { .. }
            | EventBody::Capabilities { .. }
            | EventBody::Status { .. }) => self.on_state_event(state),
            EventBody::ContextSize { tokens, total } => {
                self.queued_behind = None;
                self.tokens.on_context_size(tokens, total);
            }
            EventBody::Queued { behind } => self.queued_behind = Some(behind),
            session @ (EventBody::BranchInfo { .. }
            | EventBody::BranchSwitched { .. }
            | EventBody::SessionTitle { .. }
            | EventBody::HistoryEntry { .. }
            | EventBody::BackgroundRunEnded { .. }
            | EventBody::UndoApplied { .. }) => self.on_session_event(session),
            EventBody::SpeakingState { .. }
            | EventBody::Readiness { .. }
            | EventBody::ChatFocus { .. }
            | EventBody::MemoryValue { .. }
            | EventBody::MemoryRow { .. }
            | EventBody::MemoryForgetResult { .. }
            | EventBody::ReindexProgress { .. }
            | EventBody::DocumentIndex { .. }
            | EventBody::DocumentRoot { .. }
            | EventBody::DocumentPassProgress { .. }
            | EventBody::DocumentPassEnded { .. }
            | EventBody::SearchHit { .. }
            | EventBody::DocumentActivity { .. }
            | EventBody::WakeWordStatus { .. }
            | EventBody::WakeWordTest { .. }
            | EventBody::WakeWordSpeech { .. }
            | EventBody::Task { .. }
            | EventBody::UndecodableTask { .. }
            | EventBody::TaskRunRecord { .. }
            | EventBody::TaskRunQueued { .. }
            | EventBody::TaskQueue { .. }
            | EventBody::TaskReply { .. }
            | EventBody::TaskRefined { .. }
            | EventBody::TriggerFires { .. }
            | EventBody::McpAuthorizeUrl { .. }
            | EventBody::McpServer { .. }
            | EventBody::McpLoggedOut { .. }
            | EventBody::LastDelta { .. } => {}
        }
    }

    /// Note a background run's end as `headline` says when the agent of the session on
    /// screen started the run, after the reply being drawn if there is one, and ask for
    /// the turn that hands that agent the result.
    fn on_background_run_ended(&mut self, session_id: &str, headline: String) {
        if self.shown_session.as_deref() != Some(session_id) {
            return;
        }
        self.results_owed = true;
        if self.generating() {
            self.held_run_ends.push(headline);
        } else {
            self.output.push_info(&headline);
            self.request_owed_results();
        }
    }

    /// Show the run ends held back for the reply that has now ended, and ask for the turn
    /// that hands the agent their results.
    fn show_held_run_ends(&mut self) {
        for headline in std::mem::take(&mut self.held_run_ends) {
            self.output.push_info(&headline);
        }
        self.request_owed_results();
    }

    /// Ask the daemon for the turn that hands the shown session's agent the results it is
    /// owed, once no reply or session change is in flight. A chat in plan mode leaves
    /// them to the next turn that acts.
    fn request_owed_results(&mut self) {
        let busy = self.generating() || self.in_flight_branch_op.is_some();
        if !self.results_owed || busy || self.mode == ChatMode::Plan || !self.daemon_reachable {
            return;
        }
        self.results_owed = false;
        self.queued_behind = None;
        self.reply_started_at = Some(Instant::now());
        self.spawn_results_turn();
    }

    /// Start counting the reply on screen when this is the first thing drawn of it.
    fn draw_reply(&mut self) {
        if let Some(reply) = self.active_reply.as_mut().filter(|reply| !reply.drawn) {
            reply.drawn = true;
            self.output.reset_scroll();
            self.tokens.reset();
        }
    }

    /// Events that build the current reply in the output pane.
    fn on_turn_event(&mut self, body: EventBody) {
        self.queued_behind = None;
        self.draw_reply();
        match body {
            EventBody::ConfirmRequest {
                confirm_id,
                tool,
                terms,
                script,
                matched_pattern,
                always_allow,
                source,
            } => self.open_confirmation(
                confirm_id,
                ConfirmationRequest {
                    tool,
                    terms,
                    script,
                    matched_pattern,
                    always: AlwaysAllow::for_good(always_allow),
                    source,
                },
            ),
            EventBody::PlanReview { review_id, plan } => self.open_plan_review(review_id, &plan),
            EventBody::Questions {
                raise_id,
                questions,
            } => self.open_questions(raise_id, questions, AnswerTo::Reply),
            EventBody::PlanModeEntered => self.mode = ChatMode::Plan,
            EventBody::Transcription { text } if text.trim().is_empty() => {
                self.set_notice("no speech detected");
            }
            EventBody::Transcription { text } => self.begin_turn(&text, Vec::new()),
            output => {
                if matches!(
                    output,
                    EventBody::Delta { .. } | EventBody::ReasoningDelta { .. }
                ) {
                    self.tokens.on_delta();
                }
                self.output.apply_agent_event(output);
            }
        }
    }

    /// Daemon and model state the chat tracks between turns.
    fn on_state_event(&mut self, body: EventBody) {
        match body {
            EventBody::Presence { state } => self.on_presence(state),
            EventBody::VoiceState { state } => self.listening = state,
            EventBody::ListenState { phase } => {
                self.wake_word_heard &= phase == ListenPhase::Capturing;
            }
            EventBody::WakeWordDetected => self.wake_word_heard = true,
            EventBody::VoiceOutputState { enabled } => self.voice_output_enabled = enabled,
            EventBody::Capabilities {
                vision,
                model_name,
                auto_mode,
                agents,
                ..
            } => {
                self.vision_enabled = vision;
                self.set_agents(agents);
                self.refresh_completion();
                self.offer_auto_mode(auto_mode);
                if !model_name.is_empty() {
                    self.output.set_banner_model(&model_name);
                    self.model_name = model_name;
                }
            }
            EventBody::Status {
                event: StatusKind::CompactingSoon,
                ..
            } => self.compacting_soon = true,
            EventBody::Status {
                severity,
                component,
                event,
                message,
            } => {
                if event != StatusKind::HistoryCompacted {
                    self.set_notice(&message);
                }
                self.compacting_soon &= event != StatusKind::CompactingHistory;
                self.output
                    .show_status(severity, component, event, &message);
            }
            _ => {}
        }
    }

    /// Re-read capabilities when the model comes up, since vision support
    /// is only known once it has loaded.
    fn on_presence(&mut self, state: PresenceState) {
        let came_up = state == PresenceState::Active
            && self
                .presence_state
                .is_some_and(|prior| prior != PresenceState::Active);
        self.presence_state = Some(state);
        if came_up {
            self.spawn_capabilities_refresh();
        }
    }

    /// Branch and session responses.
    fn on_session_event(&mut self, body: EventBody) {
        match body {
            EventBody::BranchInfo {
                name,
                parent_branch_name,
                fork_point_seq,
                message_count,
                is_current_in_session,
                is_active_session,
                session_id,
                session_title,
                last_active_at,
                task_run,
                ..
            } => self.branches_buffer.push(BranchListEntry {
                name,
                parent_branch_name,
                fork_point_seq,
                message_count,
                is_current_in_session,
                is_active_session,
                session_short: session_id.chars().take(8).collect(),
                session_title,
                last_active_at: last_active_at.parse().ok(),
                task_run,
            }),
            EventBody::BranchSwitched {
                name,
                parent_branch_name,
                fork_point_seq,
                session_id,
                session_title,
                ..
            } => {
                if self.shown_session.as_ref() != Some(&session_id) {
                    self.held_run_ends.clear();
                    self.results_owed = false;
                }
                self.shown_session = Some(session_id);
                self.on_branch_switched(
                    &name,
                    parent_branch_name.as_deref(),
                    fork_point_seq,
                    session_title.as_deref(),
                );
            }
            EventBody::SessionTitle { title, .. } => self.session_title = Some(title),
            entry @ EventBody::HistoryEntry { .. } => self.output.push_history_entry(entry),
            EventBody::BackgroundRunEnded {
                run,
                task_name,
                session_id,
                state,
                ..
            } => {
                let headline = run_end_headline(run, &task_name, &state);
                self.on_background_run_ended(&session_id, headline);
            }
            EventBody::UndoApplied {
                removed_messages,
                last_user_text,
            } => self.on_undo_applied(removed_messages, last_user_text.as_deref()),
            _ => {}
        }
    }

    /// `BranchSwitched` always carries the now-active session's title, so
    /// a missing one clears it.
    fn on_branch_switched(
        &mut self,
        name: &str,
        parent_branch_name: Option<&str>,
        fork_point_seq: Option<i64>,
        session_title: Option<&str>,
    ) {
        let title = session_title.map(str::trim).filter(|t| !t.is_empty());
        self.session_title = title.map(str::to_string);
        match self.in_flight_branch_op {
            Some(BranchOp::Switch | BranchOp::Resume | BranchOp::New) => self.reset_transcript(),
            _ => {
                let detail = match (parent_branch_name, fork_point_seq) {
                    (Some(p), Some(seq)) => {
                        format!("[forked from '{p}'@seq{seq} into '{name}']")
                    }
                    _ => format!("[branch '{name}' is now active]"),
                };
                self.output.push_info(&detail);
            }
        }
    }

    fn on_undo_applied(&mut self, removed_messages: u32, last_user_text: Option<&str>) {
        if removed_messages == 0 {
            self.set_notice("nothing to undo");
            return;
        }
        self.output.pop_last_user_exchange();
        let preview = last_user_text.map_or_default(|t| t.chars().take(48).collect::<String>());
        if preview.is_empty() {
            self.set_notice(&format!("undid {removed_messages} message(s)"));
        } else {
            self.set_notice(&format!("undid: {preview}"));
        }
    }

    /// Whether a reply-stream event belongs to the turn owning the pane.
    /// An idle pane is claimed by the first turn-scoped event.
    fn accept_reply_event(&mut self, ev: &Event) -> bool {
        let Some(id) = turn_scoped_id(ev) else {
            return true;
        };
        match self.active_reply.as_ref().map(|reply| reply.id == id) {
            Some(true) => true,
            Some(false) => {
                self.defer_reply_event(id, ev);
                false
            }
            None => {
                self.active_reply = Some(ActiveReply {
                    id: id.to_string(),
                    writer: None,
                    drawn: true,
                });
                if let Some(queued) = self.queued_transcription.take()
                    && queued.id == id
                {
                    self.begin_turn(&queued.text, Vec::new());
                }
                true
            }
        }
    }

    fn defer_reply_event(&mut self, id: &str, ev: &Event) {
        match &ev.body {
            EventBody::Transcription { text } => {
                self.queued_transcription = Some(QueuedTranscription {
                    id: id.to_string(),
                    text: text.clone(),
                });
            }
            EventBody::Error { message } => {
                self.set_notice(message);
                self.drop_queued_transcription(id);
            }
            EventBody::Done => self.drop_queued_transcription(id),
            _ => {}
        }
    }

    fn drop_queued_transcription(&mut self, id: &str) {
        if self
            .queued_transcription
            .as_ref()
            .is_some_and(|q| q.id == id)
        {
            self.queued_transcription = None;
        }
    }

    /// Echo the prompt under `images` and open an assistant block for its reply.
    pub(super) fn begin_turn(&mut self, text: &str, images: Vec<PromptImage>) {
        self.output.push_user_with_images(text, images);
        self.output.reset_scroll();
        self.output.begin_assistant();
        self.tokens.reset();
        self.queued_behind = None;
        self.reply_started_at = Some(Instant::now());
    }

    fn finish_reply(&mut self) {
        self.output.finish_thinking();
        self.output.finish_compaction();
        self.output.abandon_running_tool();
        self.output.finish_assistant();
        self.reply_started_at = None;
        self.compacting_soon = false;
        self.active_reply = None;
        self.plan_review = None;
        self.confirmation
            .take_if(|prompt| prompt.answer_to == AnswerTo::Reply);
        self.question
            .take_if(|prompt| prompt.answer_to == AnswerTo::Reply);
        self.last_live_seconds = None;
    }

    /// End the reply on screen, under it how long it took unless nothing of it was drawn.
    fn finish_reply_with_summary(&mut self, now: Instant) {
        let drawn = self.active_reply.as_ref().is_none_or(|reply| reply.drawn);
        let started_at = self.reply_started_at.filter(|_| drawn);
        self.finish_reply();
        if let Some(started_at) = started_at {
            let elapsed = now.duration_since(started_at);
            let stats = TurnStats {
                duration_ms: saturating_millis(elapsed),
                tokens: self.tokens.tokens(),
            };
            self.output.push_turn_summary(turn_summary(&stats));
        }
        self.show_held_run_ends();
    }

    fn finish_stream(&mut self, stream: WireStream, now: Instant) {
        match stream {
            WireStream::Reply => self.finish_reply_with_summary(now),
            WireStream::Branch => {
                if let Some(BranchOp::ResumePicker) = self.in_flight_branch_op.take() {
                    self.open_resume_picker();
                }
                self.request_owed_results();
            }
            WireStream::Status | WireStream::WakeWord(_) | WireStream::Tasks => {}
        }
    }

    fn fail_stream(&mut self, stream: WireStream) {
        match stream {
            WireStream::Reply => {
                self.finish_reply();
                self.show_held_run_ends();
            }
            WireStream::Branch => {
                self.in_flight_branch_op = None;
                self.branches_buffer.clear();
            }
            WireStream::WakeWord(WakeWordStream::Session) => self.fail_wake_word_session(),
            WireStream::Status | WireStream::WakeWord(_) | WireStream::Tasks => {}
        }
    }
}

fn run_end_headline(run: TaskRunId, name: &TaskName, state: &TaskRunState) -> String {
    match state {
        TaskRunState::Failed { reason } => {
            format!("[background run {run} \"{name}\" failed: {reason}]")
        }
        TaskRunState::Cancelled => format!("[background run {run} \"{name}\" was cancelled]"),
        _ => format!("[background run {run} \"{name}\" finished]"),
    }
}

/// The turn id of an event that belongs to one reply turn; `None` for
/// events any stream may carry.
fn turn_scoped_id(ev: &Event) -> Option<&str> {
    match ev {
        Event { id, agent, .. } if !agent.is_empty() => Some(id),
        Event {
            id,
            body:
                EventBody::Delta { .. }
                | EventBody::ReasoningDelta { .. }
                | EventBody::StepDiscarded
                | EventBody::ToolCall { .. }
                | EventBody::ToolResult { .. }
                | EventBody::RelayPlanned { .. }
                | EventBody::RelayMapExpanded { .. }
                | EventBody::RelayCheckPlanned { .. }
                | EventBody::RelayCheckVerdict { .. }
                | EventBody::RelayStepStarted { .. }
                | EventBody::RelayStepEnded { .. }
                | EventBody::ConfirmRequest { .. }
                | EventBody::PlanReview { .. }
                | EventBody::Questions { .. }
                | EventBody::PlanModeEntered
                | EventBody::Done
                | EventBody::Error { .. },
            ..
        } => Some(id),
        Event {
            id,
            body: EventBody::Transcription { text },
            ..
        } => (!text.trim().is_empty()).then_some(id.as_str()),
        _ => None,
    }
}
