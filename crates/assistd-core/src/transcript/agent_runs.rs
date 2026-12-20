//! The sub-agent runs of an agent's tool call in flight, recorded from what the call and
//! its sub-agents stream into the runs stored for the call: each as it ends for a call of
//! the turn's own agent, and with the call's tool result for any other.

use std::mem;
use std::time::Instant;

use chrono::Utc;

use assistd_ipc::{AgentId, LlmEvent, RelayCallId, RelayStepEnd, RelayStepPlan};
use assistd_memory::{
    AgentRunRecord, BranchSummary, EndedAgentRun, PersistedAgentRun, PersistedMessage, RunKind,
    RunMessage, Seq, ToolTrace,
};
use assistd_utils::time::saturating_millis;

use super::RunsWrite;
use super::messages::{StepDraft, tool_result_message};
use super::seq_ledger::{RowRole, SeqLedger};

/// How a run still going when its tool call ended is stored.
const STOPPED_MESSAGE: &str = "stopped before it reported";

/// The tool call in flight of a turn's own agent: its runs, and what the call is stored
/// as when its runs are stored while it runs.
#[derive(Default)]
pub(crate) struct CallRecorder {
    stored: Option<RelayCallId>,
    runs: AgentRunsRecorder,
}

/// What is left to store of a call that has ended.
pub(crate) struct EndedCall {
    /// The ends of the runs still going, for a call stored while it ran; they go before
    /// its result.
    pub(crate) stopped: Vec<RunsWrite>,
    /// The call's runs, when they are stored with its result.
    pub(crate) agent_runs: Vec<PersistedAgentRun>,
    /// What the call was stored as while it ran.
    pub(crate) relay_call: Option<RelayCallId>,
}

impl CallRecorder {
    /// Record `event` of the turn's agent, and return what it changes of the runs of a
    /// call stored while it runs.
    pub(crate) fn record(&mut self, event: &LlmEvent) -> Option<RunsWrite> {
        if let LlmEvent::RelayPlanned { call, .. } = event {
            self.stored = *call;
        }
        let announced = match event {
            LlmEvent::RelayPlanned { .. } => 0,
            _ => self.runs.runs.len(),
        };
        let ended = self.runs.record(event);
        let call = self.stored?;
        match event {
            LlmEvent::RelayPlanned { .. }
            | LlmEvent::RelayMapExpanded { .. }
            | LlmEvent::RelayCheckPlanned { .. } => Some(RunsWrite::Planned {
                call,
                runs: self.runs.planned_from(announced),
            }),
            LlmEvent::RelayStepEnded { .. } => ended
                .and_then(|step| self.runs.take_ended(step))
                .map(|ended| RunsWrite::Ended {
                    call,
                    ended: Box::new(ended),
                }),
            _ => None,
        }
    }

    /// What is left to store now that the call has ended, leaving no runs; a run still
    /// going is stored as stopped.
    pub(crate) fn finish(&mut self) -> EndedCall {
        match self.stored.take() {
            Some(call) => EndedCall {
                stopped: self.runs.stop_running(call),
                agent_runs: Vec::new(),
                relay_call: Some(call),
            },
            None => EndedCall {
                stopped: Vec::new(),
                agent_runs: self.runs.finish(),
                relay_call: None,
            },
        }
    }
}

/// The runs an agent's tool call in flight planned and what each has done so far: its
/// plan's steps, then the parts of each map step as it turned into them and each check
/// of a step's answer as it was announced; none until the call announces its plan.
#[derive(Default)]
struct AgentRunsRecorder {
    runs: Vec<RunRecorder>,
}

struct RunRecorder {
    kind: RunKind,
    description: String,
    task: String,
    agent: String,
    after: Vec<u32>,
    progress: RunProgress,
    tokens: Option<u32>,
    step: StepDraft,
    messages: Vec<RunMessage>,
    /// The seq of each of `messages`, which is its index.
    ledger: SeqLedger,
    summary: Option<BranchSummary>,
    /// The runs of the sub-agent's own tool call in flight.
    agent_runs: AgentRunsRecorder,
}

enum RunProgress {
    Pending,
    /// Sub-agent `agent` is on it.
    Running {
        agent: AgentId,
        started_at: Instant,
    },
    /// A map step whose parts are under way.
    Expanded {
        started_at: Instant,
    },
    Ended {
        end: RelayStepEnd,
        duration_ms: u64,
        handed_on: Option<String>,
    },
}

impl AgentRunsRecorder {
    /// Record `event` of the agent whose call this is when it is the call's own or one
    /// of its sub-agents'; any other is ignored, as is one about an unknown run. Returns
    /// the number of the run the event ended.
    fn record(&mut self, event: &LlmEvent) -> Option<u32> {
        match event {
            LlmEvent::RelayPlanned { steps, .. } => {
                self.runs = steps.iter().map(RunRecorder::planned).collect();
            }
            LlmEvent::RelayMapExpanded { step, parts } => {
                if let Some(map) = self.run_mut(*step) {
                    map.progress = RunProgress::Expanded {
                        started_at: Instant::now(),
                    };
                }
                let of = *step;
                let parts = parts
                    .iter()
                    .map(|part| RunRecorder::pending(part, RunKind::Part { of }));
                self.runs.extend(parts);
            }
            LlmEvent::RelayCheckPlanned { step, check } => {
                let kind = RunKind::Check {
                    of: *step,
                    verdict: None,
                };
                self.runs.push(RunRecorder::pending(check, kind));
            }
            LlmEvent::RelayCheckVerdict { check, verdict } => {
                if let Some(RunKind::Check { verdict: given, .. }) =
                    self.run_mut(*check).map(|run| &mut run.kind)
                {
                    *given = Some(*verdict);
                }
            }
            LlmEvent::RelayStepStarted { step, agent } => {
                if let Some(run) = self.run_mut(*step) {
                    run.start(*agent);
                }
            }
            LlmEvent::RelayStepEnded {
                step,
                end,
                duration_ms,
                handed_on,
            } => {
                let ended = RunProgress::Ended {
                    end: end.clone(),
                    duration_ms: *duration_ms,
                    handed_on: handed_on.clone(),
                };
                return self.end(*step, ended).then_some(*step);
            }
            LlmEvent::FromAgent { agent, event, .. } => {
                if let Some(run) = self.run_of(*agent) {
                    run.record(event);
                }
            }
            _ => {}
        }
        None
    }

    /// End run `step`, counted from 1, as `ended` unless it has ended; whether it did.
    fn end(&mut self, step: u32, ended: RunProgress) -> bool {
        match self.run_mut(step) {
            Some(run) if !matches!(run.progress, RunProgress::Ended { .. }) => {
                run.progress = ended;
                true
            }
            _ => false,
        }
    }

    /// The runs announced from position `from` on, as planned.
    fn planned_from(&self, from: usize) -> Vec<PersistedAgentRun> {
        let announced = self.runs.iter().skip(from);
        announced.map(RunRecorder::as_planned).collect()
    }

    /// How run `step` ended, with the history it is stored with, which it gives up.
    fn take_ended(&mut self, step: u32) -> Option<EndedAgentRun> {
        self.run_mut(step)?.take_ended(step)
    }

    /// End every run still going as stopped, leaving no runs, and return those ends as
    /// writes to stored call `call`.
    fn stop_running(&mut self, call: RelayCallId) -> Vec<RunsWrite> {
        let runs = mem::take(&mut self.runs);
        (1..)
            .zip(runs)
            .filter_map(|(step, mut run)| {
                run.stop()?;
                let ended = Box::new(run.take_ended(step)?);
                Some(RunsWrite::Ended { call, ended })
            })
            .collect()
    }

    /// The run sub-agent `agent` is on, if any.
    fn run_of(&mut self, agent: AgentId) -> Option<&mut RunRecorder> {
        self.runs.iter_mut().find(|run| {
            matches!(run.progress, RunProgress::Running { agent: runner, .. } if runner == agent)
        })
    }

    fn run_mut(&mut self, step: u32) -> Option<&mut RunRecorder> {
        let index = usize::try_from(step).ok()?.checked_sub(1)?;
        self.runs.get_mut(index)
    }

    /// The runs as stored now that their call has ended, leaving none; one still going
    /// is stored as stopped.
    fn finish(&mut self) -> Vec<PersistedAgentRun> {
        mem::take(&mut self.runs)
            .into_iter()
            .map(RunRecorder::finish)
            .collect()
    }
}

impl RunRecorder {
    /// A step of a plan as announced.
    fn planned(plan: &RelayStepPlan) -> Self {
        let kind = plan.map.clone().map_or(RunKind::Step, RunKind::Map);
        Self::pending(plan, kind)
    }

    fn pending(plan: &RelayStepPlan, kind: RunKind) -> Self {
        Self {
            kind,
            description: plan.description.clone(),
            task: plan.task.clone(),
            agent: plan.agent.clone(),
            after: plan.after.clone(),
            progress: RunProgress::Pending,
            tokens: None,
            step: StepDraft::default(),
            messages: Vec::new(),
            ledger: SeqLedger::default(),
            summary: None,
            agent_runs: AgentRunsRecorder::default(),
        }
    }

    /// Hand the run to sub-agent `agent`. One started before starts over, and what its
    /// earlier sub-agent did is dropped.
    fn start(&mut self, agent: AgentId) {
        if !matches!(self.progress, RunProgress::Pending) {
            self.tokens = None;
            self.step = StepDraft::default();
            self.messages.clear();
            self.ledger = SeqLedger::default();
            self.summary = None;
            self.agent_runs = AgentRunsRecorder::default();
        }
        self.progress = RunProgress::Running {
            agent,
            started_at: Instant::now(),
        };
    }

    fn record(&mut self, event: &LlmEvent) {
        match event {
            LlmEvent::Task { text } => self.push(PersistedMessage::user(text.clone())),
            LlmEvent::Delta { text } => self.step.push_text(text),
            LlmEvent::ReasoningDelta { text } => self.step.push_reasoning(text),
            LlmEvent::StepDiscarded => self.step.discard(),
            LlmEvent::ContextSize { total, .. } => self.tokens = Some(*total),
            LlmEvent::ToolCallsRequested { calls } => {
                let message = self.step.requesting(calls);
                self.push(message);
            }
            LlmEvent::ToolResult {
                id,
                name,
                result,
                read_host,
                accesses,
            } => {
                let message = tool_result_message(id, name, result, *read_host);
                let trace = ToolTrace {
                    accesses: accesses.clone(),
                    agent_runs: self.agent_runs.finish(),
                    relay_call: None,
                };
                self.push_leaving(message, trace);
            }
            LlmEvent::HistoryCompacted {
                summary,
                cut,
                elapsed,
            } => {
                let cut = self.ledger.cut_at(*cut);
                self.summary =
                    cut.map(|seqs| seqs.summary(summary.clone(), saturating_millis(*elapsed)));
            }
            LlmEvent::Interrupted { reply } => {
                let message = self.step.interrupted(reply.clone());
                self.push(message);
            }
            LlmEvent::Done => {
                if let Some(message) = self.step.reply() {
                    self.push(message);
                }
            }
            LlmEvent::RelayPlanned { .. }
            | LlmEvent::RelayMapExpanded { .. }
            | LlmEvent::RelayCheckPlanned { .. }
            | LlmEvent::RelayCheckVerdict { .. }
            | LlmEvent::RelayStepStarted { .. }
            | LlmEvent::RelayStepEnded { .. }
            | LlmEvent::FromAgent { .. } => {
                self.agent_runs.record(event);
            }
            LlmEvent::StepStarted | LlmEvent::ToolCall { .. } | LlmEvent::Status { .. } => {}
        }
    }

    fn push(&mut self, message: PersistedMessage) {
        self.push_leaving(message, ToolTrace::default());
    }

    /// Append `message`, whose call left `trace`, to the run's history.
    fn push_leaving(&mut self, message: PersistedMessage, trace: ToolTrace) {
        let seq = Seq(i64::try_from(self.messages.len()).unwrap_or(i64::MAX));
        self.ledger.record(RowRole::of(&message), Some(seq));
        self.messages.push(RunMessage {
            message,
            created_at: Utc::now(),
            trace,
        });
    }

    /// The run as announced, with nothing of what it did.
    fn as_planned(&self) -> PersistedAgentRun {
        PersistedAgentRun {
            kind: self.kind.clone(),
            description: self.description.clone(),
            task: self.task.clone(),
            agent: self.agent.clone(),
            after: self.after.clone(),
            record: None,
        }
    }

    /// End the run as stopped when it is still going; `None` for one that is not.
    fn stop(&mut self) -> Option<()> {
        let (RunProgress::Running { started_at, .. } | RunProgress::Expanded { started_at }) =
            self.progress
        else {
            return None;
        };
        self.progress = RunProgress::Ended {
            end: RelayStepEnd::Failed {
                message: STOPPED_MESSAGE.into(),
            },
            duration_ms: saturating_millis(started_at.elapsed()),
            handed_on: None,
        };
        Some(())
    }

    /// What the run did, which it gives up; `None` for a run that has not ended.
    fn take_record(&mut self) -> Option<AgentRunRecord> {
        let RunProgress::Ended {
            end,
            duration_ms,
            handed_on,
        } = &self.progress
        else {
            return None;
        };
        Some(AgentRunRecord {
            end: end.clone(),
            duration_ms: *duration_ms,
            tokens: self.tokens.take(),
            messages: mem::take(&mut self.messages),
            summary: self.summary.take(),
            handed_on: handed_on.clone(),
        })
    }

    /// How the run, numbered `step`, ended, with what it did.
    fn take_ended(&mut self, step: u32) -> Option<EndedAgentRun> {
        let verdict = match self.kind {
            RunKind::Check { verdict, .. } => verdict,
            RunKind::Step | RunKind::Map(_) | RunKind::Part { .. } => None,
        };
        Some(EndedAgentRun {
            step,
            verdict,
            record: self.take_record()?,
        })
    }

    fn finish(mut self) -> PersistedAgentRun {
        let _ = self.stop();
        PersistedAgentRun {
            record: self.take_record(),
            kind: self.kind,
            description: self.description,
            task: self.task,
            agent: self.agent,
            after: self.after,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::time::Duration;

    use assistd_ipc::{Access, CompactionCut, ToolCall, ToolReport};
    use assistd_memory::PersistedRole;
    use serde_json::json;

    use super::*;

    fn planned(tasks: &[&str]) -> LlmEvent {
        planned_as(None, tasks)
    }

    fn planned_as(call: Option<RelayCallId>, tasks: &[&str]) -> LlmEvent {
        let steps = tasks
            .iter()
            .map(|task| RelayStepPlan {
                description: (*task).into(),
                task: (*task).into(),
                agent: "file_review".into(),
                after: Vec::new(),
                map: None,
            })
            .collect();
        LlmEvent::RelayPlanned { call, steps }
    }

    fn started(step: u32, agent: AgentId) -> LlmEvent {
        LlmEvent::RelayStepStarted { step, agent }
    }

    fn answered(step: u32, answer_file: &str, duration_ms: u64) -> LlmEvent {
        LlmEvent::RelayStepEnded {
            step,
            end: RelayStepEnd::Answered {
                answer_file: answer_file.into(),
                reused: false,
            },
            duration_ms,
            handed_on: Some("{}".into()),
        }
    }

    fn from_agent(agent: AgentId, event: LlmEvent) -> LlmEvent {
        LlmEvent::FromAgent {
            agent,
            call_id: "c-relay".into(),
            event: Box::new(event),
        }
    }

    fn delta(text: &str) -> LlmEvent {
        LlmEvent::Delta { text: text.into() }
    }

    fn calls_requested(id: &str) -> LlmEvent {
        LlmEvent::ToolCallsRequested {
            calls: vec![ToolCall {
                id: id.into(),
                name: "run".into(),
                arguments: json!({ "command": "grep -rn x /in" }),
            }],
        }
    }

    fn tool_result(id: &str) -> LlmEvent {
        LlmEvent::ToolResult {
            id: id.into(),
            name: "run".into(),
            result: Box::new(ToolReport {
                output: "none".into(),
                exit_code: 1,
                duration_ms: 12,
                ..ToolReport::default()
            }),
            read_host: true,
            accesses: vec![Access::Read("/in/a".into())],
        }
    }

    /// What the first sub-agent streams: a step, a discarded one, a call that starts a
    /// sub-agent of its own, numbered as it is itself, a compaction and its reply.
    fn first_run_events() -> Vec<LlmEvent> {
        let inner = AgentId(1);
        vec![
            LlmEvent::Task {
                text: "fetch the notes, handed over".into(),
            },
            LlmEvent::ReasoningDelta {
                text: "grep first".into(),
            },
            calls_requested("c-1"),
            tool_result("c-1"),
            delta("Nothi"),
            LlmEvent::StepDiscarded,
            calls_requested("c-2"),
            planned(&["look in the archive"]),
            started(1, inner),
            from_agent(
                inner,
                LlmEvent::Task {
                    text: "look in the archive".into(),
                },
            ),
            from_agent(inner, delta("Not in the archive.")),
            from_agent(inner, LlmEvent::Done),
            answered(1, "/data/relay-2.txt", 9000),
            tool_result("c-2"),
            LlmEvent::HistoryCompacted {
                summary: "grep found nothing".into(),
                cut: CompactionCut {
                    kept_turns: NonZeroUsize::MIN,
                    kept_steps: Some(NonZeroUsize::MIN),
                },
                elapsed: Duration::from_millis(900),
            },
            delta("Nothing "),
            delta("found."),
            LlmEvent::ContextSize {
                tokens: 3000,
                total: 4100,
            },
            LlmEvent::Done,
        ]
    }

    #[test]
    fn a_run_is_its_messages_without_a_discarded_step_cut_where_it_compacted_and_stopped_if_unfinished()
     {
        let mut runs = AgentRunsRecorder::default();
        let (first, second) = (AgentId(1), AgentId(2));
        runs.record(&planned(&["fetch the notes", "compare them", "summarise"]));
        runs.record(&started(1, first));
        for event in first_run_events() {
            runs.record(&from_agent(first, event));
        }
        runs.record(&answered(1, "/data/relay-1.txt", 41_000));
        runs.record(&from_agent(first, delta("after its end")));
        runs.record(&started(2, second));
        runs.record(&from_agent(second, calls_requested("c-3")));
        let stored = runs.finish();
        assert!(
            runs.finish().is_empty(),
            "the next call starts with no runs"
        );

        let first = stored[0].record.as_ref().expect("run 1 ran");
        assert_eq!((first.duration_ms, first.tokens), (41_000, Some(4100)));
        let history: Vec<_> = first
            .messages
            .iter()
            .map(|m| {
                (
                    m.message.role(),
                    m.message.content.as_str(),
                    m.trace.accesses.len(),
                    m.trace.agent_runs.len(),
                )
            })
            .collect();
        assert_eq!(
            history,
            [
                (PersistedRole::User, "fetch the notes, handed over", 0, 0),
                (PersistedRole::Assistant, "", 0, 0),
                (PersistedRole::Tool, "none", 1, 0),
                (PersistedRole::Assistant, "", 0, 0),
                (PersistedRole::Tool, "none", 1, 1),
                (PersistedRole::Assistant, "Nothing found.", 0, 0),
            ]
        );
        assert_eq!(
            first.summary,
            Some(BranchSummary {
                kept_from_seq: Seq(0),
                steps_folded_through: Some(Seq(2)),
                compacted_after_seq: Seq(4),
                content: "grep found nothing".into(),
                duration_ms: 900,
            })
        );
        let nested = first.messages[4].trace.agent_runs[0]
            .record
            .as_ref()
            .expect("the sub-agent's own run ran");
        assert_eq!(
            nested.end,
            RelayStepEnd::Answered {
                answer_file: "/data/relay-2.txt".into(),
                reused: false,
            }
        );
        let nested_history: Vec<_> = nested
            .messages
            .iter()
            .map(|m| (m.message.role(), m.message.content.as_str()))
            .collect();
        assert_eq!(
            nested_history,
            [
                (PersistedRole::User, "look in the archive"),
                (PersistedRole::Assistant, "Not in the archive."),
            ]
        );

        let second = stored[1].record.as_ref().expect("run 2 started");
        assert_eq!(
            second.end,
            RelayStepEnd::Failed {
                message: STOPPED_MESSAGE.into()
            }
        );
        assert_eq!(second.messages.len(), 1);
        assert_eq!(stored[2].record, None, "run 3 never started");
    }

    #[test]
    fn a_stored_call_writes_each_run_as_it_ends_and_leaves_only_the_stopped_for_its_result() {
        let mut call = CallRecorder::default();
        let stored_as = RelayCallId(7);
        let (first, second) = (AgentId(1), AgentId(2));
        let plan = planned_as(
            Some(stored_as),
            &["fetch the notes", "compare them", "summarise"],
        );
        let Some(RunsWrite::Planned { call: of, runs }) = call.record(&plan) else {
            panic!("the plan is written when it is announced");
        };
        assert_eq!((of, runs.len()), (stored_as, 3));
        assert!(call.record(&started(1, first)).is_none());
        assert!(call.record(&from_agent(first, delta("Found."))).is_none());
        assert!(call.record(&from_agent(first, LlmEvent::Done)).is_none());
        let ended = call.record(&answered(1, "/data/relay-1.txt", 900));
        let Some(RunsWrite::Ended { call: of, ended }) = ended else {
            panic!("a run is written when it ends");
        };
        assert_eq!((of, ended.step), (stored_as, 1));
        assert_eq!(ended.record.messages.len(), 1);
        assert_eq!(ended.record.handed_on.as_deref(), Some("{}"));
        assert!(call.record(&started(2, second)).is_none());

        let left = call.finish();
        assert_eq!(left.relay_call, Some(stored_as));
        assert!(left.agent_runs.is_empty());
        let [RunsWrite::Ended { ended, .. }] = left.stopped.as_slice() else {
            panic!("only the run still going is ended: {:?}", left.stopped);
        };
        let stopped = RelayStepEnd::Failed {
            message: STOPPED_MESSAGE.into(),
        };
        assert_eq!((ended.step, &ended.record.end), (2, &stopped));
    }
}
