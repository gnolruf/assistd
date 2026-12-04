//! Running a plan: its steps in order, each a sub-agent started in a new quarantine and
//! handed the reports of the earlier steps it names.

use std::collections::BTreeMap;
use std::future::Future;
use std::mem;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use thiserror::Error;
use tokio_util::sync::CancellationToken;
use tracing::{Instrument, info, info_span};

use assistd_ipc::{Access, AgentId, LlmEvent, RelayStepEnd};
use assistd_llm::COMPACTION_TARGET_PERCENT;
use assistd_tools::{
    Approval, ConfirmSource, ConfirmationGate, ConfirmationRequest, HostReads, MountedInput,
    Quarantine, QuarantineError, TurnContext,
};
use assistd_utils::time::saturating_millis;

use super::answers::kept_out_dir;
use super::artifacts::keep_out;
use super::brief::show_also;
use super::call::{Plan, Step};
use super::lane::SubAgentLane;
use super::quarantined::{SubAgentWorld, mounted_at, outside_quarantine, subagent_host_reads};
use super::report::{RelayReport, Returned, StepReport, SubAgentError, render_sharing, report_of};
use super::{CallEnd, Orchestrator};
use crate::agent::kept::{self, SubAgent};
use crate::agent::{Agent, AgentEnd, AgentTask, Permissions};

/// Introduces the reports a step is handed in its task.
const HANDOFF_INTRO: &str = "Earlier steps of this plan gave the reports below, each under \
     its step's number. The whole of an answer, after any working notes, is the file its \
     `artifacts` line names, and the files that step left for you are listed under that \
     line:";

/// Share of the history budget, in percent, the reports handed to one step take together.
/// They sit in its first message, which compaction never folds, so the share stays below
/// what compaction trims a history to.
const HANDOFF_PERCENT: u64 = 25;

const _: () = assert!(HANDOFF_PERCENT < COMPACTION_TARGET_PERCENT);

/// Why an agent's run gave no report.
#[derive(Debug, Error)]
pub(super) enum RunError {
    #[error(transparent)]
    Quarantine(#[from] QuarantineError),
    #[error(transparent)]
    SubAgent(#[from] SubAgentError),
    #[error("{0}")]
    Images(String),
}

/// A plan step that ended without a report, which ends the whole plan.
#[derive(Debug, Error)]
#[error("step {step} of {total}: {source}")]
pub(super) struct StepFailed {
    step: usize,
    total: usize,
    source: RunError,
}

/// What a step hands a later one: its report, and whether its history read this machine,
/// which the report and the files it left could then carry.
#[derive(Debug)]
pub(super) struct Handoff {
    report: RelayReport,
    pub(super) read_host: bool,
}

/// A handoff a step is given, with the number of the step it comes from.
#[derive(Debug)]
pub(super) struct Handed<'a> {
    step: usize,
    pub(super) handoff: &'a Handoff,
}

/// Where a step stands in its plan, counted from 1.
#[derive(Debug, Clone, Copy)]
pub(super) struct StepPosition {
    pub(super) step: usize,
    pub(super) steps: usize,
}

/// A run that reported: what it hands on, and its sub-agent when the run ended with the
/// model's own answer, which is when its history can take another turn.
#[derive(Debug)]
pub(super) struct StepRun {
    handoff: Handoff,
    sub_agent: Option<SubAgent>,
}

impl StepRun {
    /// The run's report. Its sub-agent, if the run left one to continue, is kept by the
    /// calling run under `name`, or a new name without one, which the report then gives.
    pub(super) fn into_report(self, name: Option<String>) -> RelayReport {
        let report = self.handoff.report;
        match self
            .sub_agent
            .and_then(|sub_agent| kept::keep(name, sub_agent))
        {
            Some(name) => report.continued_as(name),
            None => report,
        }
    }
}

/// Labels every prompt a step's commands raise with the step's task.
#[derive(Debug)]
struct StepGate {
    inner: Arc<dyn ConfirmationGate>,
    task: String,
}

#[async_trait]
impl ConfirmationGate for StepGate {
    async fn confirm(&self, turn: &TurnContext, mut request: ConfirmationRequest) -> Approval {
        request.source = ConfirmSource::Relay {
            task: self.task.clone(),
            run: None,
        };
        self.inner.confirm(turn, request).await
    }
}

impl Orchestrator {
    /// Run every step of `plan` inside one slot-stash guard, so the swap is paid once per
    /// plan, and end with the reports of its sinks.
    pub(super) async fn run_plan(&self, plan: Plan, turn: &TurnContext) -> CallEnd {
        tracing::Span::current().record("agents", plan.agents());
        info!(target: "assistd::relay", "relay started");
        let mut touched = Vec::new();
        let outcome = self
            .deps
            .slot_stash
            .preserve_across(self.run_steps(plan, turn, &mut touched))
            .await;
        if let Err(error) = &outcome {
            info!(target: "assistd::relay", %error, "relay ended without a report");
        }
        CallEnd::of(outcome, touched)
    }

    /// Run `sub_agent` on `task` as its next turn, streamed as `turn`'s sub-agent `agent`,
    /// and report it: its answer saved, what it left in `out` kept beside the answer, and
    /// what it touched outside its quarantine added to `touched`.
    pub(super) async fn report_from(
        &self,
        sub_agent: SubAgent,
        task: AgentTask,
        agent: AgentId,
        turn: &TurnContext,
        touched: &mut Vec<Access>,
    ) -> Result<StepRun, RunError> {
        let quarantined = turn.quarantined(sub_agent.host_reads.clone());
        let cancel = CancellationToken::new();
        let mut outcome = sub_agent
            .agent
            .run_shown(task, cancel, &quarantined, agent)
            .await;
        let input_dir = sub_agent.quarantine.input_dir();
        touched.extend(
            mem::take(&mut outcome.accesses)
                .into_iter()
                .filter_map(|access| outside_quarantine(access, &input_dir, &sub_agent.inputs)),
        );
        let read_host = sub_agent.host_reads.as_ref().is_some_and(HostReads::seen);
        let answered = matches!(outcome.end, AgentEnd::Answered | AgentEnd::ToolsWithdrawn);
        let answer_file = self.answer_file(read_host || turn.has_read_host());
        let report = report_of(outcome, answer_file).await?;
        let out_dir = sub_agent.quarantine.out_dir();
        let left = keep_out(out_dir, kept_out_dir(report.artifacts())).await;
        let mut report = report.leaving(left);
        report.map_inputs(&input_dir, &sub_agent.inputs);
        Ok(StepRun {
            handoff: Handoff { report, read_host },
            sub_agent: answered.then_some(sub_agent),
        })
    }

    /// Runs the steps in order, each handed what the steps it names came back with, and
    /// returns the sinks' reports. A quarantine is removed once its step has reported,
    /// except a sink's, whose sub-agent is kept for its report to name; what the
    /// sub-agents touched is added to `touched`.
    async fn run_steps(
        &self,
        plan: Plan,
        turn: &TurnContext,
        touched: &mut Vec<Access>,
    ) -> Result<Returned, StepFailed> {
        let steps = plan.rest.len() + 1;
        let handed_on = plan.handed_on();
        turn.emit(LlmEvent::RelayPlanned {
            steps: plan.steps().map(Step::plan).collect(),
        })
        .await;
        let mut handoffs: BTreeMap<usize, Handoff> = BTreeMap::new();
        let mut sinks: Vec<(usize, StepRun)> = Vec::new();
        for (step, number) in plan.into_steps().zip(1..) {
            let position = StepPosition {
                step: number,
                steps,
            };
            let spec = Arc::clone(&step.spec);
            let handed: Vec<Handed<'_>> = step
                .after
                .iter()
                .map(|earlier| Handed {
                    step: *earlier,
                    handoff: &handoffs[earlier],
                })
                .collect();
            let run = run_as_step(position, spec.name.as_str(), turn, |agent| {
                self.run_subagent(step, &handed, agent, turn, touched)
            })
            .await?;
            if handed_on.contains(&number) {
                handoffs.insert(number, run.handoff);
            } else {
                sinks.push((number, run));
            }
        }
        Ok(sinks
            .into_iter()
            .map(|(step, run)| StepReport {
                step,
                report: run.into_report(None),
            })
            .collect())
    }

    /// Start a sub-agent on `step` in a new quarantine as `turn`'s sub-agent `agent`,
    /// handed `handed`, and report its run.
    async fn run_subagent(
        &self,
        step: Step,
        handed: &[Handed<'_>],
        agent: AgentId,
        turn: &TurnContext,
        touched: &mut Vec<Access>,
    ) -> Result<StepRun, RunError> {
        let gate: Arc<dyn ConfirmationGate> = Arc::new(StepGate {
            inner: Arc::clone(&self.policy.gate),
            task: step.brief.task.clone(),
        });
        let (images, images_read) = step
            .brief
            .load_images(turn)
            .await
            .map_err(RunError::Images)?;
        touched.extend(images_read);
        let permissions = Permissions::from(&step.spec.capabilities);
        let egress = permissions.web.then(|| self.egress(Arc::clone(&gate)));
        let host_reads =
            subagent_host_reads(&permissions, &step.inputs, !images.is_empty(), handed);
        let mut inputs = step.inputs;
        for saved in handed
            .iter()
            .flat_map(|handed| handed.handoff.report.saved_paths())
        {
            show_also(&mut inputs, saved);
        }
        let quarantine =
            Quarantine::create(&self.deps.dir, &self.policy.sandbox, inputs.clone(), egress)
                .await?;
        let world = SubAgentWorld {
            quarantine: &quarantine,
            inputs: &inputs,
            sites: &step.sites,
            host_reads: host_reads.as_ref(),
        };
        let definition = self.subagent_definition(&step.spec, permissions, &world, gate, turn);
        let task = AgentTask {
            text: self.task_with_handed(step.brief.task, handed, &quarantine.input_dir(), &inputs),
            attachments: images,
        };
        let child = self
            .deps
            .host
            .child(definition)
            .map_err(SubAgentError::from)?;
        let sub_agent = SubAgent {
            agent: self.giving_way_with(child, turn),
            spec: step.spec,
            quarantine,
            inputs,
            host_reads,
        };
        self.report_from(sub_agent, task, agent, turn, touched)
            .await
    }

    /// `task` followed by the reports of `handed`, each naming its files where `inputs`
    /// shows them below `input_dir` and cut to an equal part of the share handed reports
    /// take; `task` alone when nothing is handed.
    fn task_with_handed(
        &self,
        task: String,
        handed: &[Handed<'_>],
        input_dir: &Path,
        inputs: &[MountedInput],
    ) -> String {
        if handed.is_empty() {
            return task;
        }
        let reports: Vec<StepReport> = handed
            .iter()
            .map(|handed| StepReport {
                step: handed.step,
                report: handed
                    .handoff
                    .report
                    .relocated(|saved| mounted_at(input_dir, inputs, saved)),
            })
            .collect();
        let handed = render_sharing(&reports, self.history_share(HANDOFF_PERCENT));
        format!("{task}\n\n{HANDOFF_INTRO}\n{handed}")
    }

    /// `child` with its model steps giving way on the lane `turn` holds, if it holds one:
    /// a step in flight is redone once the lane is held again, and its finished steps stand.
    fn giving_way_with(&self, child: Agent, turn: &TurnContext) -> Agent {
        match turn.lane() {
            Some(lane) => child.yielding_on(Arc::new(SubAgentLane {
                lane: Arc::clone(lane),
                slot_stash: Arc::clone(&self.deps.slot_stash),
            })),
            None => child,
        }
    }
}

/// Run `run` under its own span as step `position` of a call of `turn`, handed to a new
/// sub-agent of `turn` of the kind named `kind`, telling `turn` when it starts and how it
/// ends.
pub(super) async fn run_as_step<F, Fut>(
    position: StepPosition,
    kind: &str,
    turn: &TurnContext,
    run: F,
) -> Result<StepRun, StepFailed>
where
    F: FnOnce(AgentId) -> Fut,
    Fut: Future<Output = Result<StepRun, RunError>>,
{
    let span = info_span!(
        "relay_step",
        step = position.step,
        steps = position.steps,
        agent = kind
    );
    let number = u32::try_from(position.step).unwrap_or(u32::MAX);
    let agent = turn.next_agent_id();
    turn.emit(LlmEvent::RelayStepStarted {
        step: number,
        agent,
    })
    .await;
    let started_at = Instant::now();
    let outcome = Box::pin(run(agent)).instrument(span).await;
    let end = match &outcome {
        Ok(run) => RelayStepEnd::Answered {
            answer_file: run.handoff.report.artifacts().to_path_buf(),
        },
        Err(error) => RelayStepEnd::Failed {
            message: error.to_string(),
        },
    };
    turn.emit(step_ended(number, end, started_at)).await;
    outcome.map_err(|source| StepFailed {
        step: position.step,
        total: position.steps,
        source,
    })
}

/// The event that step `step`, started at `started_at`, has now ended with `end`.
pub(super) fn step_ended(step: u32, end: RelayStepEnd, started_at: Instant) -> LlmEvent {
    LlmEvent::RelayStepEnded {
        step,
        end,
        duration_ms: saturating_millis(started_at.elapsed()),
    }
}
