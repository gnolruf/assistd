//! Running a plan: each step a sub-agent started in a new quarantine once the earlier
//! steps it names have reported, handed their reports, as many at once as have a lane.

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::mem;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use futures_util::StreamExt;
use futures_util::stream::FuturesUnordered;
use thiserror::Error;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use tracing::{Instrument, info, info_span};

use assistd_ipc::{Access, AgentId, LlmEvent, RelayStepEnd};
use assistd_llm::COMPACTION_TARGET_PERCENT;
use assistd_tools::policy::on_blocking_pool;
use assistd_tools::{
    Approval, ConfirmSource, ConfirmationGate, ConfirmationRequest, HostReads, MountedInput,
    Quarantine, QuarantineError, TurnContext,
};
use assistd_utils::time::saturating_millis;

use super::answers::kept_out_dir;
use super::artifacts::keep_out;
use super::brief::show_also;
use super::call::{Plan, Step};
use super::lane::{Seat, Seats};
use super::quarantined::{SubAgentWorld, mounted_at, outside_quarantine, subagent_host_reads};
use super::report::{RelayReport, Returned, StepReport, SubAgentError, render_sharing, report_of};
use super::{CallEnd, Orchestrator, RESULT_PERCENT};
use crate::agent::kept::{self, SubAgent};
use crate::agent::{AgentEnd, AgentTask, Permissions};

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

/// Follows a failed step's error when steps before it had reported, ahead of their files.
const SAVED_BEFORE_FAILURE: &str = "\nThe steps below reported before it, and what they \
     saved is kept. Use: these files, and relay only the work that is missing:";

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

/// A step that ended without a report, which ends its whole call.
#[derive(Debug, Error)]
#[error("{}{source}", .position.failure_lead())]
pub(super) struct StepFailed {
    position: StepPosition,
    source: RunError,
}

/// A plan ended by a failed step, with the answer file and kept directory of each step
/// that had reported by then.
#[derive(Debug)]
pub(super) struct PlanFailed {
    failed: StepFailed,
    saved: BTreeMap<usize, Vec<PathBuf>>,
}

impl fmt::Display for PlanFailed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.failed.fmt(f)?;
        if self.saved.is_empty() {
            return Ok(());
        }
        f.write_str(SAVED_BEFORE_FAILURE)?;
        for (step, paths) in &self.saved {
            let paths: Vec<String> = paths
                .iter()
                .map(|path| path.display().to_string())
                .collect();
            write!(f, "\n  step {step}: {}", paths.join(", "))?;
        }
        Ok(())
    }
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
pub(super) struct Handed {
    step: usize,
    pub(super) handoff: Arc<Handoff>,
}

/// A step's ties to the rest of its plan: the reports it is handed, and the tokens of its
/// own report sure to be shown where that goes.
#[derive(Debug)]
struct StepLinks {
    handed: Vec<Handed>,
    report_tokens: u32,
}

/// Where a step stands in its plan, counted from 1.
#[derive(Debug, Clone, Copy)]
pub(super) struct StepPosition {
    pub(super) step: usize,
    pub(super) steps: usize,
}

impl StepPosition {
    /// The one step of a call that runs a single agent.
    pub(super) const ONLY: Self = Self { step: 1, steps: 1 };

    /// What leads the error of a step that failed here: nothing for a call's only step.
    fn failure_lead(self) -> String {
        match self.steps {
            1 => String::new(),
            steps => format!("step {} of {steps}: ", self.step),
        }
    }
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

impl AsRef<RelayReport> for StepRun {
    fn as_ref(&self) -> &RelayReport {
        &self.handoff.report
    }
}

/// How a step's run ended, and what its sub-agent touched outside its quarantine.
#[derive(Debug)]
struct StepEnded {
    step: usize,
    touched: Vec<Access>,
    outcome: Result<StepRun, StepFailed>,
}

/// Puts the step's task before those a prompt from its sub-agent, or from one below it,
/// names. Prompts are asked one at a time among the steps of the plan, and so among every
/// agent under one call of the main agent.
#[derive(Debug)]
struct StepGate {
    /// The gate of the agent that made the call.
    inner: Arc<dyn ConfirmationGate>,
    task: String,
    asking: Arc<Mutex<()>>,
}

#[async_trait]
impl ConfirmationGate for StepGate {
    async fn confirm(&self, turn: &TurnContext, mut request: ConfirmationRequest) -> Approval {
        request.source = match request.source {
            ConfirmSource::Relay { mut tasks, run } => {
                tasks.insert(0, self.task.clone());
                ConfirmSource::Relay { tasks, run }
            }
            ConfirmSource::Main | ConfirmSource::Task { .. } => ConfirmSource::Relay {
                tasks: vec![self.task.clone()],
                run: None,
            },
        };
        let _asking = self.asking.lock().await;
        self.inner.confirm(turn, request).await
    }
}

impl Orchestrator {
    /// Run every step of `plan` and end with the reports of its sinks.
    pub(super) async fn run_plan(&self, plan: Plan, turn: &TurnContext) -> CallEnd {
        tracing::Span::current().record("agents", plan.agents());
        info!(target: "assistd::relay", "relay started");
        let mut touched = Vec::new();
        let outcome = self.run_steps(plan, turn, &mut touched).await;
        if let Err(error) = &outcome {
            info!(target: "assistd::relay", error = %error.failed, "relay ended without a report");
        }
        CallEnd::of(outcome, touched)
    }

    /// Run `sub_agent` in `seat` on `task` as its next turn, streamed as `turn`'s sub-agent
    /// `agent`, and report it: its answer and what it left in `out` saved and shown to
    /// `turn`'s agent, and what it touched outside its quarantine added to `touched`.
    pub(super) async fn report_from(
        &self,
        sub_agent: SubAgent,
        task: AgentTask,
        agent: AgentId,
        seat: &Seat<'_>,
        turn: &TurnContext,
        touched: &mut Vec<Access>,
    ) -> Result<StepRun, RunError> {
        let quarantined = turn
            .quarantined(
                Arc::clone(&sub_agent.quarantine),
                sub_agent.host_reads.clone(),
            )
            .with_user_images(&task.attachments);
        let quarantined = seat.turn_of_seated(quarantined);
        let cancel = CancellationToken::new();
        let mut outcome = seat
            .seated(&sub_agent, turn)
            .run_shown(task, cancel, &quarantined, agent)
            .await;
        sub_agent.slot.rest();
        let input_dir = sub_agent.quarantine.input_dir();
        let inputs = sub_agent.quarantine.inputs();
        touched.extend(
            mem::take(&mut outcome.accesses)
                .into_iter()
                .filter_map(|access| outside_quarantine(access, &input_dir, &inputs)),
        );
        let read_host = sub_agent.host_reads.as_ref().is_some_and(HostReads::seen);
        let answered = matches!(outcome.end, AgentEnd::Answered | AgentEnd::ToolsWithdrawn);
        let answer_file = self.answer_file(read_host || turn.chain_has_read_host());
        let report = report_of(outcome, answer_file).await?;
        let out_dir = sub_agent.quarantine.out_dir();
        let left = keep_out(out_dir, kept_out_dir(report.saved_as())).await;
        let mut report = report.leaving(left);
        report.map_inputs(&input_dir, &inputs);
        let report = shown_to_caller(report, turn).await?;
        Ok(StepRun {
            handoff: Handoff { report, read_host },
            sub_agent: answered.then_some(sub_agent),
        })
    }

    /// Runs each step once the steps it names have reported, handed what they came back
    /// with, and returns the sinks' reports. A quarantine is removed once its step has
    /// reported, except a sink's, whose sub-agent is kept for its report to name; what the
    /// sub-agents touched is added to `touched`. The first step to fail ends the others,
    /// and the error names what the steps that had reported saved.
    async fn run_steps(
        &self,
        plan: Plan,
        turn: &TurnContext,
        touched: &mut Vec<Access>,
    ) -> Result<Returned, PlanFailed> {
        let steps = plan.rest.len() + 1;
        let handed_beside = plan.handed_beside();
        let sink_count = steps - handed_beside.len();
        turn.emit(LlmEvent::RelayPlanned {
            steps: plan.steps().map(Step::plan).collect(),
        })
        .await;
        let seats = Seats::default();
        let mut waiting: Vec<(usize, Step)> = (1..).zip(plan.into_steps()).collect();
        let mut handoffs: BTreeMap<usize, Arc<Handoff>> = BTreeMap::new();
        let mut sinks: BTreeMap<usize, StepRun> = BTreeMap::new();
        let mut saved: BTreeMap<usize, Vec<PathBuf>> = BTreeMap::new();
        let mut running = FuturesUnordered::new();
        loop {
            let ready = waiting.extract_if(.., |(_, step)| {
                step.after
                    .iter()
                    .all(|earlier| handoffs.contains_key(earlier))
            });
            for (step, ready) in ready {
                let handed = ready
                    .after
                    .iter()
                    .map(|earlier| Handed {
                        step: *earlier,
                        handoff: Arc::clone(&handoffs[earlier]),
                    })
                    .collect();
                let links = StepLinks {
                    handed,
                    report_tokens: self.report_tokens(handed_beside.get(&step), sink_count),
                };
                let position = StepPosition { step, steps };
                running.push(self.run_seated(ready, position, links, &seats, turn));
            }
            let Some(ended) = running.next().await else {
                break;
            };
            touched.extend(ended.touched);
            let run = ended.outcome.map_err(|failed| PlanFailed {
                failed,
                saved: mem::take(&mut saved),
            })?;
            saved.insert(ended.step, run.handoff.report.saved_paths().collect());
            if handed_beside.contains_key(&ended.step) {
                handoffs.insert(ended.step, Arc::new(run.handoff));
            } else {
                sinks.insert(ended.step, run);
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

    /// The tokens of a step's report sure to be shown where it goes. For a step handed on,
    /// an equal part of what the reports handed to one step take, among the `beside` most
    /// any step is handed with it; for a sink, of what a call's result takes, among `sinks`.
    fn report_tokens(&self, beside: Option<&usize>, sinks: usize) -> u32 {
        let (percent, sharing) = match beside {
            Some(most) => (HANDOFF_PERCENT, *most),
            None => (RESULT_PERCENT, sinks),
        };
        self.history_share(percent) / u32::try_from(sharing).unwrap_or(u32::MAX).max(1)
    }

    /// Run `step` as the step at `position` of a plan of `turn` with `links` to its other
    /// steps, once one of `seats` is free for its sub-agent.
    async fn run_seated(
        &self,
        step: Step,
        position: StepPosition,
        links: StepLinks,
        seats: &Seats,
        turn: &TurnContext,
    ) -> StepEnded {
        let seat = seats.seat(turn).await;
        let spec = Arc::clone(&step.spec);
        let mut touched = Vec::new();
        let outcome = run_as_step(position, spec.name.as_str(), turn, |agent| {
            self.run_subagent(step, &links, agent, &seat, turn, &mut touched)
        })
        .await;
        StepEnded {
            step: position.step,
            touched,
            outcome,
        }
    }

    /// Start a sub-agent on `step` in a new quarantine as `turn`'s sub-agent `agent` in
    /// `seat`, handed what `links` holds, and report its run.
    async fn run_subagent(
        &self,
        step: Step,
        links: &StepLinks,
        agent: AgentId,
        seat: &Seat<'_>,
        turn: &TurnContext,
        touched: &mut Vec<Access>,
    ) -> Result<StepRun, RunError> {
        let handed = links.handed.as_slice();
        let gate: Arc<dyn ConfirmationGate> = Arc::new(StepGate {
            inner: Arc::clone(self.gate()),
            task: step.brief.task.clone(),
            asking: Arc::clone(&seat.asking),
        });
        let (images, images_read) = step
            .brief
            .load_images(turn)
            .await
            .map_err(RunError::Images)?;
        touched.extend(images_read);
        let permissions = Permissions::from(step.spec.as_ref());
        let egress = permissions
            .web_access
            .then(|| self.egress(Arc::clone(&gate)));
        let host_reads = subagent_host_reads(
            &permissions,
            &step.inputs,
            !images.is_empty(),
            handed,
            self.reported_host_data(&step.spec),
            turn,
        );
        let mut inputs = step.inputs;
        for saved in handed
            .iter()
            .flat_map(|handed| handed.handoff.report.saved_paths())
        {
            show_also(&mut inputs, saved);
        }
        let quarantine = Quarantine::create(
            &self.deps.dir,
            &self.policy.sandbox,
            inputs,
            &turn.file_scope(),
            egress,
        )
        .await?;
        let quarantine = Arc::new(quarantine);
        let inputs = quarantine.inputs();
        let world = SubAgentWorld {
            quarantine: &quarantine,
            sites: &step.sites,
            host_reads: host_reads.as_ref(),
        };
        let definition = self.subagent_definition(
            &step.spec,
            permissions,
            &world,
            links.report_tokens,
            gate,
            turn,
        );
        let task = AgentTask {
            text: self.task_with_handed(step.brief.task, handed, &quarantine.input_dir(), &inputs),
            attachments: images,
            handoff: None,
        };
        let child = self
            .deps
            .host
            .child(definition)
            .map_err(SubAgentError::from)?;
        let sub_agent = SubAgent {
            agent: child,
            slot: self.deps.slot_stash.sub_agent(),
            spec: step.spec,
            quarantine,
            host_reads,
        };
        self.report_from(sub_agent, task, agent, seat, turn, touched)
            .await
    }

    /// `task` followed by the reports of `handed`, each naming its files where `inputs`
    /// shows them below `input_dir` and cut to an equal part of the share handed reports
    /// take; `task` alone when nothing is handed.
    fn task_with_handed(
        &self,
        task: String,
        handed: &[Handed],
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
}

/// `report` as `turn`'s agent is shown it. To an agent in a quarantine the saved answer
/// and the kept directory are mounted among its inputs, and named where it sees them.
async fn shown_to_caller(
    report: RelayReport,
    turn: &TurnContext,
) -> Result<RelayReport, QuarantineError> {
    let Some(caller) = turn.quarantine().cloned() else {
        return Ok(report);
    };
    let saved: Vec<PathBuf> = report.saved_paths().collect();
    let seen = on_blocking_pool(move || {
        saved
            .into_iter()
            .map(|saved| Ok((caller.show_also(&saved)?, saved)))
            .collect::<Result<Vec<_>, QuarantineError>>()
    })
    .await?;
    Ok(report.relocated(|saved| {
        seen.iter()
            .find(|(_, on_host)| on_host == saved)
            .map_or_else(|| saved.to_path_buf(), |(seen_at, _)| seen_at.clone())
    }))
}

/// Run `run` under its own span as step `position` of a call of `turn`, handed to a new
/// sub-agent of `turn` of the kind named `kind`, telling `turn` when it starts and how it
/// ends.
pub(super) async fn run_as_step<F, Fut, Reported>(
    position: StepPosition,
    kind: &str,
    turn: &TurnContext,
    run: F,
) -> Result<Reported, StepFailed>
where
    F: FnOnce(AgentId) -> Fut,
    Fut: Future<Output = Result<Reported, RunError>>,
    Reported: AsRef<RelayReport>,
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
        Ok(reported) => RelayStepEnd::Answered {
            answer_file: reported.as_ref().saved_as().to_path_buf(),
        },
        Err(error) => RelayStepEnd::Failed {
            message: error.to_string(),
        },
    };
    turn.emit(LlmEvent::RelayStepEnded {
        step: number,
        end,
        duration_ms: saturating_millis(started_at.elapsed()),
    })
    .await;
    outcome.map_err(|source| StepFailed { position, source })
}
