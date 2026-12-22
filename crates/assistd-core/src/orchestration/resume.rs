//! Resuming a plan: what a `relay` call that names an earlier call of its session takes
//! from that call's stored runs, so that only the runs that gave no report run again.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::Value;
use tracing::info;

use assistd_ipc::{RelayCallId, RelayStepPlan};
use assistd_memory::{PersistedAgentRun, RunKind, StoredRelayCall};
use assistd_tools::{ToolError, TurnContext};

use super::Orchestrator;
use super::call::{Call, Plan};
use super::map::Part;
use super::plan::Handoff;

/// The argument that names the stored call to resume.
pub(crate) const RESUME: &str = "resume";

/// The handoffs a plan takes from the stored call it resumes, in place of running the
/// runs that gave them.
#[derive(Debug, Default)]
pub(crate) struct Reused {
    /// The handoff of each step that is not run again, by the step's number.
    steps: BTreeMap<usize, Arc<Handoff>>,
    /// The parts each map step that runs again had turned into, by the step's number.
    parts: BTreeMap<usize, Vec<StoredPart>>,
}

impl Reused {
    /// What `plan` takes from `stored`, the call it was read from: the handoff of each
    /// step that reported after every step it waited on is itself taken, and for a map
    /// step that waited on such steps and gave no report, the parts it turned into.
    fn of(stored: &StoredRelayCall, plan: &Plan) -> Self {
        let mut reused = Self::default();
        for (number, step) in (1..).zip(plan.steps()) {
            let waited_on = step.waits_on();
            if !waited_on
                .iter()
                .all(|earlier| reused.steps.contains_key(earlier))
            {
                continue;
            }
            let ran = stored.runs.get(number - 1);
            let Some(run) = ran.filter(|run| is_step(run, &step.plan())) else {
                continue;
            };
            match handoff_of(run) {
                Some(handoff) => {
                    reused.steps.insert(number, handoff);
                }
                None if step.map.is_some() => {
                    reused.parts.insert(number, parts_of(stored, number));
                }
                None => {}
            }
        }
        reused
    }

    /// The handoff step `step` is not run again for.
    pub(super) fn step(&self, step: usize) -> Option<Arc<Handoff>> {
        self.steps.get(&step).cloned()
    }

    /// For each of `parts`, which map step `step` turns into, the handoff it is not run
    /// again for: that of the stored part in its place, when every part it joins is taken
    /// too. None is taken unless the stored parts had these tasks in this order.
    pub(super) fn parts(&self, step: usize, parts: &[Part]) -> Vec<Option<Arc<Handoff>>> {
        let stored = self.parts.get(&step).filter(|stored| {
            stored.len() == parts.len()
                && stored
                    .iter()
                    .zip(parts)
                    .all(|(stored, part)| stored.task == part.task())
        });
        let Some(stored) = stored else {
            return vec![None; parts.len()];
        };
        let mut taken: Vec<Option<Arc<Handoff>>> = Vec::with_capacity(parts.len());
        for (stored, part) in stored.iter().zip(parts) {
            let joins_taken = part.joins.iter().all(|joined| taken[*joined].is_some());
            taken.push(stored.handoff.clone().filter(|_| joins_taken));
        }
        taken
    }

    fn steps_taken(&self) -> usize {
        self.steps.len()
    }
}

/// One part a map step of the resumed call turned into.
#[derive(Debug)]
struct StoredPart {
    task: String,
    /// What it handed on; `None` when it gave no report.
    handoff: Option<Arc<Handoff>>,
}

impl Orchestrator {
    /// The plan stored call `stored` of `turn`'s session started, to run from where that
    /// call left it. Errors when the session holds no such call, or its plan can no
    /// longer be read as it was.
    pub(crate) async fn resume(
        &self,
        stored: RelayCallId,
        turn: &TurnContext,
    ) -> Result<Call, ToolError> {
        let found = match turn.relay_log() {
            Some(log) => log.stored(stored).await,
            None => None,
        };
        let Some(found) = found else {
            return Err(ToolError::InvalidArgs(format!(
                "no relay call {stored} of this session started a plan. Use: the number a \
                 relay result of this session gave its call, or a new call with its own steps"
            )));
        };
        let unreadable = |why: String| {
            ToolError::InvalidArgs(format!(
                "the plan of relay call {stored} can no longer be run as it was: {why}. Use: \
                 a new call with its own steps"
            ))
        };
        let arguments: Value = serde_json::from_str(&found.arguments)
            .map_err(|error| unreadable(error.to_string()))?;
        let mut plan = Plan::parse(&arguments, &self.agents, &turn.file_scope(), self.limits())
            .map_err(|error| unreadable(error.to_string()))?;
        plan.reused = Reused::of(&found, &plan);
        info!(
            target: "assistd::relay",
            call = %stored,
            steps_taken = plan.reused.steps_taken(),
            "resuming a stored plan"
        );
        Ok(Call::Plan(Box::new(plan)))
    }
}

/// What an agent is told of the plan of stored call `call` when runs of it gave no report.
pub(crate) fn resume_hint(call: RelayCallId) -> String {
    format!(
        "[relay call {call}: its plan is stored with the report of each run that gave one. \
         Use: relay {{\"{RESUME}\": {call}}} to run only the runs that gave none, each as it \
         was planned]"
    )
}

/// Whether stored `run` is the step announced as `planned`.
fn is_step(run: &PersistedAgentRun, planned: &RelayStepPlan) -> bool {
    let map = match &run.kind {
        RunKind::Step => None,
        RunKind::Map(map) => Some(map),
        RunKind::Part { .. } | RunKind::Check { .. } => return false,
    };
    map == planned.map.as_ref()
        && run.task == planned.task
        && run.agent == planned.agent
        && run.after == planned.after
}

/// What stored `run` handed on; `None` when it gave no report, the report was not stored,
/// or it stopped at questions that were never answered, so that it runs again.
fn handoff_of(run: &PersistedAgentRun) -> Option<Arc<Handoff>> {
    let stored = run.record.as_ref()?.handed_on.as_deref()?;
    Handoff::from_stored(stored)
        .filter(|handoff| !handoff.asks())
        .map(Arc::new)
}

/// The parts map step `step` of `stored` turned into, in the order they were announced.
fn parts_of(stored: &StoredRelayCall, step: usize) -> Vec<StoredPart> {
    let of_step = |run: &&PersistedAgentRun| matches!(run.kind, RunKind::Part { of } if usize::try_from(of) == Ok(step));
    stored
        .runs
        .iter()
        .filter(of_step)
        .map(|run| StoredPart {
            task: run.task.clone(),
            handoff: handoff_of(run),
        })
        .collect()
}
