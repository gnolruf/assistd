//! Running a fork: a copy of the calling agent that goes on from its history with its
//! tools, of which the main agent's own refuse it, and hands back only its final message.

use std::sync::Arc;

use tokio_util::sync::CancellationToken;
use tracing::info;

use assistd_config::FORK_AGENT_NAME;
use assistd_ipc::{Access, AgentId, LlmEvent, RAISE_TOOL};
use assistd_llm::{LlmError, LlmResult};
use assistd_tools::TurnContext;

use super::brief::Brief;
use super::plan::{RunError, StepPosition, run_as_step};
use super::report::{RelayReport, report_of};
use super::{CallEnd, Orchestrator};
use crate::agent::{Agent, AgentTask};
use crate::planner::PLAN_MODE_TOOLS;
use crate::relay::RELAY;
use crate::relegate::RELEGATE;

/// Leads a fork's first message, before the brief.
const FORK_INTRO: &str = "You are now a fork of the agent whose conversation is above: a \
     copy that works on one task and then reports. The agent that forked you sees only your \
     final message, never your tool calls or their output, so that message must stand \
     alone: open with the answer, then give the facts behind it, each with the path or URL \
     it came from, and say plainly what you could not finish. Do this task and nothing \
     else, and do not ask the user what to do next. You cannot start sub-agents or \
     raise questions.\n\nTask:\n";

/// The result of a call a fork makes to a tool it is shown but may not use.
const WITHHELD_FROM_FORKS: &str = "[error] a fork cannot start sub-agents or background \
     runs, question the user or change plan mode. Do the task with your other tools, and report any question it \
     leaves open";

/// The result of a fork asked for where no agent's history can be copied.
const NOTHING_TO_FORK: &str = "[error] relay: a fork is not available here";

impl Orchestrator {
    /// Run a fork of `turn`'s agent on `brief` in `turn` itself, so its commands ask as the
    /// caller's do and its reads count as the caller's, and report its final message.
    pub(super) async fn run_fork(&self, brief: Brief, turn: &TurnContext) -> CallEnd {
        let fork = match fork_of_caller(turn).await {
            Ok(fork) => fork,
            Err(error) => {
                info!(target: "assistd::relay", %error, "cannot fork the calling agent");
                return CallEnd::refused(NOTHING_TO_FORK);
            }
        };
        info!(target: "assistd::relay", "fork started");
        turn.emit(LlmEvent::RelayPlanned {
            steps: vec![brief.planned(FORK_AGENT_NAME, Vec::new())],
        })
        .await;
        let mut touched = Vec::new();
        let report = run_as_step(StepPosition::ONLY, FORK_AGENT_NAME, turn, |agent| {
            self.report_from_fork(&fork, &brief, agent, turn, &mut touched)
        })
        .await;
        if let Err(error) = &report {
            info!(target: "assistd::relay", %error, "fork ended without a report");
        }
        CallEnd::of(report, touched)
    }

    /// Run `fork` on `brief` as `turn`'s sub-agent `agent` and report its final message,
    /// adding what it touched to `touched`.
    async fn report_from_fork(
        &self,
        fork: &Agent,
        brief: &Brief,
        agent: AgentId,
        turn: &TurnContext,
        touched: &mut Vec<Access>,
    ) -> Result<RelayReport, RunError> {
        let (attachments, images_read) = brief.load_images(turn).await.map_err(RunError::Images)?;
        touched.extend(images_read);
        let task = AgentTask {
            text: format!("{FORK_INTRO}{}", brief.task),
            attachments,
            handoff: None,
            finished_runs: Vec::new(),
        };
        let mut outcome = fork
            .run_shown(task, CancellationToken::new(), turn, agent)
            .await;
        touched.append(&mut outcome.accesses);
        Ok(report_of(outcome, self.answer_file(true)).await?)
    }
}

/// A fork of the agent whose tool call `turn` is, yielding on the lane `turn` holds. Its
/// tool list is the caller's unchanged, so its requests start with the prompt the server
/// has cached; `relay`, `relegate`, `raise` and the plan-mode tools refuse it.
async fn fork_of_caller(turn: &TurnContext) -> LlmResult<Agent> {
    let offered = turn
        .offered_tools()
        .ok_or_else(|| LlmError::Unavailable("no tool call is in flight".into()))?;
    let tools = offered.withholding(
        |name| [RELAY, RELEGATE, RAISE_TOOL].contains(&name) || PLAN_MODE_TOOLS.contains(&name),
        WITHHELD_FROM_FORKS,
    );
    let fork = Agent::fork_of_caller(Arc::new(tools)).await?;
    Ok(match turn.lane() {
        Some(lane) => fork.yielding_on(Arc::clone(lane)),
        None => fork,
    })
}
