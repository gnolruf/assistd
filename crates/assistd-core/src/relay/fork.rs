//! A relay to a fork: a copy of the calling agent that goes on from its history with its
//! tools, of which `relay` refuses it, and hands back only its final message.

use std::sync::Arc;
use std::time::Instant;

use tokio_util::sync::CancellationToken;
use tracing::info;

use assistd_config::FORK_AGENT_NAME;
use assistd_ipc::{LlmEvent, RelayStepEnd, RelayStepPlan};
use assistd_llm::{LlmError, LlmResult};
use assistd_tools::{ToolOutput, TurnContext};

use super::brief::Brief;
use super::subagent::{report_of, run_shown};
use super::{RELAY, RelayError, RelayTool, step_ended};
use crate::agent::{Agent, AgentTask};
use crate::planner::PLAN_MODE_TOOLS;

/// Leads a fork's first message, before the brief.
const FORK_INTRO: &str = "You are now a fork of the agent whose conversation is above: a \
     copy that works on one task and then reports. The agent that forked you sees only your \
     final message, never your tool calls or their output, so that message must stand \
     alone: open with the answer, then give the facts behind it, each with the path or URL \
     it came from, and say plainly what you could not finish. Do this task and nothing \
     else, and do not ask the user what to do next. You cannot start sub-agents.\n\nTask:\n";

/// The result of a call a fork makes to a tool it is shown but may not use.
const WITHHELD_FROM_FORKS: &str = "[error] a fork cannot start sub-agents or change plan \
     mode. Do the task with your other tools and report";

/// The result of a fork asked for where no agent's history can be copied.
const NOTHING_TO_FORK: &str = "[error] relay: a fork is not available here";

impl RelayTool {
    /// Run a fork of `turn`'s agent on `brief` in `turn` itself, so its commands ask as the
    /// caller's do and its reads count as the caller's, and report its final message.
    pub(super) async fn relay_to_fork(
        &self,
        brief: Brief,
        turn: &TurnContext,
        start: Instant,
    ) -> ToolOutput {
        let fork = match fork_of_caller(turn).await {
            Ok(fork) => fork,
            Err(error) => {
                info!(target: "assistd::relay", %error, "cannot fork the calling agent");
                return ToolOutput::failed(NOTHING_TO_FORK, start.elapsed());
            }
        };
        info!(target: "assistd::relay", "fork started");
        turn.emit(LlmEvent::RelayPlanned {
            steps: vec![RelayStepPlan {
                description: brief.description.clone(),
                task: brief.task.clone(),
                agent: FORK_AGENT_NAME.to_string(),
            }],
        })
        .await;
        let agent = turn.next_agent_id();
        turn.emit(LlmEvent::RelayStepStarted { step: 1, agent })
            .await;
        let started_at = Instant::now();
        let mut touched = Vec::new();
        let report = async {
            let (attachments, images_read) =
                brief.load_images(turn).await.map_err(RelayError::Images)?;
            touched.extend(images_read);
            let task = AgentTask {
                text: format!("{FORK_INTRO}{}", brief.task),
                attachments,
            };
            let mut outcome = run_shown(fork, task, CancellationToken::new(), turn, agent).await;
            touched.append(&mut outcome.accesses);
            let report = report_of(outcome, self.answer_file(true)).await?;
            Ok::<_, RelayError>(report)
        }
        .await;
        let end = match &report {
            Ok(report) => RelayStepEnd::Answered {
                answer_file: report.artifacts().to_path_buf(),
            },
            Err(error) => RelayStepEnd::Failed {
                message: error.to_string(),
            },
        };
        turn.emit(step_ended(1, end, started_at)).await;
        let output = match report {
            Ok(report) => ToolOutput::text(report.render(self.result_tokens()), start.elapsed()),
            Err(error) => {
                info!(target: "assistd::relay", %error, "fork ended without a report");
                ToolOutput::failed(format!("[error] relay: {error}"), start.elapsed())
            }
        };
        ToolOutput {
            accesses: touched,
            ..output
        }
    }
}

/// A fork of the agent whose tool call `turn` is, each model step giving way on the lane
/// `turn` holds. It is sent that agent's tool list unchanged, so its requests start with
/// the prompt the server has cached, but `relay` and the tools that move the turn in or
/// out of plan mode refuse it.
async fn fork_of_caller(turn: &TurnContext) -> LlmResult<Agent> {
    let offered = turn
        .offered_tools()
        .ok_or_else(|| LlmError::Unavailable("no tool call is in flight".into()))?;
    let tools = offered.withholding(
        |name| name == RELAY || PLAN_MODE_TOOLS.contains(&name),
        WITHHELD_FROM_FORKS,
    );
    let fork = Agent::fork_of_caller(Arc::new(tools)).await?;
    Ok(match turn.lane() {
        Some(lane) => fork.yielding_on(Arc::clone(lane)),
        None => fork,
    })
}
