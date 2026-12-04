//! A relay that continues a sub-agent the calling run kept: the caller's message, with
//! any images, is the sub-agent's next user turn, over the history and in the quarantine
//! it already has.

use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;
use tracing::info;

use assistd_ipc::{LlmEvent, RelayStepPlan};
use assistd_tools::{HostReads, ToolOutput, TurnContext};

use super::brief::Brief;
use super::{RelayTool, StepPosition, WEB_RELAY_DECLINED, has_field, run_as_step};
use crate::agent::{AgentTask, kept};

/// What a continuing call may not pass: the sub-agent is as its first relay made it.
const FIXED_BY_FIRST_RELAY: [&str; 4] = ["agent", "inputs", "sites", "steps"];

/// A `relay` call that continues the sub-agent kept as `name` with `brief`'s task.
#[derive(Debug)]
pub(super) struct FollowUp {
    pub(super) name: String,
    brief: Brief,
}

impl FollowUp {
    /// Refuses a `continue` that is not a name, and anything beside `description`, `task`
    /// and `attachments` passed with it.
    pub(super) fn parse(args: &Value) -> Result<Self, String> {
        let name = args
            .get("continue")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or("`continue` must be the name a relay report gave its sub-agent")?;
        if let Some(field) = FIXED_BY_FIRST_RELAY
            .into_iter()
            .find(|field| hands_over(args, field))
        {
            return Err(format!(
                "a relay with `continue` takes no `{field}`: the sub-agent keeps what it was \
                 started with. Pass `description` and `task`, your next message to it"
            ));
        }
        Ok(Self {
            name: name.to_string(),
            brief: Brief::parse(args)?,
        })
    }

    pub(super) fn has_images(&self) -> bool {
        self.brief.has_images()
    }
}

impl RelayTool {
    /// Send `follow_up`'s task and images to the sub-agent it names as that sub-agent's
    /// next turn and report its new final message, asking first as a new relay to the web
    /// would. A sub-agent sent images has read this machine from then on.
    pub(super) async fn relay_follow_up(
        &self,
        follow_up: FollowUp,
        turn: &TurnContext,
        start: Instant,
    ) -> ToolOutput {
        let FollowUp { name, brief } = follow_up;
        let Some(mut sub_agent) = kept::take(&name) else {
            return ToolOutput::failed(not_kept(&name), start.elapsed());
        };
        let (images, mut touched) = match brief.load_images(turn).await {
            Ok(loaded) => loaded,
            Err(error) => {
                kept::keep(Some(name), sub_agent);
                return ToolOutput::failed(format!("[error] relay: {error}"), start.elapsed());
            }
        };
        let on_web = sub_agent.spec.capabilities.web;
        if on_web && !self.web_tasks_confirmed(&[&brief.task], turn).await {
            kept::keep(Some(name), sub_agent);
            return ToolOutput::failed(WEB_RELAY_DECLINED, start.elapsed());
        }
        if !images.is_empty() {
            sub_agent
                .host_reads
                .get_or_insert_with(HostReads::default)
                .record();
        }
        info!(target: "assistd::relay", sub_agent = %name, "relay continued");
        let spec = Arc::clone(&sub_agent.spec);
        turn.emit(LlmEvent::RelayPlanned {
            steps: vec![RelayStepPlan {
                description: brief.description,
                task: brief.task.clone(),
                agent: spec.name.as_str().to_owned(),
            }],
        })
        .await;
        let task = AgentTask {
            text: brief.task,
            attachments: images,
        };
        let only_step = StepPosition { step: 1, steps: 1 };
        let run = run_as_step(only_step, spec.name.as_str(), turn, |agent| {
            self.report_from(sub_agent, task, agent, turn, &mut touched)
        });
        let outcome = self.deps.slot_stash.preserve_across(run).await;
        let report = outcome.map(|run| run.into_report(Some(name)));
        self.relay_output(report, touched, start)
    }
}

/// Whether `args` gives `field` a value other than an empty list.
fn hands_over(args: &Value, field: &str) -> bool {
    has_field(args, field)
        && args[field]
            .as_array()
            .is_none_or(|handed| !handed.is_empty())
}

/// The result of a call that continues a sub-agent the run does not keep.
fn not_kept(name: &str) -> String {
    format!(
        "[error] relay: no sub-agent named {name:?} can be continued. One is kept only until \
         the turn that started it ends, and only while its last run ended with an answer. \
         Use: a new relay with `agent` and the whole task restated"
    )
}
