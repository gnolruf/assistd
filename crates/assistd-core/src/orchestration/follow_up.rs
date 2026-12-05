//! Running a follow-up, which continues a sub-agent the calling run kept: the caller's
//! message, with any images, is the sub-agent's next user turn, over the history and in
//! the quarantine it already has.

use std::sync::Arc;

use tracing::info;

use assistd_ipc::{LlmEvent, RelayStepPlan};
use assistd_tools::{HostReads, TurnContext};

use super::call::FollowUp;
use super::lane::Seats;
use super::plan::{StepPosition, run_as_step};
use super::{CallEnd, Orchestrator, WEB_RELAY_DECLINED};
use crate::agent::{AgentTask, kept};

impl Orchestrator {
    /// Send `follow_up`'s task and images to the sub-agent it names as that sub-agent's
    /// next turn and report its new final message, asking first as a new relay to the web
    /// would. A sub-agent sent images has read this machine from then on.
    pub(super) async fn run_follow_up(&self, follow_up: FollowUp, turn: &TurnContext) -> CallEnd {
        let FollowUp { name, brief } = follow_up;
        let Some(mut sub_agent) = kept::take(&name) else {
            return CallEnd::refused(not_kept(&name));
        };
        let (images, mut touched) = match brief.load_images(turn).await {
            Ok(loaded) => loaded,
            Err(error) => {
                kept::keep(Some(name), sub_agent);
                return CallEnd::refused(format!("[error] relay: {error}"));
            }
        };
        let on_web = sub_agent.spec.capabilities.web;
        if on_web && !self.web_tasks_confirmed(&[&brief.task], turn).await {
            kept::keep(Some(name), sub_agent);
            return CallEnd::refused(WEB_RELAY_DECLINED);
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
                after: Vec::new(),
            }],
        })
        .await;
        let task = AgentTask {
            text: brief.task,
            attachments: images,
        };
        let only_step = StepPosition { step: 1, steps: 1 };
        let seats = Seats::default();
        let seat = self.seat(turn, &seats).await;
        let outcome = run_as_step(only_step, spec.name.as_str(), turn, |agent| {
            self.report_from(sub_agent, task, agent, &seat, turn, &mut touched)
        })
        .await;
        let report = outcome.map(|run| run.into_report(Some(name)));
        if let Err(error) = &report {
            info!(target: "assistd::relay", %error, "relay ended without a report");
        }
        CallEnd::of(report, touched)
    }
}

/// The result of a call that continues a sub-agent the run does not keep.
fn not_kept(name: &str) -> String {
    format!(
        "[error] relay: no sub-agent named {name:?} can be continued. One is kept only until \
         the turn that started it ends, and only while its last run ended with an answer. \
         Use: a new relay with `agent` and the whole task restated"
    )
}
