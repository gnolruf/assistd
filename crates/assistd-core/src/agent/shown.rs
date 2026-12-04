//! A child's run under a calling turn: its events streamed on that turn's stream.

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use assistd_ipc::AgentId;
use assistd_llm::LlmEvent;
use assistd_tools::TurnContext;

use super::{Agent, AgentOutcome, AgentTask};

const EVENT_BUFFER: usize = 32;

impl Agent {
    /// Run this agent on `task` until it ends or `cancel` fires. `turn`, the calling turn,
    /// answers the run's prompts and streams `task`'s text and then the run's events as
    /// sub-agent `agent`'s.
    pub async fn run_shown(
        &self,
        task: AgentTask,
        cancel: CancellationToken,
        turn: &TurnContext,
        agent: AgentId,
    ) -> AgentOutcome {
        let handed = LlmEvent::Task {
            text: task.text.clone(),
        };
        turn.emit_from(agent, handed).await;
        let (tx, rx) = mpsc::channel(EVENT_BUFFER);
        let (outcome, ()) = tokio::join!(
            self.run(task, turn, tx, cancel),
            stream_run(rx, turn, agent)
        );
        outcome
    }
}

/// Stream what the run streams on `turn`'s stream as `agent`'s until it ends. Tool results
/// go without their attachments.
async fn stream_run(mut rx: mpsc::Receiver<LlmEvent>, turn: &TurnContext, agent: AgentId) {
    while let Some(event) = rx.recv().await {
        let event = match event {
            LlmEvent::ToolResult {
                id,
                name,
                result,
                read_host,
                accesses,
            } => LlmEvent::ToolResult {
                id,
                name,
                result: Box::new(result.without_attachments()),
                read_host,
                accesses,
            },
            event => event,
        };
        turn.emit_from(agent, event).await;
    }
}
