//! A backend whose model steps give way to the user's interaction on a lane.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::mpsc;

use assistd_ipc::{Attachment, StatusKind};
use assistd_llm::{
    LlmError, LlmEvent, LlmResult, StepOutcome, ToolCall, ToolResultPayload, TurnBackend,
};
use assistd_tools::YieldableLane;

use super::Agent;
use crate::recovery::{Component, StatusSeverity};

/// Why a yielded step ended without running.
const CANCELLED_WHILE_YIELDED: &str = "the task run was cancelled while it waited for the model";

/// A backend whose model steps give way on `lane`: before each step, and mid-step by
/// discarding what streamed so far.
#[derive(Debug)]
struct YieldingBackend {
    inner: Arc<dyn TurnBackend>,
    lane: Arc<dyn YieldableLane>,
}

impl Agent {
    /// This agent with every model step of its loop giving way on `lane`.
    pub fn yielding_on(self, lane: Arc<dyn YieldableLane>) -> Self {
        let inner = Arc::clone(&self.history) as Arc<dyn TurnBackend>;
        self.driven_through(Arc::new(YieldingBackend { inner, lane }))
    }
}

#[async_trait]
impl TurnBackend for YieldingBackend {
    async fn push_user(&self, text: String, attachments: Vec<Attachment>) -> LlmResult<()> {
        self.inner.push_user(text, attachments).await
    }

    async fn push_tool_calls(&self, calls: Vec<ToolCall>) -> LlmResult<()> {
        self.inner.push_tool_calls(calls).await
    }

    async fn push_tool_results(&self, results: Vec<ToolResultPayload>) -> LlmResult<()> {
        self.inner.push_tool_results(results).await
    }

    async fn step(&self, tools: Vec<Value>, tx: mpsc::Sender<LlmEvent>) -> LlmResult<StepOutcome> {
        loop {
            if self.lane.give_way().await.is_none() {
                return Err(LlmError::Unavailable(CANCELLED_WHILE_YIELDED.into()));
            }
            tokio::select! {
                biased;
                outcome = self.inner.step(tools.clone(), tx.clone()) => return outcome,
                () = self.lane.yield_requested() => announce_discarded_step(&tx).await,
            }
        }
    }

    async fn push_interrupted_reply(&self, reply: String) -> LlmResult<()> {
        self.inner.push_interrupted_reply(reply).await
    }

    async fn set_transient_note(&self, text: String) -> LlmResult<()> {
        self.inner.set_transient_note(text).await
    }
}

async fn announce_discarded_step(tx: &mpsc::Sender<LlmEvent>) {
    let _ = tx.send(LlmEvent::StepDiscarded).await;
    let _ = tx
        .send(LlmEvent::Status {
            severity: StatusSeverity::Info,
            component: Component::Llm,
            event: StatusKind::YieldedToUser,
            message: "paused for the user's conversation; this step reruns when the task resumes"
                .into(),
        })
        .await;
}
