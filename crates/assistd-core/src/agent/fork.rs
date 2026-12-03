//! Forking: a child that goes on from a copy of the history of the agent whose tool call
//! is in flight.

use std::future::Future;
use std::sync::Arc;

use assistd_llm::{LlmError, LlmResult};
use assistd_tools::ToolRegistry;

use super::{Agent, AgentDefinition};

tokio::task_local! {
    /// The agent whose loop is running the tool call this task is in.
    static CALLER: Agent;
}

impl Agent {
    /// Run `call`, a tool call of this agent's, as the one [`Agent::fork_of_caller`]
    /// forks from.
    pub(super) async fn as_caller<F: Future>(&self, call: F) -> F::Output {
        CALLER.scope(self.clone(), call).await
    }

    /// A child of the agent whose tool call this task is in: that agent's definition
    /// offered `tools` in place of its own, over a copy of its history on its slot.
    /// Errors outside a tool call and when the history cannot be copied.
    pub async fn fork_of_caller(tools: Arc<ToolRegistry>) -> LlmResult<Agent> {
        let caller = CALLER
            .try_with(Agent::clone)
            .map_err(|_| LlmError::Unavailable("no agent's tool call is in flight".into()))?;
        let history = caller.history.forked_backend().await?;
        let definition = AgentDefinition {
            tools,
            planning_tools: None,
            ..caller.definition
        };
        Ok(caller.host.agent_over(history, definition))
    }
}
