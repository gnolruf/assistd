//! The sub-agents the daemon's relays run, which a turn or a task can be handed to by name.

use std::sync::Arc;

use thiserror::Error;

use assistd_config::AgentSpec;
use assistd_ipc::{Handoff, OfferedAgent};

/// Why a turn or a task cannot be handed to the sub-agent it names.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum HandoffRefused {
    #[error(
        "the daemon offers no sub-agent named {0:?}; one saved since it started needs a restart"
    )]
    UnknownAgent(String),

    #[error("the sub-agent {0:?} reads no files, so it cannot be handed any")]
    ReadsNoFiles(String),
}

/// The definitions a `relay` call may name; empty while the model has no tools.
#[derive(Debug, Clone, Default)]
pub struct OfferedAgents(Arc<[AgentSpec]>);

impl OfferedAgents {
    pub fn new(agents: Vec<AgentSpec>) -> Self {
        Self(agents.into())
    }

    /// Errors when no definition has the name `handoff` gives, or the one that does is
    /// handed inputs it may not read.
    pub fn check(&self, handoff: &Handoff) -> Result<(), HandoffRefused> {
        let spec = self
            .0
            .iter()
            .find(|spec| spec.name.as_str() == handoff.agent)
            .ok_or_else(|| HandoffRefused::UnknownAgent(handoff.agent.clone()))?;
        if !spec.capabilities.read && !handoff.inputs.is_empty() {
            return Err(HandoffRefused::ReadsNoFiles(handoff.agent.clone()));
        }
        Ok(())
    }

    /// Each definition as a client is told of it.
    pub fn listed(&self) -> Vec<OfferedAgent> {
        self.0
            .iter()
            .map(|spec| OfferedAgent {
                name: spec.name.as_str().to_owned(),
                description: spec.description.clone(),
                reads_files: spec.capabilities.read,
            })
            .collect()
    }
}
