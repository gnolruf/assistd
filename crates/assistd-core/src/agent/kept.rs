//! The sub-agents the relays of one agent's run keep, each with its history and its
//! quarantine, so a later relay of that run can continue one; all go when the run ends.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;

use parking_lot::Mutex;

use assistd_config::AgentSpec;
use assistd_llm::SubAgentHolder;
use assistd_tools::{HostReads, Quarantine};

use super::Agent;

tokio::task_local! {
    /// What the agent's run this task is in has kept.
    static KEPT: Mutex<KeptSubAgents>;
}

/// A sub-agent and what it works in: dropping it removes its quarantine and its saved
/// slot state.
#[derive(Debug)]
pub(crate) struct SubAgent {
    pub(crate) agent: Agent,
    /// What the main lane's slot is kept under for it while another agent uses the slot.
    pub(crate) slot: SubAgentHolder,
    /// The definition it was started from.
    pub(crate) spec: Arc<AgentSpec>,
    pub(crate) quarantine: Arc<Quarantine>,
    /// Where its reads of this machine are recorded; `None` when it can make none.
    pub(crate) host_reads: Option<HostReads>,
}

impl SubAgent {
    /// Whether what it reports can carry this machine's data.
    fn brings_host_data(&self) -> bool {
        self.host_reads.is_some()
    }
}

#[derive(Debug, Default)]
struct KeptSubAgents {
    by_name: HashMap<String, SubAgent>,
    /// How many names the run has given out.
    named: u32,
}

/// Run `run`, an agent's turn, keeping the sub-agents its relays report from until it ends.
pub(super) async fn keeping_sub_agents<F: Future>(run: F) -> F::Output {
    KEPT.scope(Mutex::default(), run).await
}

/// Keep `sub_agent` for the rest of the run under `name`, or under a new name when it
/// has none yet, and return the name; `None` outside an agent's run, where it is dropped.
pub(crate) fn keep(name: Option<String>, sub_agent: SubAgent) -> Option<String> {
    KEPT.try_with(|kept| {
        let mut kept = kept.lock();
        let name = name.unwrap_or_else(|| {
            kept.named += 1;
            format!("sub-{}", kept.named)
        });
        kept.by_name.insert(name.clone(), sub_agent);
        name
    })
    .ok()
}

/// Take the sub-agent the run keeps as `name`, which no other call can continue meanwhile.
pub(crate) fn take(name: &str) -> Option<SubAgent> {
    KEPT.try_with(|kept| kept.lock().by_name.remove(name))
        .ok()
        .flatten()
}

/// Whether the run keeps a sub-agent as `name` whose report can carry this machine's data.
pub(crate) fn brings_host_data(name: &str) -> bool {
    KEPT.try_with(|kept| {
        kept.lock()
            .by_name
            .get(name)
            .is_some_and(SubAgent::brings_host_data)
    })
    .unwrap_or(false)
}
