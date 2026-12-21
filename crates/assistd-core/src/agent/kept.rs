//! The sub-agents the relays of one agent's run keep, each with its history and its
//! quarantine, so a later relay of that run can continue one. All go when the run ends,
//! unless it stopped at questions for its caller: then they are held over to its next run.

use std::collections::HashMap;
use std::future::Future;
use std::mem;
use std::sync::Arc;

use parking_lot::Mutex;

use assistd_config::AgentSpec;
use assistd_ipc::RelayCallId;
use assistd_llm::{LlmError, SubAgentHolder};
use assistd_tools::{HostReads, Quarantine};

use super::{Agent, AgentEnd};

tokio::task_local! {
    /// What the agent's run this task is in has kept.
    static KEPT: Arc<Mutex<KeptSubAgents>>;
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
    /// The stored step its questions hold the rest of a plan at; `None` unless its last
    /// run stopped at questions as a step of a plan stored while it ran.
    pub(crate) holds: Option<HeldStep>,
}

/// A step of a stored `relay` call whose sub-agent stopped at questions for its caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HeldStep {
    pub(crate) call: RelayCallId,
    /// The step's number in its plan, counted from 1.
    pub(crate) step: u32,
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

/// The sub-agents an agent's run kept when it stopped at questions for its caller, until
/// the run that goes on from the answers takes them. Clones share them.
#[derive(Debug, Clone, Default)]
pub(super) struct HeldOver(Arc<Mutex<KeptSubAgents>>);

/// Run `run`, an agent's turn, keeping the sub-agents its relays report from until it
/// ends, beside those `held_over` holds. A run that stops at questions holds them over.
pub(super) async fn keeping_sub_agents(
    held_over: &HeldOver,
    run: impl Future<Output = Result<AgentEnd, LlmError>>,
) -> Result<AgentEnd, LlmError> {
    let kept = Arc::new(Mutex::new(mem::take(&mut *held_over.0.lock())));
    let end = KEPT.scope(Arc::clone(&kept), run).await;
    if matches!(end, Ok(AgentEnd::Asked(_))) {
        *held_over.0.lock() = mem::take(&mut *kept.lock());
    }
    end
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
