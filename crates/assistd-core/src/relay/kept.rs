//! The sub-agents the relays of one agent's run keep, each with its history and its
//! quarantine, so a later relay of that run can continue one; all go when the run ends.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;

use assistd_llm::SlotStash;
use assistd_tools::{HostReads, MountedInput, Quarantine, YieldableLane};

use super::role::Role;
use crate::agent::Agent;

tokio::task_local! {
    /// What the agent's run this task is in has kept.
    static KEPT: Mutex<KeptSubAgents>;
}

/// A sub-agent and what it works in: dropping it removes its quarantine.
#[derive(Debug)]
pub(super) struct SubAgent {
    pub(super) agent: Agent,
    pub(super) role: Arc<Role>,
    pub(super) quarantine: Quarantine,
    /// The inputs shown in the quarantine.
    pub(super) inputs: Vec<MountedInput>,
    /// Where its reads of this machine are recorded; `None` when it can make none.
    pub(super) host_reads: Option<HostReads>,
}

impl SubAgent {
    /// Whether what it reports can carry this machine's data.
    fn brings_host_data(&self) -> bool {
        self.role.permissions.reaches_host_data() || self.host_reads.is_some()
    }
}

#[derive(Debug, Default)]
struct KeptSubAgents {
    by_name: HashMap<String, SubAgent>,
    /// How many names the run has given out.
    named: u32,
}

/// The lane of a calling turn as a sub-agent's unkeyed requests hold it: each time the
/// lane is held again, the shared slot is set aside for whoever used it meanwhile.
#[derive(Debug)]
pub(super) struct SubAgentLane {
    pub(super) lane: Arc<dyn YieldableLane>,
    pub(super) slot_stash: Arc<SlotStash>,
}

#[async_trait]
impl YieldableLane for SubAgentLane {
    async fn yield_requested(&self) {
        self.lane.yield_requested().await;
    }

    async fn give_way(&self) -> bool {
        if !self.lane.give_way().await {
            return false;
        }
        self.slot_stash.set_aside().await;
        true
    }
}

/// Run `run`, an agent's turn, keeping the sub-agents its relays report from until it ends.
pub(crate) async fn keeping_sub_agents<F: Future>(run: F) -> F::Output {
    KEPT.scope(Mutex::default(), run).await
}

/// Keep `sub_agent` for the rest of the run under `name`, or under a new name when it
/// has none yet, and return the name; `None` outside an agent's run, where it is dropped.
pub(super) fn keep(name: Option<String>, sub_agent: SubAgent) -> Option<String> {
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
pub(super) fn take(name: &str) -> Option<SubAgent> {
    KEPT.try_with(|kept| kept.lock().by_name.remove(name))
        .ok()
        .flatten()
}

/// Whether the run keeps a sub-agent as `name` whose report can carry this machine's data.
pub(super) fn brings_host_data(name: &str) -> bool {
    KEPT.try_with(|kept| {
        kept.lock()
            .by_name
            .get(name)
            .is_some_and(SubAgent::brings_host_data)
    })
    .unwrap_or(false)
}
