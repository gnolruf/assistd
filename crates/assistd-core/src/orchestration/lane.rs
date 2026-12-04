//! The calling turn's lane as a sub-agent holds it.

use std::sync::Arc;

use async_trait::async_trait;

use assistd_llm::SlotStash;
use assistd_tools::YieldableLane;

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
