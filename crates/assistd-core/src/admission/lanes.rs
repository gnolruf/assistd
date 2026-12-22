//! Model lanes: the turns the model decodes at once, one per server slot, of which
//! the first is always the main backend's, and the `LaneLease` that holds one.

use std::future::pending;
use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::watch;

use assistd_ipc::TaskRunId;
use assistd_llm::{SlotAssignment, SlotHolder};
use assistd_tools::{HeldLane, YieldableLane};

use super::queue::TaskQueue;

/// The main backend's lane, and the slot its requests are pinned to.
pub(crate) const MAIN_LANE: u32 = 0;

/// What holds a lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LaneUse {
    UserTurn,
    /// A task prompt being refined.
    Refine,
    /// A session title being generated.
    Title,
    Run(TaskRunId),
    /// A sub-agent of a turn that holds another lane.
    SubAgent,
}

/// A hold on one lane, which nothing holds any other way; dropping it frees the lane.
#[derive(Debug)]
pub(crate) struct LaneLease {
    lane: u32,
    queue: Arc<TaskQueue>,
}

impl LaneLease {
    pub(super) fn new(lane: u32, queue: Arc<TaskQueue>) -> Self {
        Self { lane, queue }
    }

    /// The lane's number, which is also its server slot's.
    pub(crate) fn lane(&self) -> u32 {
        self.lane
    }

    /// The slot assignment for `holder` on this lane.
    pub(crate) fn slot(&self, holder: SlotHolder) -> SlotAssignment {
        slot_on(self.lane, holder)
    }
}

impl HeldLane for LaneLease {
    fn decoded_on(&self) -> Arc<dyn YieldableLane> {
        Arc::new(KeptLane(self.lane))
    }
}

impl Drop for LaneLease {
    fn drop(&mut self) {
        self.queue.release(self.lane);
    }
}

/// The lane with this number as whoever decodes on it asks for it, for a lane its holder
/// keeps until it drops the lease.
#[derive(Debug)]
pub(crate) struct KeptLane(pub(crate) u32);

#[async_trait]
impl YieldableLane for KeptLane {
    async fn yield_requested(&self) {
        pending::<()>().await;
    }

    async fn give_way(&self) -> Option<u32> {
        Some(self.0)
    }
}

/// The slot assignment for `holder` on `lane`: the lane's slot, its state kept for
/// `holder` while another holder uses it.
pub(crate) fn slot_on(lane: u32, holder: SlotHolder) -> SlotAssignment {
    SlotAssignment::Shared { slot: lane, holder }
}

/// Wait for `rx` to change; never returns once its sender is gone.
pub(crate) async fn changed_or_pending<T>(rx: &mut watch::Receiver<T>) {
    if rx.changed().await.is_err() {
        pending::<()>().await;
    }
}
