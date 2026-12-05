//! Where the sub-agents of one call decode: each on a lane of its own beside the calling
//! turn's while one is granted, else on the calling turn's lane, one at a time.

use std::future::pending;
use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::{Mutex, MutexGuard};

use assistd_llm::{LlmBackend, SlotAssignment, SlotStash};
use assistd_tools::{HeldLane, TurnContext, YieldableLane};

use super::Orchestrator;
use crate::admission::lanes::MAIN_LANE;
use crate::agent::Agent;

/// What the sub-agents of one call share: the calling turn's lane, which they decode on
/// one at a time, and the user, whom they ask one prompt at a time.
#[derive(Debug, Default)]
pub(super) struct Seats {
    callers_lane: Mutex<()>,
    asking: Arc<Mutex<()>>,
}

/// One sub-agent's place among those of its call, kept until this is dropped.
#[derive(Debug)]
pub(super) struct Seat<'seats> {
    lane: SeatLane<'seats>,
    /// Held across each prompt a sub-agent of the call raises.
    pub(super) asking: Arc<Mutex<()>>,
}

/// The lane a seated sub-agent decodes on.
#[derive(Debug)]
enum SeatLane<'seats> {
    /// A lane of its own.
    Spare(Box<dyn HeldLane>),
    /// The calling turn's, which no other sub-agent of the call uses meanwhile.
    Callers { _held: MutexGuard<'seats, ()> },
}

/// The lane of a calling task run as its sub-agent decodes on it: each time a lane is
/// held again, the sub-agent's requests move to that lane's slot, and the main lane's
/// slot is set aside for them.
#[derive(Debug)]
struct SubAgentLane {
    lane: Arc<dyn YieldableLane>,
    slot_stash: Arc<SlotStash>,
    /// The sub-agent's history.
    history: Arc<dyn LlmBackend>,
}

#[async_trait]
impl YieldableLane for SubAgentLane {
    async fn yield_requested(&self) {
        self.lane.yield_requested().await;
    }

    async fn give_way(&self) -> Option<u32> {
        let lane = self.lane.give_way().await?;
        self.history.move_to_slot(SlotAssignment::Pinned(lane));
        if lane == MAIN_LANE {
            self.slot_stash.set_aside().await;
        }
        Some(lane)
    }
}

impl Orchestrator {
    /// Wait for a seat for one sub-agent of `turn`: a lane beside the turn's own as soon
    /// as one is granted, else the turn's own once no other sub-agent of the call is on
    /// it, with the main lane's slot set aside for a turn that holds it throughout.
    pub(super) async fn seat<'seats>(
        &self,
        turn: &TurnContext,
        seats: &'seats Seats,
    ) -> Seat<'seats> {
        let spare = async {
            match turn.spare_lanes() {
                Some(lanes) => lanes.spare().await,
                None => pending().await,
            }
        };
        let lane = tokio::select! {
            biased;
            lane = spare => SeatLane::Spare(lane),
            held = seats.callers_lane.lock() => SeatLane::Callers { _held: held },
        };
        if matches!(lane, SeatLane::Callers { .. }) && turn.lane().is_none() {
            self.deps.slot_stash.set_aside().await;
        }
        Seat {
            lane,
            asking: Arc::clone(&seats.asking),
        }
    }

    /// `agent` decoding in `seat`: on its lane's slot, or, on the lane `turn` may have to
    /// give up, with its model steps giving way as the turn's do. A step in flight is
    /// then redone once a lane is held again, and its finished steps stand.
    pub(super) fn seated(&self, agent: &Agent, seat: &Seat<'_>, turn: &TurnContext) -> Agent {
        let history = Arc::clone(agent.history());
        let lane = match (&seat.lane, turn.lane()) {
            (SeatLane::Callers { .. }, Some(lane)) => {
                return agent.clone().yielding_on(Arc::new(SubAgentLane {
                    lane: Arc::clone(lane),
                    slot_stash: Arc::clone(&self.deps.slot_stash),
                    history,
                }));
            }
            (SeatLane::Spare(lane), _) => lane.number(),
            (SeatLane::Callers { .. }, None) => MAIN_LANE,
        };
        history.move_to_slot(SlotAssignment::Pinned(lane));
        agent.clone()
    }
}
