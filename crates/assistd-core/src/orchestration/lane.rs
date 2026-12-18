//! Where the sub-agents of one call decode: each on a lane of its own beside the calling
//! turn's while one is granted, else on the calling agent's lane, one at a time, the main
//! lane's slot kept for each in the stash while another agent uses it.

use std::future::pending;
use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::{Mutex, MutexGuard};

use assistd_llm::{LlmBackend, SlotHolder};
use assistd_tools::{HeldLane, TurnContext, YieldableLane};

use crate::admission::lanes::{MAIN_LANE, slot_on};
use crate::agent::Agent;
use crate::agent::kept::SubAgent;

/// What the sub-agents of one call share: the calling agent's lane, which they decode on
/// one at a time while it waits for them, and the user, whom they ask one prompt at a time.
#[derive(Debug, Default)]
pub(super) struct Seats {
    callers_lane: Mutex<()>,
    asking: Arc<Mutex<()>>,
}

impl Seats {
    /// Wait for a seat for one sub-agent of `turn`'s agent: a lane beside the turn's own as
    /// soon as one is granted, else that agent's own once no other sub-agent of the call is
    /// on it.
    pub(super) async fn seat(&self, turn: &TurnContext) -> Seat<'_> {
        let spare = async {
            match turn.spare_lanes() {
                Some(lanes) => lanes.spare().await,
                None => pending().await,
            }
        };
        let lane = tokio::select! {
            biased;
            lane = spare => SeatLane::Spare(lane),
            held = self.callers_lane.lock() => SeatLane::Callers { _held: held },
        };
        Seat {
            lane,
            asking: Arc::clone(&self.asking),
        }
    }
}

/// One sub-agent's place among those of its call, kept until this is dropped.
#[derive(Debug)]
pub(super) struct Seat<'seats> {
    lane: SeatLane<'seats>,
    /// Held across each prompt a sub-agent of the call raises.
    pub(super) asking: Arc<Mutex<()>>,
}

impl Seat<'_> {
    /// `turn`, the calling agent's, as the sub-agent seated here runs in it: one on a lane
    /// of its own lends that lane to the sub-agents it starts.
    pub(super) fn turn_of_seated(&self, turn: &TurnContext) -> TurnContext {
        match &self.lane {
            SeatLane::Spare(lane) => turn.clone().seated_on(lane.number()),
            SeatLane::Callers { .. } => turn.clone(),
        }
    }

    /// `sub_agent`'s agent decoding here: on the seat's lane's slot, or, on the lane `turn`
    /// may have to give up, with its model steps giving way as the turn's do. A step in
    /// flight is then redone once a lane is held again, and its finished steps stand.
    pub(super) fn seated(&self, sub_agent: &SubAgent, turn: &TurnContext) -> Agent {
        let agent = sub_agent.agent.clone();
        let history = Arc::clone(agent.history());
        let holder = sub_agent.slot.holder();
        let lane = match (&self.lane, turn.lane()) {
            (SeatLane::Callers { .. }, Some(lane)) => {
                return agent.yielding_on(Arc::new(SubAgentLane {
                    lane: Arc::clone(lane),
                    holder,
                    history,
                }));
            }
            (SeatLane::Spare(lane), _) => lane.number(),
            (SeatLane::Callers { .. }, None) => turn.seated_lane().unwrap_or(MAIN_LANE),
        };
        history.move_to_slot(slot_on(lane, holder));
        agent
    }
}

/// The lane a seated sub-agent decodes on.
#[derive(Debug)]
enum SeatLane<'seats> {
    /// A lane of its own.
    Spare(Box<dyn HeldLane>),
    /// The calling agent's, which no other sub-agent of the call uses meanwhile.
    Callers { _held: MutexGuard<'seats, ()> },
}

/// The lane of a calling task run as its sub-agent decodes on it: each time a lane is
/// held again, the sub-agent's requests move to that lane's slot.
#[derive(Debug)]
struct SubAgentLane {
    lane: Arc<dyn YieldableLane>,
    /// The sub-agent in the slot stash.
    holder: SlotHolder,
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
        self.history.move_to_slot(slot_on(lane, self.holder));
        Some(lane)
    }
}
