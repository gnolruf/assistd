//! Where the sub-agents of one call decode: each on a lane of its own beside the calling
//! turn's while one is granted, else on the calling agent's lane, one at a time, a lane's
//! slot kept for each in the stash while another agent uses it.

use std::future::{Future, pending};
use std::pin::pin;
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
    /// `turn` for the sub-agent seated here: one on a lane of its own lends that lane to
    /// the sub-agents it starts.
    pub(super) fn turn_of_seated(&self, turn: TurnContext) -> TurnContext {
        match &self.lane {
            SeatLane::Spare(lane) => turn.on_lane(lane.decoded_on()),
            SeatLane::Callers { .. } => turn,
        }
    }

    /// `sub_agent`'s agent decoding here: on the main lane's slot, or on the slot of the
    /// lane it asks for before each model step. When that lane is given up, a step in
    /// flight is redone once a lane is held again, and its finished steps stand.
    pub(super) fn seated(&self, sub_agent: &SubAgent, turn: &TurnContext) -> Agent {
        let agent = sub_agent.agent.clone();
        match self.decoding(sub_agent, turn) {
            Decoding::GivingWay(lane) => agent.yielding_on(lane),
            Decoding::OnMainLane => {
                let slot = slot_on(MAIN_LANE, sub_agent.slot.holder());
                agent.history().move_to_slot(slot);
                agent
            }
        }
    }

    /// What `request` gives, a model request `sub_agent` makes here outside its loop. On
    /// a lane that may be given up, it is made again when the lane was given up
    /// meanwhile. `None` when the calling run was cancelled while it waited.
    pub(super) async fn asked<Request: Future>(
        &self,
        sub_agent: &SubAgent,
        turn: &TurnContext,
        request: impl Fn() -> Request,
    ) -> Option<Request::Output> {
        match self.decoding(sub_agent, turn) {
            Decoding::OnMainLane => {
                let slot = slot_on(MAIN_LANE, sub_agent.slot.holder());
                sub_agent.agent.history().move_to_slot(slot);
                Some(request().await)
            }
            Decoding::GivingWay(lane) => loop {
                lane.give_way().await?;
                tokio::select! {
                    biased;
                    reply = request() => return Some(reply),
                    () = lane.yield_requested() => {}
                }
            },
        }
    }

    /// Where `sub_agent`'s requests go while it is seated here: to the seat's own lane,
    /// else to the lane `turn`'s agent decodes on.
    fn decoding(&self, sub_agent: &SubAgent, turn: &TurnContext) -> Decoding {
        let lane = match (&self.lane, turn.lane()) {
            (SeatLane::Spare(lane), _) => lane.decoded_on(),
            (SeatLane::Callers { .. }, Some(lane)) => Arc::clone(lane),
            (SeatLane::Callers { .. }, None) => return Decoding::OnMainLane,
        };
        Decoding::GivingWay(Arc::new(SubAgentLane {
            lane,
            holder: sub_agent.slot.holder(),
            history: Arc::clone(sub_agent.agent.history()),
        }))
    }
}

/// Where a seated sub-agent's requests go.
enum Decoding {
    /// To the main lane's slot, which the calling turn holds until it ends.
    OnMainLane,
    /// To the slot of whichever lane is held for it at each model step, after giving way
    /// on it.
    GivingWay(Arc<SubAgentLane>),
}

/// The lane a seated sub-agent decodes on.
#[derive(Debug)]
enum SeatLane<'seats> {
    /// A lane of its own.
    Spare(Box<dyn HeldLane>),
    /// The calling agent's, which no other sub-agent of the call uses meanwhile.
    Callers { _held: MutexGuard<'seats, ()> },
}

/// A lane as a sub-agent decodes on it: each time the lane is held again, the sub-agent's
/// requests move to its slot.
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

/// What `asked` gives, a prompt `turn`'s agent waits on, with the lane the agent decodes
/// on set aside once a prompt of the turn is parked.
pub(super) async fn aside_while_parked<Asked: Future>(
    turn: &TurnContext,
    asked: Asked,
) -> Asked::Output {
    let (Some(lane), Some(mut parked)) = (turn.lane(), turn.parked()) else {
        return asked.await;
    };
    let mut asked = pin!(asked);
    let parked = async { parked.wait_for(|parked| *parked).await.is_ok() };
    tokio::select! {
        biased;
        answer = &mut asked => return answer,
        true = parked => lane.set_aside(),
    }
    asked.await
}
