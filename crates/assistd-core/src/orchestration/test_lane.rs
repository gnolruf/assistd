//! The lanes a test hands a relay: one it asks for and hands back by hand, and one
//! beside it for a sub-agent.

use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};

use assistd_tools::{HeldLane, SpareLanes, YieldableLane};

use crate::admission::lanes::KeptLane;

/// A lane nobody wants until [`ScriptedLane::ask_for`], and that is held again only after
/// [`ScriptedLane::hand_back`]. It is lane 0 until [`ScriptedLane::renumber`].
#[derive(Debug, Default)]
pub(crate) struct ScriptedLane {
    wanted: watch::Sender<bool>,
    given_up: watch::Sender<bool>,
    held: watch::Sender<u32>,
}

impl ScriptedLane {
    /// Want the lane, as the user's interaction does.
    pub(crate) fn ask_for(&self) {
        self.wanted.send_replace(true);
    }

    /// Wait until whoever held the lane has given it up and waits for it.
    pub(crate) async fn given_up(&self) {
        let _ = self
            .given_up
            .subscribe()
            .wait_for(|given_up| *given_up)
            .await;
    }

    /// Make the lane held from now on lane `number`, as a run granted another one holds.
    pub(crate) fn renumber(&self, number: u32) {
        self.held.send_replace(number);
    }

    /// Stop wanting the lane, which lets whoever waits for it hold it again.
    pub(crate) fn hand_back(&self) {
        self.wanted.send_replace(false);
    }
}

#[async_trait]
impl YieldableLane for ScriptedLane {
    async fn yield_requested(&self) {
        let _ = self.wanted.subscribe().wait_for(|wanted| *wanted).await;
    }

    async fn give_way(&self) -> Option<u32> {
        if *self.wanted.borrow() {
            self.given_up.send_replace(true);
            let _ = self.wanted.subscribe().wait_for(|wanted| !*wanted).await;
            self.given_up.send_replace(false);
        }
        Some(*self.held.borrow())
    }
}

/// One lane beside the calling turn's, lane 1, which one sub-agent holds at a time.
#[derive(Debug)]
pub(crate) struct OneSpareLane(Arc<Semaphore>);

impl Default for OneSpareLane {
    fn default() -> Self {
        Self(Arc::new(Semaphore::new(1)))
    }
}

#[async_trait]
impl SpareLanes for OneSpareLane {
    async fn spare(&self) -> Box<dyn HeldLane> {
        let permit = Arc::clone(&self.0).acquire_owned().await;
        Box::new(HeldSpareLane {
            _permit: permit.expect("the semaphore is never closed"),
        })
    }
}

#[derive(Debug)]
struct HeldSpareLane {
    _permit: OwnedSemaphorePermit,
}

impl HeldLane for HeldSpareLane {
    fn decoded_on(&self) -> Arc<dyn YieldableLane> {
        Arc::new(KeptLane(1))
    }
}
