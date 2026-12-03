//! A lane a test asks for and hands back by hand.

use async_trait::async_trait;
use tokio::sync::watch;

use assistd_tools::YieldableLane;

/// A lane nobody wants until [`ScriptedLane::ask_for`], and that is held again only after
/// [`ScriptedLane::hand_back`].
#[derive(Debug, Default)]
pub(crate) struct ScriptedLane {
    wanted: watch::Sender<bool>,
    given_up: watch::Sender<bool>,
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

    async fn give_way(&self) -> bool {
        if !*self.wanted.borrow() {
            return true;
        }
        self.given_up.send_replace(true);
        let _ = self.wanted.subscribe().wait_for(|wanted| !*wanted).await;
        self.given_up.send_replace(false);
        true
    }
}
