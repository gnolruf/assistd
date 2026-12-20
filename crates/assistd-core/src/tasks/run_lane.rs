//! `RunLane`: the model lane a task run holds while its turn may decode, given up
//! while it waits on the user or yields to the user's interaction.

use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use assistd_ipc::{TaskId, TaskRunId};
use assistd_llm::{LlmBackend, SlotHolder};
use assistd_tools::YieldableLane;

use super::TaskService;
use crate::admission::activity::{Activity, RunDeference};
use crate::admission::lanes::LaneLease;
use crate::presence::RequestGuard;

/// A task run's hold on a model lane and on the daemon staying awake.
#[derive(Debug)]
pub(super) struct RunLane {
    pub(super) tasks: Arc<TaskService>,
    pub(super) task: TaskId,
    pub(super) run: TaskRunId,
    pub(super) deference: RunDeference,
    pub(super) held: LaneHold,
    /// The run's backend, moved to the slot of each lane it regains.
    pub(super) backend: Arc<dyn LlmBackend>,
    pub(super) cancel: CancellationToken,
}

/// The lane and wake a [`RunLane`] holds now, if any.
#[derive(Debug)]
pub(super) struct LaneHold(watch::Sender<Option<Held>>);

#[derive(Debug)]
struct Held {
    lease: LaneLease,
    /// `None` when waking the model failed, which the run's next request reports.
    _awake: Option<RequestGuard>,
}

impl LaneHold {
    /// Holding `lease`'s lane with the daemon kept awake by `awake`.
    pub(super) fn new(lease: LaneLease, awake: RequestGuard) -> Self {
        Self(watch::Sender::new(Some(Held {
            lease,
            _awake: Some(awake),
        })))
    }
}

impl RunLane {
    /// Whether the run holds the main lane now.
    pub(super) fn on_main_lane(&self) -> bool {
        self.held
            .0
            .borrow()
            .as_ref()
            .is_some_and(|held| held.lease.on_main_lane())
    }

    /// The number of the lane the run holds now.
    fn held_lane(&self) -> Option<u32> {
        self.held.0.borrow().as_ref().map(|held| held.lease.lane())
    }

    pub(super) fn release(&self) {
        self.held.0.send_replace(None);
    }

    /// Wait first in the queue for a lane, move the backend to its slot, and wake the
    /// model; `false` when the run was cancelled first.
    pub(super) async fn regain(&self) -> bool {
        let Some(lane) = self.tasks.deps.admission.task_queue.resume_first(self.run) else {
            return false;
        };
        let lease = tokio::select! {
            biased;
            () = self.cancel.cancelled() => return false,
            lease = lane => match lease {
                Ok(lease) => lease,
                Err(_) => return false,
            },
        };
        self.backend
            .move_to_slot(lease.slot(SlotHolder::TaskRun(self.run)));
        let awake = match self.tasks.wake_for_task_run(None, &self.cancel).await {
            Ok(Some(awake)) => Some(awake),
            Ok(None) => return false,
            Err(e) => {
                warn!(target: "assistd::tasks", error = %e, "waking the model to resume the run failed");
                None
            }
        };
        self.held.0.send_replace(Some(Held {
            lease,
            _awake: awake,
        }));
        true
    }

    fn must_yield(&self, activity: &Activity) -> bool {
        let interruption = self.tasks.deps.config.tasks.interruption;
        activity.run_must_yield(self.run, self.deference, interruption)
    }
}

#[async_trait]
impl YieldableLane for RunLane {
    async fn yield_requested(&self) {
        let mut activity = self.tasks.deps.admission.watch_activity();
        while !self.must_yield(&activity.current()) {
            activity.changed().await;
        }
    }

    async fn give_way(&self) -> Option<u32> {
        if self.must_yield(&self.tasks.deps.admission.activity()) {
            info!(target: "assistd::tasks", run = %self.run, "task run yields to the user's conversation");
            self.release();
            if !self.regain().await {
                return None;
            }
            info!(target: "assistd::tasks", run = %self.run, "task run resumed after the conversation");
        }
        self.held_lane()
    }
}
