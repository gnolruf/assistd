//! `RunLane`: the model lane a task run holds while its turn may decode, given up
//! while it waits on the user or yields to the user's interaction, and the lanes its
//! sub-agents hold beside it.

use std::future::pending;
use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::{Mutex, watch};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use assistd_ipc::{TaskId, TaskRunId};
use assistd_llm::{LlmBackend, SlotHolder};
use assistd_tools::{HeldLane, SpareLanes, YieldableLane};

use super::TaskService;
use crate::admission::activity::{Activity, RunDeference};
use crate::admission::lanes::{LaneLease, MAIN_LANE};
use crate::admission::queue::SubAgentOrder;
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

impl RunLane {
    /// Whether the run holds the main lane now.
    pub(super) fn on_main_lane(&self) -> bool {
        self.held.lane() == Some(MAIN_LANE)
    }

    pub(super) fn release(&self) {
        self.held.give_up();
    }

    /// Wait first in the queue for a lane, move the backend to its slot, and wake the
    /// model; `false` when the run was cancelled first, which loses the lane.
    pub(super) async fn regain(&self) -> bool {
        match self.lane_and_wake().await {
            Some((lease, awake)) => {
                self.held.take(lease, awake);
                true
            }
            None => {
                self.held.lose();
                false
            }
        }
    }

    async fn lane_and_wake(&self) -> Option<(LaneLease, Wake)> {
        let granted = self
            .tasks
            .deps
            .admission
            .task_queue
            .resume_first(self.run)?;
        let lease = tokio::select! {
            biased;
            () = self.cancel.cancelled() => None,
            lease = granted => lease.ok(),
        }?;
        self.backend
            .move_to_slot(lease.slot(SlotHolder::TaskRun(self.run)));
        let awake = Wake::of(&self.tasks, &self.cancel).await?;
        Some((lease, awake))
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
        let wanted_by_user = async {
            while !self.must_yield(&activity.current()) {
                activity.changed().await;
            }
        };
        tokio::select! {
            () = wanted_by_user => {}
            () = self.held.not_held() => {}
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
        tokio::select! {
            biased;
            () = self.cancel.cancelled() => None,
            lane = self.held.held_again() => lane,
        }
    }
}

/// A hold on a lane and on the daemon staying awake that is given up and taken again.
#[derive(Debug)]
pub(super) struct LaneHold(watch::Sender<Hold>);

impl LaneHold {
    /// Holding `lease`'s lane with the daemon kept awake by `awake`.
    pub(super) fn new(lease: LaneLease, awake: RequestGuard) -> Self {
        Self(watch::Sender::new(Hold::Held {
            lease,
            _awake: Wake {
                _guard: Some(awake),
            },
        }))
    }

    /// The number of the lane held now.
    fn lane(&self) -> Option<u32> {
        self.0.borrow().lane()
    }

    fn is_given_up(&self) -> bool {
        matches!(&*self.0.borrow(), Hold::GivenUp)
    }

    /// Give the lane and the wake up, to be taken again.
    fn give_up(&self) {
        self.0.send_if_modified(|hold| {
            let held = matches!(hold, Hold::Held { .. });
            if held {
                *hold = Hold::GivenUp;
            }
            held
        });
    }

    fn take(&self, lease: LaneLease, awake: Wake) {
        self.0.send_replace(Hold::Held {
            lease,
            _awake: awake,
        });
    }

    fn lose(&self) {
        self.0.send_replace(Hold::Lost);
    }

    /// Wait until the lane is not held. Cancel-safe.
    async fn not_held(&self) {
        let mut hold = self.0.subscribe();
        let _ = hold
            .wait_for(|hold| !matches!(hold, Hold::Held { .. }))
            .await;
    }

    /// Wait while the lane is given up to be taken again: the number of the lane then
    /// held, or `None` when it is lost. Cancel-safe.
    async fn held_again(&self) -> Option<u32> {
        let mut hold = self.0.subscribe();
        let settled = hold.wait_for(|hold| !matches!(hold, Hold::GivenUp)).await;
        settled.ok()?.lane()
    }
}

#[derive(Debug)]
enum Hold {
    Held {
        lease: LaneLease,
        _awake: Wake,
    },
    /// Given up, to be taken again.
    GivenUp,
    /// Given up for good: whoever held it was cancelled or has ended.
    Lost,
}

impl Hold {
    fn lane(&self) -> Option<u32> {
        match self {
            Hold::Held { lease, .. } => Some(lease.lane()),
            Hold::GivenUp | Hold::Lost => None,
        }
    }
}

/// A hold on the daemon staying awake; empty when waking the model failed, which the
/// holder's next request reports.
#[derive(Debug)]
struct Wake {
    _guard: Option<RequestGuard>,
}

impl Wake {
    /// Wake the model for a lane taken in a run of `tasks`; `None` when `cancel` fired
    /// first.
    async fn of(tasks: &TaskService, cancel: &CancellationToken) -> Option<Self> {
        match tasks.wake_for_task_run(None, cancel).await {
            Ok(awake) => awake.map(|awake| Self {
                _guard: Some(awake),
            }),
            Err(e) => {
                warn!(target: "assistd::tasks", error = %e, "waking the model for a task run's lane failed");
                Some(Self { _guard: None })
            }
        }
    }
}

/// Where a task run's sub-agents get lanes beside the run's own: behind the waiting runs,
/// each with a hold of its own on the daemon staying awake, so a sub-agent on one goes on
/// while a prompt parks its run.
#[derive(Debug)]
pub(super) struct RunSpareLanes {
    pub(super) tasks: Arc<TaskService>,
    pub(super) cancel: CancellationToken,
}

#[async_trait]
impl SpareLanes for RunSpareLanes {
    async fn spare(&self) -> Box<dyn HeldLane> {
        let lane = Arc::new(SpareLane {
            tasks: Arc::clone(&self.tasks),
            cancel: self.cancel.clone(),
            held: LaneHold(watch::Sender::new(Hold::GivenUp)),
            retaking: Mutex::default(),
        });
        match lane.take(SubAgentOrder::BehindRuns).await {
            Some(_) => Box::new(HeldSpareLane(lane)),
            None => pending().await,
        }
    }
}

/// A lane beside a task run's own that one of its sub-agents decodes on, set aside while
/// that sub-agent waits on a parked prompt and taken again before its next model step.
#[derive(Debug)]
struct SpareLane {
    tasks: Arc<TaskService>,
    cancel: CancellationToken,
    held: LaneHold,
    /// Held while the lane is taken again, so two requests for it take one lane.
    retaking: Mutex<()>,
}

impl SpareLane {
    /// Wait in the queue for a lane as `order` says and wake the model: the lane's
    /// number, or `None` when the run was cancelled first, which loses the lane.
    async fn take(&self, order: SubAgentOrder) -> Option<u32> {
        let waiter = self.tasks.deps.admission.task_queue.queue_sub_agent(order);
        let taken = async {
            let lease = waiter.granted().await?;
            let awake = Wake::of(&self.tasks, &self.cancel).await?;
            Some((lease, awake))
        };
        let taken = tokio::select! {
            biased;
            () = self.cancel.cancelled() => None,
            taken = taken => taken,
        };
        match taken {
            Some((lease, awake)) => {
                let lane = lease.lane();
                self.held.take(lease, awake);
                Some(lane)
            }
            None => {
                self.held.lose();
                None
            }
        }
    }
}

#[async_trait]
impl YieldableLane for SpareLane {
    async fn yield_requested(&self) {
        self.held.not_held().await;
    }

    async fn give_way(&self) -> Option<u32> {
        let _retaking = self.retaking.lock().await;
        match self.held.lane() {
            Some(lane) => Some(lane),
            None if self.held.is_given_up() => self.take(SubAgentOrder::AheadOfRuns).await,
            None => None,
        }
    }

    fn set_aside(&self) {
        self.held.give_up();
    }
}

/// A sub-agent's hold on a [`SpareLane`], which ends when this is dropped.
#[derive(Debug)]
struct HeldSpareLane(Arc<SpareLane>);

impl HeldLane for HeldSpareLane {
    fn decoded_on(&self) -> Arc<dyn YieldableLane> {
        Arc::clone(&self.0) as Arc<dyn YieldableLane>
    }
}

impl Drop for HeldSpareLane {
    fn drop(&mut self) {
        self.0.held.lose();
    }
}
