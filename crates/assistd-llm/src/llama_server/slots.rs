//! The private directory llama-server saves and restores slot state in, and
//! the stash that keeps each holder's slot state while others use its slot.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, DirBuilder};
use std::future::Future;
use std::io::{self, ErrorKind};
use std::net::SocketAddr;
use std::num::NonZeroU32;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_util::task::AbortOnDropHandle;
use tracing::{debug, warn};

use assistd_ipc::TaskRunId;
use assistd_utils::child_server::ApiKey;
use assistd_utils::http::{local_client_builder, read_capped};
use assistd_utils::text::human_size;

use super::error::LlamaServerError;
use crate::LlmHealthProbe;

const OWNER_ONLY: u32 = 0o700;
/// The main holder's slot, the only one with `-np 1`.
const MAIN_SLOT: u32 = 0;
const SLOTS_PATH: &str = "/slots";
/// Task runs whose slot files are kept beside the main holder's, with one more for each
/// slot beside the main one.
const MAX_SUSPENDED_RUNS: usize = 2;
/// Sub-agents at rest whose slot files are kept, each of up to a few gigabytes.
const MAX_RESTING_SUB_AGENTS: usize = 4;
const SLOT_ACTION_TIMEOUT: Duration = Duration::from_secs(60);
const SLOT_RESPONSE_MAX: usize = 64 * 1024;

/// A mode-0700 directory passed as `--slot-save-path`, emptied before every
/// server spawn since a slot file is only valid for the model and settings
/// that wrote it.
#[derive(Debug, Clone)]
pub struct SlotDir {
    path: Arc<Path>,
}

impl SlotDir {
    /// Use `path` as the slot directory; nothing is touched until [`Self::reset`].
    pub fn new(path: PathBuf) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Replace whatever is at the path with an empty owner-only directory.
    pub fn reset(&self) -> io::Result<()> {
        if let Err(e) = fs::remove_dir_all(&self.path)
            && e.kind() != ErrorKind::NotFound
        {
            return Err(e);
        }
        DirBuilder::new()
            .recursive(true)
            .mode(OWNER_ONLY)
            .create(&self.path)
    }
}

/// A backend whose slot state the [`SlotStash`] keeps while another uses its slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotHolder {
    Main,
    TaskRun(TaskRunId),
    /// The planning turn refining a task prompt.
    TaskRefine,
    /// A sub-agent, by the number of its [`SubAgentHolder`].
    SubAgent(u64),
}

impl SlotHolder {
    fn file_name(self) -> String {
        match self {
            Self::Main => "main.bin".to_string(),
            Self::TaskRun(run) => format!("task-run-{run}.bin"),
            Self::TaskRefine => "task-refine.bin".to_string(),
            Self::SubAgent(number) => format!("sub-agent-{number}.bin"),
        }
    }

    fn is_task_work(self) -> bool {
        matches!(self, Self::TaskRun(_) | Self::TaskRefine)
    }
}

/// A sub-agent as a holder in a [`SlotStash`]. State saved for it in the middle of a run
/// is always kept, and after [`Self::rest`] only within a bound. Dropping this ends the
/// holder, which deletes its saved state.
#[derive(Debug)]
pub struct SubAgentHolder {
    holder: SlotHolder,
    transitions: mpsc::UnboundedSender<QueuedTransition>,
}

impl SubAgentHolder {
    pub fn holder(&self) -> SlotHolder {
        self.holder
    }

    /// Count the sub-agent, whose run has reported, as at rest until its next request:
    /// of those at rest, only the saved states of the few set aside last are kept.
    pub fn rest(&self) {
        drop(queue(&self.transitions, Transition::Rest(self.holder)));
    }
}

impl Drop for SubAgentHolder {
    fn drop(&mut self) {
        drop(queue(&self.transitions, Transition::End(self.holder)));
    }
}

/// Which of the model server's slots a backend's requests use.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum SlotAssignment {
    /// Whichever slot the server picks; nothing is kept for the backend.
    #[default]
    Unassigned,
    /// The slot with index `slot`, its state stashed for `holder` while another holder
    /// uses it.
    Shared { slot: u32, holder: SlotHolder },
}

impl SlotAssignment {
    /// The main holder on its slot.
    pub const MAIN: Self = Self::Shared {
        slot: MAIN_SLOT,
        holder: SlotHolder::Main,
    };
}

/// Keeps each holder's slot state in a file of its own while another holder uses the
/// slot it was on, so its next request on any slot skips re-processing its context.
/// Every failure is logged and costs only that.
#[derive(Debug)]
pub struct SlotStash {
    /// The server's slot count.
    slots: watch::Receiver<NonZeroU32>,
    transitions: mpsc::UnboundedSender<QueuedTransition>,
    sub_agents_numbered: AtomicU64,
    _worker: AbortOnDropHandle<()>,
}

impl SlotStash {
    /// A stash for `model`'s slots on the router at `addr`, as many as `slots` reports,
    /// whose files land in `slot_dir`. With `health`, a restore is skipped once the
    /// serving child has changed since the save. Call inside a Tokio runtime.
    pub fn new(
        addr: SocketAddr,
        api_key: Option<&ApiKey>,
        model: String,
        slot_dir: SlotDir,
        health: Option<Arc<dyn LlmHealthProbe>>,
        slots: watch::Receiver<NonZeroU32>,
    ) -> Result<Self, LlamaServerError> {
        let client = local_client_builder()
            .default_headers(api_key.map_or_default(ApiKey::authorization_headers))
            .timeout(SLOT_ACTION_TIMEOUT)
            .build()?;
        let worker = SlotWorker {
            client,
            slots_url: format!("http://{addr}{SLOTS_PATH}"),
            model,
            slot_dir,
            health,
            slots: slots.clone(),
            state: StashState::default(),
        };
        let (transitions, queued) = mpsc::unbounded_channel();
        Ok(Self {
            slots,
            transitions,
            sub_agents_numbered: AtomicU64::new(0),
            _worker: AbortOnDropHandle::new(tokio::spawn(worker.run(queued))),
        })
    }

    /// A new sub-agent to hold a slot in its turn.
    pub fn sub_agent(&self) -> SubAgentHolder {
        let number = self.sub_agents_numbered.fetch_add(1, Ordering::Relaxed) + 1;
        SubAgentHolder {
            holder: SlotHolder::SubAgent(number),
            transitions: self.transitions.clone(),
        }
    }

    /// Hand slot `slot` to `holder`: save it for whoever holds it, then restore `holder`'s
    /// state, saved first from another slot it still holds. Call before every request
    /// `holder` makes. A switch that has begun finishes even if this future is dropped.
    pub async fn switch_to(&self, slot: u32, holder: SlotHolder) {
        self.apply(Transition::SwitchTo { slot, holder }).await;
    }

    /// Whether the server has one slot, which a request naming no slot then uses.
    pub fn is_only_slot(&self) -> bool {
        self.slots.borrow().get() == 1
    }

    /// Run `group` of requests made on the main slot for no holder, between a save for
    /// whoever holds it and a restore of that holder. If this future is dropped, that
    /// holder's next [`Self::switch_to`] restores it. Hold the agent turn lock across the
    /// call so no other holder lands in between.
    pub async fn preserve_across<F: Future>(&self, group: F) -> F::Output {
        let owner = self.apply(Transition::SetAside).await;
        let output = group.await;
        if let Some(owner) = owner {
            self.switch_to(MAIN_SLOT, owner).await;
        }
        output
    }

    /// Forget `holder`, whose work has ended, deleting its saved state
    /// once every transition begun earlier has finished.
    pub async fn end(&self, holder: SlotHolder) {
        self.apply(Transition::End(holder)).await;
    }

    /// Queue `transition` behind those already begun and wait for it, returning
    /// whoever held the main slot before it.
    async fn apply(&self, transition: Transition) -> Option<SlotHolder> {
        queue(&self.transitions, transition).await.ok().flatten()
    }
}

#[derive(Debug)]
enum Transition {
    SwitchTo {
        slot: u32,
        holder: SlotHolder,
    },
    /// Save the main slot for its occupant and leave it to requests made for no holder.
    SetAside,
    /// Count a sub-agent as at rest until its next switch.
    Rest(SlotHolder),
    End(SlotHolder),
}

#[derive(Debug)]
struct QueuedTransition {
    transition: Transition,
    /// Sent whoever held the main slot before the transition.
    done: oneshot::Sender<Option<SlotHolder>>,
}

/// Applies the stash's transitions one at a time on a task of its own, so each
/// runs to its end whether or not its caller still waits for it.
struct SlotWorker {
    client: reqwest::Client,
    slots_url: String,
    model: String,
    slot_dir: SlotDir,
    health: Option<Arc<dyn LlmHealthProbe>>,
    slots: watch::Receiver<NonZeroU32>,
    state: StashState,
}

impl SlotWorker {
    async fn run(mut self, mut queued: mpsc::UnboundedReceiver<QueuedTransition>) {
        while let Some(QueuedTransition { transition, done }) = queued.recv().await {
            let previous_occupant = self.state.occupants.get(&MAIN_SLOT).copied();
            match transition {
                Transition::SwitchTo { slot, holder } => self.switch_to(slot, holder).await,
                Transition::SetAside => self.set_aside(MAIN_SLOT).await,
                Transition::Rest(holder) => self.rest(holder).await,
                Transition::End(holder) => self.end(holder).await,
            }
            let _ = done.send(previous_occupant);
        }
    }

    /// `holder`'s saved state is taken first, so the save made for the occupant never
    /// evicts it.
    async fn switch_to(&mut self, slot: u32, holder: SlotHolder) {
        self.state.resting.remove(&holder);
        if self.state.occupants.get(&slot) == Some(&holder) {
            return;
        }
        if let Some(left) = self.state.slot_of(holder) {
            self.set_aside(left).await;
        }
        let saved = self.state.take_saved(holder);
        self.set_aside(slot).await;
        if let Some(saved) = saved {
            self.restore(slot, holder, saved).await;
        }
        self.state.occupants.insert(slot, holder);
        self.remove_file(holder).await;
    }

    async fn rest(&mut self, holder: SlotHolder) {
        self.state.resting.insert(holder);
        self.drop_evicted().await;
    }

    async fn end(&mut self, holder: SlotHolder) {
        self.state
            .occupants
            .retain(|_, occupant| *occupant != holder);
        self.state.take_saved(holder);
        self.state.resting.remove(&holder);
        self.remove_file(holder).await;
    }

    /// Save slot `slot` for its occupant, which holds it until the save returns.
    async fn set_aside(&mut self, slot: u32) {
        let Some(&owner) = self.state.occupants.get(&slot) else {
            return;
        };
        let saved = self.save(slot, owner).await;
        self.state.occupants.remove(&slot);
        self.state.saved.extend(saved.map(|saved| (owner, saved)));
        self.drop_evicted().await;
    }

    async fn drop_evicted(&mut self) {
        let slots_beside_main = self.slots.borrow().get() - 1;
        let kept_runs = MAX_SUSPENDED_RUNS
            .saturating_add(usize::try_from(slots_beside_main).unwrap_or(usize::MAX));
        if let Some(evicted) = self.state.evict_past_limit(kept_runs) {
            debug!(target: "assistd::slots", ?evicted, "dropped the oldest saved slot past its limit");
            self.remove_file(evicted).await;
        }
    }

    async fn save(&self, slot: u32, holder: SlotHolder) -> Option<SavedSlot> {
        let Ok(pid) = self.serving_pid().await else {
            warn!(target: "assistd::slots", ?holder, "llama-server is not serving; slot not saved");
            return None;
        };
        let started = Instant::now();
        match self.post_action(slot, "save", holder).await {
            Ok(response) => {
                debug!(
                    target: "assistd::slots",
                    slot,
                    ?holder,
                    tokens = response.n_saved.unwrap_or_default(),
                    size = %human_size(response.n_written.unwrap_or_default()),
                    elapsed = ?started.elapsed(),
                    "saved slot"
                );
                Some(SavedSlot { pid })
            }
            Err(e) => {
                warn!(target: "assistd::slots", ?holder, "saving the slot failed: {e}");
                None
            }
        }
    }

    async fn restore(&self, slot: u32, holder: SlotHolder, saved: SavedSlot) {
        if self.serving_pid().await.ok() != Some(saved.pid) {
            warn!(
                target: "assistd::slots",
                ?holder,
                "llama-server restarted since the slot was saved; restore skipped"
            );
            return;
        }
        let started = Instant::now();
        match self.post_action(slot, "restore", holder).await {
            Ok(response) => debug!(
                target: "assistd::slots",
                slot,
                ?holder,
                tokens = response.n_restored.unwrap_or_default(),
                size = %human_size(response.n_read.unwrap_or_default()),
                elapsed = ?started.elapsed(),
                "restored slot"
            ),
            Err(e) => warn!(target: "assistd::slots", ?holder, "restoring the slot failed: {e}"),
        }
    }

    async fn remove_file(&self, holder: SlotHolder) {
        let path = self.slot_dir.path().join(holder.file_name());
        if let Err(e) = tokio::fs::remove_file(&path).await
            && e.kind() != ErrorKind::NotFound
        {
            warn!(
                target: "assistd::slots",
                "removing the saved slot {} failed: {e}",
                path.display()
            );
        }
    }

    /// The serving child's pid, `None` without a probe; `Err` when the
    /// probed child is not serving.
    async fn serving_pid(&self) -> Result<Option<u32>, LlamaServerError> {
        let Some(probe) = &self.health else {
            return Ok(None);
        };
        match probe.snapshot().await {
            Some(snapshot) if snapshot.is_serving() => Ok(snapshot.pid),
            _ => Err(LlamaServerError::NotReady),
        }
    }

    async fn post_action(
        &self,
        slot: u32,
        action: &str,
        holder: SlotHolder,
    ) -> Result<SlotActionResponse, LlamaServerError> {
        let filename = holder.file_name();
        let body = SlotActionRequest {
            model: &self.model,
            filename: &filename,
        };
        let resp = self
            .client
            .post(format!("{}/{slot}", self.slots_url))
            .query(&[("action", action)])
            .json(&body)
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            return Err(LlamaServerError::ControlHttp {
                method: "POST",
                path: SLOTS_PATH,
                status: status.as_u16(),
            });
        }
        let body = read_capped(resp, SLOT_RESPONSE_MAX).await?;
        Ok(serde_json::from_slice(&body)?)
    }
}

/// Who holds each slot, none while requests made for no holder use it, and the saved state
/// of those set aside, oldest first; a holder has one slot or a saved state, never both.
#[derive(Debug, Default)]
struct StashState {
    occupants: BTreeMap<u32, SlotHolder>,
    saved: Vec<(SlotHolder, SavedSlot)>,
    /// The sub-agents whose run has reported and that have made no request since.
    resting: HashSet<SlotHolder>,
}

impl StashState {
    fn slot_of(&self, holder: SlotHolder) -> Option<u32> {
        self.occupants
            .iter()
            .find_map(|(slot, occupant)| (*occupant == holder).then_some(*slot))
    }

    fn take_saved(&mut self, holder: SlotHolder) -> Option<SavedSlot> {
        let index = self
            .saved
            .iter()
            .position(|(saved_holder, _)| *saved_holder == holder)?;
        Some(self.saved.remove(index).1)
    }

    /// Drop the saved state set aside longest ago of the task work past `kept_runs`,
    /// else of the sub-agents at rest past [`MAX_RESTING_SUB_AGENTS`]. The main holder's
    /// and a waiting sub-agent's always stay.
    fn evict_past_limit(&mut self, kept_runs: usize) -> Option<SlotHolder> {
        let evicted = self
            .oldest_past(kept_runs, SlotHolder::is_task_work)
            .or_else(|| {
                self.oldest_past(MAX_RESTING_SUB_AGENTS, |holder| {
                    self.resting.contains(&holder)
                })
            })?;
        Some(self.saved.remove(evicted).0)
    }

    fn oldest_past(&self, limit: usize, counted: impl Fn(SlotHolder) -> bool) -> Option<usize> {
        let mut saved_of_kind = self
            .saved
            .iter()
            .enumerate()
            .filter(|(_, (holder, _))| counted(*holder));
        let (oldest, _) = saved_of_kind.next()?;
        (saved_of_kind.count() >= limit).then_some(oldest)
    }
}

/// A slot saved while the child with `pid` was serving.
#[derive(Debug, Clone, Copy)]
struct SavedSlot {
    pid: Option<u32>,
}

/// The router picks the model child from `model`.
#[derive(Serialize)]
struct SlotActionRequest<'a> {
    model: &'a str,
    filename: &'a str,
}

#[derive(Deserialize)]
struct SlotActionResponse {
    #[serde(default)]
    n_saved: Option<u64>,
    #[serde(default)]
    n_written: Option<u64>,
    #[serde(default)]
    n_restored: Option<u64>,
    #[serde(default)]
    n_read: Option<u64>,
}

fn queue(
    transitions: &mpsc::UnboundedSender<QueuedTransition>,
    transition: Transition,
) -> oneshot::Receiver<Option<SlotHolder>> {
    let (done, applied) = oneshot::channel();
    let _ = transitions.send(QueuedTransition { transition, done });
    applied
}
