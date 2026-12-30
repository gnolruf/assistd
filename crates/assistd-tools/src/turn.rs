//! `TurnContext`: what a tool call is told about the turn it runs in.

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::Value;
use tokio::sync::{mpsc, watch};
use tracing::{info, warn};

use assistd_config::McpServerName;
use assistd_ipc::{AgentId, Attachment, LlmEvent, PermissionMode, Question, RelayCallId, TaskId};
use assistd_memory::StoredRelayCall;

use crate::commands::ui::{
    GrantedApps, ListedElements, LookedWindows, OwnOutput, OwnSeatUse, SharedSeat,
};
use crate::policy::{Answer, Approval, ConfirmRouter, ConfirmationRequest, FileScope};
use crate::{Quarantine, ToolRegistry};

/// The model lane an agent decodes on, asked for before each of its model steps, which
/// its holder may have to give up meanwhile.
#[async_trait]
pub trait YieldableLane: fmt::Debug + Send + Sync + 'static {
    /// Wait until the lane is wanted from whoever decodes on it: by the user's interaction,
    /// or because its holder gave it up. Cancel-safe.
    async fn yield_requested(&self);

    /// Give the lane up if it is wanted, then wait to hold one again: the number of the
    /// lane then held, or `None` when the run was cancelled first.
    async fn give_way(&self) -> Option<u32>;

    /// Give the lane up while whoever decodes on it waits on a parked prompt, until the
    /// next [`Self::give_way`]. A lane that is not given up for a prompt stays held.
    fn set_aside(&self) {}
}

/// A hold on one model lane beside a turn's own, which is free again once this is dropped.
pub trait HeldLane: fmt::Debug + Send + Sync + 'static {
    /// The lane as the sub-agent it is held for, and those below it, decode on it.
    fn decoded_on(&self) -> Arc<dyn YieldableLane>;
}

/// Where a turn gets lanes beside its own, for the sub-agents it runs at once.
#[async_trait]
pub trait SpareLanes: fmt::Debug + Send + Sync + 'static {
    /// Wait for a lane nothing holds, other than the main one, and hold it. Never
    /// resolves while the model has one lane. Cancel-safe.
    async fn spare(&self) -> Box<dyn HeldLane>;
}

/// Where the `relay` calls of a turn's own agent are stored while they run.
#[async_trait]
pub trait RelayLog: fmt::Debug + Send + Sync + 'static {
    /// Store that tool call `tool_call_id` started the plan `arguments` asks for, and
    /// return what the call is stored as; `None` when it could not be stored.
    async fn begin(&self, tool_call_id: &str, arguments: &Value) -> Option<RelayCallId>;

    /// Stored call `call` as a later call of the same session resumes it; `None` when
    /// the session holds no such call.
    async fn stored(&self, call: RelayCallId) -> Option<StoredRelayCall>;

    /// Store `handed_on` as what run `step` of stored call `call` hands on, in place of
    /// what its end left. The write is ordered after the turn's writes already queued,
    /// so the run's end must have been streamed and stored first.
    async fn hand_on(&self, call: RelayCallId, step: u32, handed_on: String);
}

/// Whether tool calls have read this machine into a history, after which anything the model
/// sends out could carry what they read. What a remote MCP server returned counts too, and is
/// told apart. Clones share the answer.
#[derive(Debug, Clone, Default)]
pub struct HostReads(Arc<Mutex<ReadSources>>);

#[derive(Debug, Default)]
struct ReadSources {
    this_machine: bool,
    remote_servers: HashSet<McpServerName>,
}

impl HostReads {
    /// A history already known to hold what tool calls read from this machine, or to hold none.
    pub fn known(seen: bool) -> Self {
        Self(Arc::new(Mutex::new(ReadSources {
            this_machine: seen,
            ..ReadSources::default()
        })))
    }

    /// Whether a tool call has read this machine or a remote server into the history.
    pub fn seen(&self) -> bool {
        let sources = self.0.lock();
        sources.this_machine || !sources.remote_servers.is_empty()
    }

    /// Whether a tool call has read anything into the history but what `server` returned.
    pub fn seen_beyond(&self, server: &McpServerName) -> bool {
        let sources = self.0.lock();
        sources.this_machine || sources.remote_servers.iter().any(|read| read != server)
    }

    /// Note that a tool call read this machine into the history.
    pub fn record(&self) {
        self.0.lock().this_machine = true;
    }

    /// Note that a tool call read what remote `server` returned into the history.
    pub fn record_remote(&self, server: &McpServerName) {
        self.0.lock().remote_servers.insert(server.clone());
    }
}

/// What an agent is told of a prompt its tool call was denied, beside the call's result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decline {
    /// The user declined with these words.
    Said(String),
    /// The user said no to what the agent asked, in this call or earlier in the turn.
    Stands,
    /// The user said no to what a sub-agent the call started asked.
    StandsForSubAgent,
}

/// How a prompt of the turn ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Settled {
    Approved(Approval),
    /// The user said a plain no, now or earlier in the turn.
    Declined,
    DeclinedWithMessage,
    /// Denied without the user's word on it.
    Unanswered,
}

impl Settled {
    fn approval(self) -> Approval {
        match self {
            Self::Approved(approval) => approval,
            Self::Declined | Self::DeclinedWithMessage | Self::Unanswered => Approval::Deny,
        }
    }
}

/// The declines an agent is yet to be told of. Clones share them.
#[derive(Debug, Clone, Default)]
struct Declines(Arc<Mutex<Vec<Decline>>>);

impl Declines {
    fn add(&self, decline: Decline) {
        let mut declines = self.0.lock();
        if !declines.contains(&decline) {
            declines.push(decline);
        }
    }
}

/// What an agent is told beside the result of its tool call in flight if the call is cut
/// off. Clones share the note.
#[derive(Debug, Clone, Default)]
struct CutOffNote(Arc<Mutex<Option<String>>>);

/// The questions an agent's tool calls passed to the agent that set its task, kept until
/// its loop takes them. Clones share the questions.
#[derive(Debug, Clone, Default)]
struct PassedUp(Arc<Mutex<Vec<Question>>>);

/// The ids an agent's loop gives the sub-agents its tool calls start. Clones share the count.
#[derive(Debug, Clone, Default)]
struct AgentIds(Arc<AtomicU32>);

/// The tool call in flight on its agent's event stream, and the tools that agent is offered.
#[derive(Debug, Clone)]
struct CallStream {
    events: mpsc::Sender<LlmEvent>,
    call_id: String,
    offered: Arc<ToolRegistry>,
}

/// The turn a tool call belongs to: who answers its prompts, its agent's event stream, the lane
/// its agent asks for, where it gets lanes for sub-agents, and what its history has read
/// from this machine. The default belongs to no turn: prompts are denied, events go nowhere,
/// its agent is on the main lane and gets no other, on the host, and its history is new.
#[derive(Debug, Clone)]
pub struct TurnContext {
    router: Option<Arc<ConfirmRouter>>,
    declines: Declines,
    /// The declines of each agent that called down to this one, outermost first.
    callers_declines: Vec<Declines>,
    cut_off_note: CutOffNote,
    passed_up: PassedUp,
    agent_ids: AgentIds,
    listed_elements: ListedElements,
    looked_windows: LookedWindows,
    granted_apps: GrantedApps,
    shared_seat: SharedSeat,
    own_seat: OwnSeatUse,
    own_output: OwnOutput,
    call: Option<CallStream>,
    lane: Option<Arc<dyn YieldableLane>>,
    spare_lanes: Option<Arc<dyn SpareLanes>>,
    /// `None` in a quarantine that holds nothing of this machine's, whose reads are not
    /// recorded.
    host_reads: Option<HostReads>,
    /// Where each agent that called down to this one records its reads, outermost first.
    callers_host_reads: Vec<HostReads>,
    /// What the turn's agent works in; `None` for an agent on the host.
    quarantine: Option<Arc<Quarantine>>,
    /// The images sent with the task the turn's agent works on, in the order sent: the
    /// user's for the main agent, its brief's for a sub-agent.
    user_images: Arc<[Attachment]>,
    /// `None` for a turn that is not persisted, and for a sub-agent, whose calls are
    /// stored with its history.
    relay_log: Option<Arc<dyn RelayLog>>,
}

impl Default for TurnContext {
    fn default() -> Self {
        Self {
            router: None,
            declines: Declines::default(),
            callers_declines: Vec::new(),
            cut_off_note: CutOffNote::default(),
            passed_up: PassedUp::default(),
            agent_ids: AgentIds::default(),
            listed_elements: ListedElements::default(),
            looked_windows: LookedWindows::default(),
            granted_apps: GrantedApps::default(),
            shared_seat: SharedSeat::default(),
            own_seat: OwnSeatUse::default(),
            own_output: OwnOutput::default(),
            call: None,
            lane: None,
            spare_lanes: None,
            host_reads: Some(HostReads::default()),
            callers_host_reads: Vec::new(),
            quarantine: None,
            user_images: Arc::default(),
            relay_log: None,
        }
    }
}

impl TurnContext {
    /// A turn whose prompts `router` answers.
    pub fn answered_by(router: Arc<ConfirmRouter>) -> Self {
        Self {
            router: Some(router),
            ..Self::default()
        }
    }

    /// Run on `lane`, asking for it before each model step and giving it up when it is wanted.
    pub fn on_lane(mut self, lane: Arc<dyn YieldableLane>) -> Self {
        self.lane = Some(lane);
        self
    }

    /// Run sub-agents beside the turn's own lane on the lanes `spare_lanes` grants.
    pub fn with_spare_lanes(mut self, spare_lanes: Arc<dyn SpareLanes>) -> Self {
        self.spare_lanes = Some(spare_lanes);
        self
    }

    /// Record what the turn's tool calls read from this machine in `host_reads`, which every
    /// turn over the same history shares.
    pub fn reading_into(mut self, host_reads: HostReads) -> Self {
        self.host_reads = Some(host_reads);
        self
    }

    /// Store the `relay` calls of the turn's own agent in `log` while they run.
    pub fn storing_relays_in(mut self, log: Arc<dyn RelayLog>) -> Self {
        self.relay_log = Some(log);
        self
    }

    /// A turn whose agent was sent `images` with its task.
    pub fn with_user_images(mut self, images: &[Attachment]) -> Self {
        self.user_images = images.into();
        self
    }

    /// The same turn for a sub-agent that this turn's agent started in `quarantine`,
    /// whose history is its own: its reads are recorded in `host_reads`, and not at all
    /// when its quarantine holds nothing of this machine's.
    pub fn quarantined(&self, quarantine: Arc<Quarantine>, host_reads: Option<HostReads>) -> Self {
        let mut callers_host_reads = self.callers_host_reads.clone();
        callers_host_reads.extend(self.host_reads.clone());
        Self {
            host_reads,
            callers_host_reads,
            quarantine: Some(quarantine),
            relay_log: None,
            ..self.clone()
        }
    }

    /// The same turn for one agent's loop, which alone is told what the user says when declining
    /// the prompts its tool calls raise and takes the questions they pass up. It has its own
    /// sub-agent numbers, `ui` elements, looks, grants, devices and output, and no call in flight.
    pub fn for_agent(mut self) -> Self {
        self.callers_declines
            .push(std::mem::take(&mut self.declines));
        self.cut_off_note = CutOffNote::default();
        self.passed_up = PassedUp::default();
        self.agent_ids = AgentIds::default();
        self.listed_elements = ListedElements::default();
        self.looked_windows = LookedWindows::default();
        self.granted_apps = GrantedApps::default();
        self.shared_seat = SharedSeat::default();
        self.own_seat = OwnSeatUse::default();
        self.own_output = OwnOutput::default();
        self.call = None;
        self
    }

    /// The same turn for tool call `call_id` of the agent that streams on `events` and is
    /// offered `offered`.
    pub fn in_call(
        &self,
        events: mpsc::Sender<LlmEvent>,
        call_id: &str,
        offered: Arc<ToolRegistry>,
    ) -> Self {
        Self {
            call: Some(CallStream {
                events,
                call_id: call_id.to_owned(),
                offered,
            }),
            ..self.clone()
        }
    }

    /// Ask whoever answers the turn's prompts, unless they already declined the same thing in
    /// this turn. Denied when nobody answers. What the agent is to hear of a denial waits in
    /// [`take_declines`](Self::take_declines).
    pub async fn ask(&self, req: ConfirmationRequest) -> Approval {
        let settled = self.settle(req).await;
        if settled == Settled::Declined {
            self.tell_decline_stands();
        }
        settled.approval()
    }

    /// Ask as [`ask`](Self::ask) does, for a tool whose own result says what to do after a
    /// plain no: of a denial the agent is told only the user's words.
    pub async fn ask_explaining_no(&self, req: ConfirmationRequest) -> Approval {
        self.settle(req).await.approval()
    }

    async fn settle(&self, req: ConfirmationRequest) -> Settled {
        let Some(router) = &self.router else {
            warn!(
                target: "assistd::policy",
                tool = %req.tool,
                pattern = %req.matched_pattern,
                "command denied: no IPC client attached to ask"
            );
            return Settled::Unanswered;
        };
        if router.already_declined(&req) {
            info!(
                target: "assistd::policy",
                tool = %req.tool,
                pattern = %req.matched_pattern,
                "command denied: the user already declined it in this turn"
            );
            return Settled::Declined;
        }
        match router.ask(req.clone()).await {
            Answer::Choice(Approval::Deny) if router.already_declined(&req) => Settled::Declined,
            Answer::Choice(Approval::Deny) => Settled::Unanswered,
            Answer::Choice(approval) => Settled::Approved(approval),
            Answer::Message(message) => {
                self.declines.add(Decline::Said(message));
                Settled::DeclinedWithMessage
            }
        }
    }

    fn tell_decline_stands(&self) {
        self.declines.add(Decline::Stands);
        for caller in &self.callers_declines {
            caller.add(Decline::StandsForSubAgent);
        }
    }

    /// What the agent is to be told of the prompts denied since the last call, oldest first.
    pub fn take_declines(&self) -> Vec<Decline> {
        std::mem::take(&mut self.declines.0.lock())
    }

    /// Have the calling agent told `note` beside the result of its tool call in flight if
    /// that call is cut off, by the turn's end or its own deadline; `None` takes an earlier
    /// note back.
    pub fn say_if_cut_off(&self, note: Option<String>) {
        *self.cut_off_note.0.lock() = note;
    }

    /// What the agent is told of its tool call that just ended, if the call was cut off.
    pub fn take_cut_off_note(&self) -> Option<String> {
        self.cut_off_note.0.lock().take()
    }

    /// Pass `questions` to the agent that set the calling agent's task: that agent's run
    /// ends on them once the step's calls have their results.
    pub fn pass_up(&self, questions: Vec<Question>) {
        self.passed_up.0.lock().extend(questions);
    }

    /// The questions the agent's tool calls passed up since the last call, in order.
    pub fn take_passed_up(&self) -> Vec<Question> {
        std::mem::take(&mut self.passed_up.0.lock())
    }

    pub(crate) fn listed_elements(&self) -> &ListedElements {
        &self.listed_elements
    }

    pub(crate) fn looked_windows(&self) -> &LookedWindows {
        &self.looked_windows
    }

    pub(crate) fn granted_apps(&self) -> &GrantedApps {
        &self.granted_apps
    }

    pub(crate) fn shared_seat(&self) -> &SharedSeat {
        &self.shared_seat
    }

    pub(crate) fn own_seat(&self) -> &OwnSeatUse {
        &self.own_seat
    }

    pub(crate) fn own_output(&self) -> &OwnOutput {
        &self.own_output
    }

    /// End the agent's use of the desktop: take the devices `ui` typed and clicked with
    /// off their seats, give the user's focus back to the window it was moved from, and remove
    /// the agent's own output with the windows on it.
    pub async fn leave_desktop(&self) {
        self.shared_seat.give_back().await;
        self.own_seat.leave().await;
        self.own_output.remove().await;
    }

    /// Note that a tool call read this machine into the turn's history.
    pub fn record_host_read(&self) {
        if let Some(host_reads) = &self.host_reads {
            host_reads.record();
        }
    }

    /// Note that a tool call read what remote `server` returned into the turn's history.
    pub fn record_remote_read(&self, server: &McpServerName) {
        if let Some(host_reads) = &self.host_reads {
            host_reads.record_remote(server);
        }
    }

    /// Whether a tool call has read this machine or a remote server into the turn's history.
    pub fn has_read_host(&self) -> bool {
        self.host_reads.as_ref().is_some_and(HostReads::seen)
    }

    /// Whether this machine has been read into the turn's history or into the history of
    /// an agent that called down to it, whose brief could carry what it read.
    pub fn chain_has_read_host(&self) -> bool {
        self.has_read_host() || self.callers_host_reads.iter().any(HostReads::seen)
    }

    /// [`chain_has_read_host`](Self::chain_has_read_host), leaving out what `server` itself
    /// returned.
    pub fn chain_has_read_beyond(&self, server: &McpServerName) -> bool {
        self.host_reads
            .iter()
            .chain(&self.callers_host_reads)
            .any(|host_reads| host_reads.seen_beyond(server))
    }

    /// The quarantine the turn's agent works in; `None` for an agent on the host.
    pub fn quarantine(&self) -> Option<&Arc<Quarantine>> {
        self.quarantine.as_ref()
    }

    /// Where the paths the turn's agent names resolve: its quarantine, else the host.
    pub fn file_scope(&self) -> FileScope {
        self.quarantine
            .as_ref()
            .map_or(FileScope::Host, |quarantine| quarantine.scope())
    }

    /// The images sent with the task the turn's agent works on, in the order sent.
    pub fn user_images(&self) -> &[Attachment] {
        &self.user_images
    }

    /// Who answers the turn's prompts; `None` when nobody can.
    pub fn router(&self) -> Option<&Arc<ConfirmRouter>> {
        self.router.as_ref()
    }

    /// Where the turn gets lanes beside its own; `None` when it gets none.
    pub fn spare_lanes(&self) -> Option<&Arc<dyn SpareLanes>> {
        self.spare_lanes.as_ref()
    }

    /// The lane the turn's agent asks for before each model step; `None` on the main
    /// lane, held for the whole turn.
    pub fn lane(&self) -> Option<&Arc<dyn YieldableLane>> {
        self.lane.as_ref()
    }

    /// The saved task the turn is a run of, with no user present; `None` for any other turn.
    pub fn task_run(&self) -> Option<TaskId> {
        self.router.as_ref().and_then(|router| router.task_run())
    }

    /// The mode the turn's prompts are answered under; Manual when nobody answers them.
    pub fn permission_mode(&self) -> PermissionMode {
        self.router
            .as_ref()
            .map_or(PermissionMode::Manual, |router| router.mode())
    }

    /// Whether the turn's prompts are asked out loud.
    pub fn asks_aloud(&self) -> bool {
        self.router
            .as_ref()
            .is_some_and(|router| router.asks_aloud())
    }

    /// The web hosts the user granted to the turn out loud; `None` when its prompts are not
    /// asked out loud.
    pub fn granted_hosts(&self) -> Option<Vec<String>> {
        self.router
            .as_ref()
            .and_then(|router| router.granted_hosts())
    }

    /// How many more web hosts a headless turn may ask about before its user must agree to a
    /// plan naming the rest; `None` once they have, and for any other turn.
    pub fn unplanned_sites_left(&self) -> Option<usize> {
        self.router
            .as_ref()
            .and_then(|router| router.unplanned_sites_left())
    }

    /// Whether the turn is planning.
    pub fn planning(&self) -> bool {
        self.router.as_ref().is_some_and(|router| router.planning())
    }

    /// How many asks the turn's router has refused while planning.
    pub fn refused_while_planning(&self) -> usize {
        self.router
            .as_ref()
            .map_or(0, |router| router.refused_while_planning())
    }

    /// Watch whether one of the turn's prompts waits for a later answer; `None` when none can.
    pub fn parked(&self) -> Option<watch::Receiver<bool>> {
        self.router.as_ref().map(|router| router.parked())
    }

    /// Where the `relay` calls of the turn's own agent are stored while they run; `None`
    /// when they are stored with their results.
    pub fn relay_log(&self) -> Option<&Arc<dyn RelayLog>> {
        self.relay_log.as_ref()
    }

    /// The id the model gave the tool call in flight; `None` outside a tool call.
    pub fn call_id(&self) -> Option<&str> {
        self.call.as_ref().map(|call| call.call_id.as_str())
    }

    /// The tools the calling agent is offered; `None` outside a tool call.
    pub fn offered_tools(&self) -> Option<&Arc<ToolRegistry>> {
        self.call.as_ref().map(|call| &call.offered)
    }

    /// The id of the next sub-agent a tool call of this agent's loop starts.
    pub fn next_agent_id(&self) -> AgentId {
        AgentId(self.agent_ids.0.fetch_add(1, Ordering::Relaxed) + 1)
    }

    /// Stream `event` as the calling agent's own; dropped outside a tool call and once the
    /// turn has ended.
    pub async fn emit(&self, event: LlmEvent) {
        if let Some(call) = &self.call {
            let _ = call.events.send(event).await;
        }
    }

    /// Stream `event` on the calling agent's stream as sub-agent `agent`'s, which the call
    /// in flight started.
    pub async fn emit_from(&self, agent: AgentId, event: LlmEvent) {
        if let Some(call) = &self.call {
            let wrapped = LlmEvent::FromAgent {
                agent,
                call_id: call.call_id.clone(),
                event: Box::new(event),
            };
            let _ = call.events.send(wrapped).await;
        }
    }
}
