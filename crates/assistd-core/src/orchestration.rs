//! What a `relay` call runs: the call as parsed, what is checked before a plan starts, the
//! agents of a plan, a fork and a follow-up, the review of a step's answer, and the report
//! each run comes back as.

use std::collections::HashSet;
use std::fmt::Display;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::watch;

use assistd_accessibility::AccessibilityClient;
use assistd_config::{AgentName, AgentSpec, AgentTool, AgentsConfig, ToolsOutputConfig};
use assistd_ipc::Access;
use assistd_llm::SlotStash;
use assistd_memory::SessionId;
use assistd_search::SearxngClient;
use assistd_tools::commands::{BashPolicyCfg, DocsCommand, SearchCommand, UiCommand};
use assistd_tools::{
    ApprovalGate, Approvals, ConfirmationGate, FileScope, OpenPrompts, PresentSpec, SandboxInfo,
    ToolError, ToolOutput, ToolRegistry, TurnContext, VisionGate,
};
use assistd_wm::Abilities;

use crate::agent::AgentHost;

use call::Call;
use report::Returned;

mod answers;
mod artifacts;
mod brief;
mod call;
mod checks;
mod follow_up;
mod fork;
mod lane;
mod map;
mod plan;
mod quarantined;
mod report;
mod resume;
mod sizing;
#[cfg(test)]
pub(crate) mod test_lane;

pub use answers::AnswerDirs;
pub(crate) use answers::delete_answer_files;
pub(crate) use brief::USER_IMAGE_PREFIX;
pub(crate) use call::{MAX_RELAY_DEPTH, Request};
pub(crate) use report::{bytes_of, head_within, quoted_between, sanitised};
pub(crate) use resume::{RESUME, resume_hint};
pub(crate) use sizing::{BYTES_PER_LINE, BYTES_PER_TOKEN, text_tokens};

/// The result of a call whose web steps the user declined.
pub(crate) const WEB_RELAY_DECLINED: &str =
    "[error] relay: the user declined sending this task to the web. Try: answering without it";

/// Share of the history budget, in percent, the answers a call returns may take together
/// in the history they are returned to.
pub(crate) const RESULT_PERCENT: u64 = 25;

/// Share of the most steps a plan may have, in percent, that a plan for a small task
/// keeps to, and the fewest that share comes to.
const SMALL_PLAN_PERCENT: usize = 10;
const SMALL_PLAN_FLOOR: usize = 3;

/// The same for a plan for a medium task.
const MEDIUM_PLAN_PERCENT: usize = 30;
const MEDIUM_PLAN_FLOOR: usize = 6;

/// How much one `relay` call may plan.
#[derive(Debug, Clone, Copy)]
pub struct PlanLimits {
    max_steps: usize,
    max_map_items: usize,
    max_review_rounds: usize,
}

impl PlanLimits {
    /// Most steps one plan may have.
    pub(crate) fn max_steps(self) -> usize {
        self.max_steps
    }

    /// Most items one map step may run over.
    pub(crate) fn max_map_items(self) -> usize {
        self.max_map_items
    }

    /// Most rounds the review of one step's answer may take.
    pub(crate) fn max_review_rounds(self) -> usize {
        self.max_review_rounds
    }

    /// Most steps the model is told to plan for a small task.
    pub(crate) fn small_plan_steps(self) -> usize {
        self.share(SMALL_PLAN_PERCENT, SMALL_PLAN_FLOOR)
    }

    /// Most steps the model is told to plan for a medium task.
    pub(crate) fn medium_plan_steps(self) -> usize {
        self.share(MEDIUM_PLAN_PERCENT, MEDIUM_PLAN_FLOOR)
    }

    /// `percent` of the most steps, rounded up, no fewer than `floor` and no more than
    /// the most.
    fn share(self, percent: usize, floor: usize) -> usize {
        (self.max_steps * percent)
            .div_ceil(100)
            .max(floor)
            .min(self.max_steps)
    }
}

impl From<&AgentsConfig> for PlanLimits {
    fn from(config: &AgentsConfig) -> Self {
        let count = |configured: u32| usize::try_from(configured).unwrap_or(usize::MAX);
        Self {
            max_steps: count(config.max_plan_steps.get()),
            max_map_items: count(config.max_map_items.get()),
            max_review_rounds: count(config.max_review_rounds.get()),
        }
    }
}

/// What a relay needs beyond the policy the main tools are built with.
#[derive(Debug)]
pub struct RelayDeps {
    /// Where each sub-agent is started, on a history of its own.
    pub host: AgentHost,
    /// Keeps the main lane's slot state for the caller and for each sub-agent that
    /// decodes there while another agent uses the slot.
    pub slot_stash: Arc<SlotStash>,
    /// The directory each relay's quarantine is created in.
    pub dir: PathBuf,
    /// The history budget of the calling backend and of each sub-agent, in tokens.
    pub subagent_context_tokens: u32,
    /// Where each sub-agent's answer and the files it left are saved.
    pub answers: AnswerDirs,
    /// The active session.
    pub session: watch::Receiver<SessionId>,
    pub limits: PlanLimits,
}

/// The policy a relay's quarantine holds its commands to.
#[derive(Debug)]
pub(crate) struct RelayPolicy {
    pub sandbox: Arc<SandboxInfo>,
    pub bash: Arc<BashPolicyCfg>,
    pub gate: Arc<dyn ConfirmationGate>,
    pub hosts: ApprovalGate,
    pub search: Option<SearxngClient>,
    /// `docs`, for a sub-agent that may query the index; `None` while documents are off.
    pub docs: Option<DocsCommand>,
    /// `search` over stored text, for the same sub-agents; `None` while nothing is searched.
    pub stored_search: Option<SearchCommand>,
    pub output: ToolsOutputConfig,
    /// Whether the model sees the images a brief carries.
    pub vision: Arc<VisionGate>,
    /// `ui`, for a sub-agent whose definition lists it; `None` while `ui` is off.
    pub ui: Option<UiParts>,
}

/// What each sub-agent's `ui` is built from, beside the gate that sub-agent asks through.
#[derive(Debug)]
pub(crate) struct UiParts {
    pub client: Arc<AccessibilityClient>,
    pub compositor: Abilities,
    /// The apps whose windows are read without asking.
    pub approved_apps: Arc<Approvals>,
    /// The apps launched without asking.
    pub approved_launches: Arc<Approvals>,
    pub open_prompts: OpenPrompts,
}

impl UiParts {
    /// `ui` for one sub-agent, which asks the user through `gate` and fits what it lists
    /// to `output`.
    fn command(&self, output: &PresentSpec, gate: Arc<dyn ConfirmationGate>) -> UiCommand {
        UiCommand::new(
            Arc::clone(&self.client),
            &self.compositor,
            output,
            gate,
            Arc::clone(&self.approved_apps),
            Arc::clone(&self.approved_launches),
            self.open_prompts.clone(),
        )
    }
}

/// Runs what one agent's `relay` calls ask for: a plan of sub-agents, each in a fresh
/// quarantine, a fork of the calling agent, or the next turn of a sub-agent the calling
/// run kept. A run is cancelled by dropping it, which removes its quarantine.
#[derive(Debug)]
pub(crate) struct Orchestrator {
    deps: Arc<RelayDeps>,
    policy: Arc<RelayPolicy>,
    /// Every definition loaded, among which an agent's `agents` names its own.
    catalog: Arc<[Arc<AgentSpec>]>,
    /// The definitions a plan's steps may name.
    agents: Vec<Arc<AgentSpec>>,
    /// The sub-agent whose calls these are; `None` for the main agent's.
    caller: Option<CallingSubAgent>,
}

impl Orchestrator {
    /// The main agent's orchestrator, which starts one kind of sub-agent per definition in
    /// `agents`.
    pub(crate) fn new(deps: RelayDeps, policy: RelayPolicy, agents: Vec<AgentSpec>) -> Self {
        let agents: Vec<Arc<AgentSpec>> = agents.into_iter().map(Arc::new).collect();
        Self {
            deps: Arc::new(deps),
            policy: Arc::new(policy),
            catalog: agents.as_slice().into(),
            agents,
            caller: None,
        }
    }

    /// The orchestrator of the calls a sub-agent started from `spec` by a call of `turn`
    /// makes, asking the user through `gate`. `None` when its file does not list `relay`,
    /// and at the deepest level a sub-agent may work at.
    pub(super) fn of_sub_agent(
        &self,
        spec: &AgentSpec,
        gate: Arc<dyn ConfirmationGate>,
        turn: &TurnContext,
    ) -> Option<Self> {
        if !spec.tools.holds(AgentTool::Relay) || !self.sub_agents_may_relay() {
            return None;
        }
        Some(Self {
            deps: Arc::clone(&self.deps),
            policy: Arc::clone(&self.policy),
            catalog: Arc::clone(&self.catalog),
            agents: self.started_by(spec).cloned().collect(),
            caller: Some(CallingSubAgent {
                level: self.level() + 1,
                gate,
                main_tools: self.mcp_tools(turn).cloned(),
            }),
        })
    }

    /// The definitions a plan's steps may name.
    pub(crate) fn agents(&self) -> &[Arc<AgentSpec>] {
        &self.agents
    }

    /// Whether the calling agent is the main agent, which alone may fork.
    pub(crate) fn serves_main_agent(&self) -> bool {
        self.caller.is_none()
    }

    /// Whether a sub-agent started here from a definition that lists `relay` is offered it.
    pub(crate) fn sub_agents_may_relay(&self) -> bool {
        self.level() + 1 < MAX_RELAY_DEPTH
    }

    /// How many levels below the main agent the calling agent works; 0 for the main agent.
    fn level(&self) -> usize {
        self.caller.as_ref().map_or(0, |caller| caller.level)
    }

    /// Who the calling agent's prompts are asked through.
    fn gate(&self) -> &Arc<dyn ConfirmationGate> {
        self.caller
            .as_ref()
            .map_or(&self.policy.gate, |caller| &caller.gate)
    }

    /// The registry a sub-agent's MCP tools are taken from: the main agent's, which a call
    /// of `turn` is offered when the main agent makes it.
    fn mcp_tools<'a>(&'a self, turn: &'a TurnContext) -> Option<&'a Arc<ToolRegistry>> {
        match &self.caller {
            Some(caller) => caller.main_tools.as_ref(),
            None => turn.offered_tools(),
        }
    }

    /// The definitions `spec`'s `agents` names.
    fn started_by<'a>(&'a self, spec: &'a AgentSpec) -> impl Iterator<Item = &'a Arc<AgentSpec>> {
        spec.agents
            .iter()
            .filter_map(|named| self.catalog.iter().find(|agent| agent.name == *named))
    }

    /// Whether a sub-agent started from `spec`, or any it could start in turn, is shown
    /// the index, the windows of apps or the tools of an MCP server, which hold this
    /// machine's data.
    fn reaches_host_data(&self, spec: &AgentSpec) -> bool {
        let mut seen: HashSet<&AgentName> = HashSet::from([&spec.name]);
        let mut unchecked = vec![spec];
        while let Some(spec) = unchecked.pop() {
            let tools = &spec.tools;
            if tools.searches_index() || tools.holds(AgentTool::Ui) || !spec.mcp_servers.is_empty()
            {
                return true;
            }
            let started = self.started_by(spec).map(Arc::as_ref);
            unchecked.extend(started.filter(|started| seen.insert(&started.name)));
        }
        false
    }

    /// Whether a sub-agent started here from `spec` can be reported this machine's data by
    /// one it starts in turn, directly or through others.
    fn reported_host_data(&self, spec: &AgentSpec) -> bool {
        self.sub_agents_may_relay()
            && self
                .started_by(spec)
                .any(|started| self.reaches_host_data(started))
    }

    /// How much one call may plan.
    pub(crate) fn limits(&self) -> PlanLimits {
        self.deps.limits
    }

    /// The history budget of each sub-agent, in tokens.
    pub(crate) fn subagent_context_tokens(&self) -> u64 {
        u64::from(self.deps.subagent_context_tokens)
    }

    /// What `args` asks for, its paths resolved in `scope`, the calling agent's. Errors
    /// name the argument that is missing, malformed or not allowed with the others, and
    /// refuse a sub-agent a fork or a stored call to resume.
    pub(crate) fn parse(&self, args: &Value, scope: &FileScope) -> Result<Request, ToolError> {
        let request = Request::parse(args, &self.agents, scope, self.limits())?;
        let refused = match &request {
            _ if self.serves_main_agent() => return Ok(request),
            Request::Start(Call::Fork(_)) => {
                "a sub-agent cannot fork: `agent` must name one of the kinds this tool lists"
            }
            Request::Resume(_) => {
                "a sub-agent cannot resume a call: pass the steps to run in a new call"
            }
            Request::Start(Call::Plan(_) | Call::Continue(_)) => return Ok(request),
        };
        Err(ToolError::InvalidArgs(refused.into()))
    }

    /// Whether `call`'s result can carry this machine's data: a step is handed files or
    /// sent an image, or its sub-agent or one below it reaches the index, the windows of
    /// apps or an MCP server.
    pub(crate) fn brings_host_data(&self, call: &Call) -> bool {
        call.brings_host_data(|spec| self.reaches_host_data(spec))
    }

    /// Run `call` as a tool call of `turn`: a plan's steps in order, a fork on the calling
    /// agent's history, or a follow-up as the next turn of the sub-agent it names.
    pub(crate) async fn run(&self, call: Call, turn: &TurnContext) -> CallEnd {
        match call {
            Call::Plan(plan) => self.run_plan(*plan, turn).await,
            Call::Fork(brief) => self.run_fork(brief, turn).await,
            Call::Continue(follow_up) => self.run_follow_up(follow_up, turn).await,
        }
    }

    /// The tool result of a call that ended as `end` after `elapsed`: its reports cut to
    /// the share of the history a result may take, or the line that says why it has none.
    pub(crate) fn render(&self, end: CallEnd, elapsed: Duration) -> ToolOutput {
        let output = match end.returned {
            Ok(returned) => {
                let result_tokens = self.history_share(RESULT_PERCENT);
                ToolOutput::text(returned.render(result_tokens), elapsed)
            }
            Err(result) => ToolOutput::failed(result, elapsed),
        };
        ToolOutput {
            accesses: end.touched,
            ..output
        }
    }

    /// `percent` of the history budget, in tokens.
    fn history_share(&self, percent: u64) -> u32 {
        let share = self.subagent_context_tokens() * percent / 100;
        u32::try_from(share).unwrap_or(u32::MAX)
    }

    /// A new file on this machine for a sub-agent's answer, in the active session's
    /// directory among the relays that hold what was read from it when `holds_host_data`.
    fn answer_file(&self, holds_host_data: bool) -> PathBuf {
        let session = *self.deps.session.borrow();
        self.deps.answers.new_answer_file(session, holds_host_data)
    }
}

/// A sub-agent that may relay, as the orchestrator of its calls knows it.
#[derive(Debug)]
struct CallingSubAgent {
    /// How many levels below the main agent it works, from 1.
    level: usize,
    /// Asks the user as this sub-agent, naming its task.
    gate: Arc<dyn ConfirmationGate>,
    /// The tools the main agent was offered when its call started the tree, which hold
    /// every MCP tool a sub-agent may be allowed; `None` when it made no tool call.
    main_tools: Option<Arc<ToolRegistry>>,
}

/// How a call ended: the reports its run came back as, or the result that says why there
/// is none, with what its agents touched outside a quarantine.
#[derive(Debug)]
pub(crate) struct CallEnd {
    returned: Result<Returned, String>,
    touched: Vec<Access>,
}

impl CallEnd {
    /// The end of a call whose run gave `outcome` after touching `touched`.
    fn of(outcome: Result<impl Into<Returned>, impl Display>, touched: Vec<Access>) -> Self {
        Self {
            returned: outcome
                .map(Into::into)
                .map_err(|error| format!("[error] relay: {error}")),
            touched,
        }
    }

    /// The end of a call that started no run, with `result` as all it returns.
    fn refused(result: impl Into<String>) -> Self {
        Self {
            returned: Err(result.into()),
            touched: Vec::new(),
        }
    }
}
