//! What a `relay` call runs: the call as parsed, what is checked before a plan starts, the
//! agents of a plan, a fork and a follow-up, and the report each run comes back as.

use std::fmt::Display;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::watch;

use assistd_config::{AgentSpec, ToolsOutputConfig};
use assistd_ipc::Access;
use assistd_llm::SlotStash;
use assistd_memory::SessionId;
use assistd_search::SearxngClient;
use assistd_tools::commands::{BashPolicyCfg, DocsCommand, SearchCommand};
use assistd_tools::{
    ApprovalGate, ConfirmationGate, FileScope, SandboxInfo, ToolError, ToolOutput, TurnContext,
    VisionGate,
};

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
mod plan;
mod quarantined;
mod report;
mod sizing;
#[cfg(test)]
pub(crate) mod test_lane;

pub use answers::AnswerDirs;
pub(crate) use answers::delete_answer_files;
pub(crate) use brief::USER_IMAGE_PREFIX;
pub(crate) use call::MAX_PLAN_STEPS;
pub(crate) use sizing::text_tokens;

/// The result of a call whose web steps the user declined.
pub(crate) const WEB_RELAY_DECLINED: &str =
    "[error] relay: the user declined sending this task to the web. Try: answering without it";

/// Share of the history budget, in percent, the answers a call returns may take together
/// in the history they are returned to.
const RESULT_PERCENT: u64 = 25;

/// What a relay needs beyond the policy the main tools are built with.
#[derive(Debug)]
pub struct RelayDeps {
    /// Where each sub-agent is started, on a history of its own.
    pub host: AgentHost,
    /// Keeps the calling backend's slot state across each relay.
    pub slot_stash: Arc<SlotStash>,
    /// The directory each relay's quarantine is created in.
    pub dir: PathBuf,
    /// The history budget of the calling backend and of each sub-agent, in tokens.
    pub subagent_context_tokens: u32,
    /// Where each sub-agent's answer and the files it left are saved.
    pub answers: AnswerDirs,
    /// The active session.
    pub session: watch::Receiver<SessionId>,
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
}

/// Runs what a `relay` call asks for: a plan of sub-agents, each in a fresh quarantine, a
/// fork of the calling agent, or the next turn of a sub-agent the calling run kept. A
/// calling agent that is itself in a quarantine names its inputs as it sees them there,
/// and is shown there what its sub-agents saved. A run is cancelled by dropping it, which
/// removes its quarantine.
#[derive(Debug)]
pub(crate) struct Orchestrator {
    deps: RelayDeps,
    policy: RelayPolicy,
    agents: Vec<Arc<AgentSpec>>,
}

impl Orchestrator {
    /// An orchestrator that starts one kind of sub-agent per definition in `agents`.
    pub(crate) fn new(deps: RelayDeps, policy: RelayPolicy, agents: Vec<AgentSpec>) -> Self {
        Self {
            deps,
            policy,
            agents: agents.into_iter().map(Arc::new).collect(),
        }
    }

    /// The definitions a plan's steps may name.
    pub(crate) fn agents(&self) -> &[Arc<AgentSpec>] {
        &self.agents
    }

    /// The history budget of each sub-agent, in tokens.
    pub(crate) fn subagent_context_tokens(&self) -> u64 {
        u64::from(self.deps.subagent_context_tokens)
    }

    /// The call `args` asks for, its paths read as `scope`, the calling agent's, reads
    /// them. Errors name the argument that is missing, malformed or not allowed with the
    /// others.
    pub(crate) fn parse(&self, args: &Value, scope: &FileScope) -> Result<Call, ToolError> {
        Call::parse(args, &self.agents, scope)
    }

    /// Run `call` as a tool call of `turn`: a plan's steps in order, a fork on the calling
    /// agent's history, or a follow-up as the next turn of the sub-agent it names.
    pub(crate) async fn run(&self, call: Call, turn: &TurnContext) -> CallEnd {
        match call {
            Call::Plan(plan) => self.run_plan(plan, turn).await,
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
