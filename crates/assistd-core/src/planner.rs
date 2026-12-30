//! Plan mode: a turn over a backend that may run only what asks for nothing, ending in a
//! plan the user accepts or revises, or in a task prompt rewritten with a [`Plan`] of its steps.

use std::borrow::Cow;
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use assistd_ipc::{
    Attachment, ModeRecommendation, PermissionMode, Plan, TaskAllowance, TaskPrompt, TaskSpecError,
};
use assistd_llm::{
    LlmBackend, LlmError, LlmEvent, LlmResult, SlotHolder, StepOutcome, ToolCall,
    ToolResultPayload, TurnBackend,
};
use assistd_tools::policy::on_blocking_pool;
use assistd_tools::{
    ActionCheck, ConfirmRouter, SearchPath, Tool, ToolCatalog, ToolError, ToolOutput, ToolRegistry,
    TurnContext,
};

use crate::admission::lanes::{MAIN_LANE, slot_on};
use crate::agent::{Agent, AgentDefinition, AgentEnd, AgentHost};
use crate::raise::RaiseTool;

mod draft;
mod recommend;
mod spoken;
mod switch;

use draft::RefinementDraft;
use recommend::recommended_mode;
use spoken::{EnterSpokenPlanTool, ProposeSpokenPlanTool};
use switch::{ENTER_PLAN_MODE, EXIT_PLAN_MODE, EnterPlanModeTool, ExitPlanModeTool};

/// The tools that move a turn into and out of plan mode.
pub(crate) const PLAN_MODE_TOOLS: [&str; 2] = [ENTER_PLAN_MODE, EXIT_PLAN_MODE];

/// Opens the note rendered at the tail of the history on every step of a planning turn.
const PLAN_MODE_RULES: &str = "Plan mode: do not do the work yet. Find out what it needs \
     using only commands that change nothing. Anything that would ask for confirmation is \
     refused while planning; when a command is refused, note that the step needs approval \
     instead of looking for another way to run it.";

/// Ends the note of a refine's planning turn, whose plan is asked for afterwards.
const FINDINGS_ENDING: &str = "Once you know enough, reply with only a short list of what \
     you found: the paths, commands and hosts the work would use, and anything missing or \
     refused. Do not write the plan or the steps yet; you will be asked for them next, in a \
     fixed format.";

/// Ends the note of a user turn while it plans.
const USER_TURN_PLAN_ENDING: &str = "If something about the work is unclear, ask the user with \
     raise. Once you know enough, call exit_plan_mode with the whole plan; do not write it as \
     a reply. The user accepts it there, and you then carry it out, or tells you what to \
     change.";

/// Ends the note of a headless turn while it plans.
const SPOKEN_PLAN_ENDING: &str = "Once you know enough, call exit_plan_mode with a one-sentence \
     summary and the actions the work needs approved; do not describe the plan as a reply. \
     The user answers out loud, and you then carry it out, stop, or change it as they say.";

/// Appended to a planning tool's result when something in it was refused for asking.
const REFUSED_NOTE: &str = "\n[plan mode: this needed approval, so it was refused and did not \
     run. Note the step, and the approval it needs, for your plan instead.]";

/// Asks for the task prompt rewritten, and its plan, once the planning turn has answered.
const REFINE_INSTRUCTION: &str = "This work will run unattended, with nobody to answer \
     questions. Now give, as JSON, `prompt`: the work rewritten as a self-contained brief for \
     that run. Say what it is for; list the steps, naming the exact paths, commands and hosts \
     you found; say what done looks like and where the result goes; and say what to do when \
     something fails or there is nothing to do. Keep everything the user asked for and add \
     no work they did not ask for. Then give the plan for that brief.";

/// How the plan is laid out, after the refine instruction.
const PLAN_LAYOUT: &str = "`summary` says in a few lines \
     what the work will do. `steps` lists the steps in order, each with a `description` and \
     the `actions` it needs approved to run without asking.";

/// How an anticipated action is named.
const ACTION_KINDS: &str = "An action's `kind` is `program` \
     to run a program that is not read-only (`target` is its name, and `subcommand` its \
     subcommand for a program such as git that is approved per subcommand), `web_host` to \
     reach a web host (`target` is the host name), `mcp_tool` to call an MCP tool (`target` \
     is its full name), `app` to launch an app (`target` is its desktop entry id), \
     `app_windows` to have a sub-agent read and press what an app's windows show with `ui` \
     (`target` is the app's name as `ui windows` shows it), or `write` to change files \
     (`target` is the absolute directory they are in).";

/// What a planning turn is asked to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanAsk {
    /// Plan this piece of work.
    Work(String),
    /// Revise `shown`, what the user was given from the backend's last answer, with
    /// `feedback`.
    Revise { shown: String, feedback: String },
}

/// A task prompt rewritten for unattended runs, the plan of the rewrite, and the mode its
/// runs are best given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refinement {
    pub prompt: TaskPrompt,
    pub plan: Plan,
    pub recommended: ModeRecommendation,
}

/// Why a planning turn ended without a plan.
#[derive(Debug, Error)]
pub enum PlanError {
    #[error("planning was cancelled before the plan was made")]
    Cancelled,
    #[error("planning failed: {0}")]
    Llm(#[from] LlmError),
    #[error("the model's plan could not be read: {0}")]
    Unreadable(#[source] serde_json::Error),
    #[error("the model's prompt was refused: {0}")]
    Prompt(#[from] TaskSpecError),
}

/// What a planning turn may use: tools that ask for nothing, and the checks its anticipated
/// actions face.
#[derive(Debug, Clone)]
pub struct PlanningTools {
    pub registry: Arc<ToolRegistry>,
    pub checks: ActionCheck,
}

impl Default for PlanningTools {
    /// No tools, and checks that find no program and no approval.
    fn default() -> Self {
        Self {
            registry: Arc::new(ToolRegistry::new()),
            checks: ActionCheck::new(SearchPath { dirs: Vec::new() }, None),
        }
    }
}

/// What the planned work will run under, which decides the actions it will ask about.
#[derive(Debug, Clone, Default)]
pub struct WorkPermissions {
    pub mode: PermissionMode,
    /// What it does unasked, on top of what the mode and the standing approvals cover.
    pub allowed: Vec<TaskAllowance>,
}

/// Runs planning turns. Every ask for confirmation in one is refused without prompting, so it
/// runs only what needs no approval.
#[derive(Debug)]
pub struct Planner {
    tools: PlanningTools,
    /// The tools ordinary turns are offered, which an anticipated MCP tool must be among.
    catalog: Arc<ToolCatalog>,
    host: AgentHost,
    /// Auto mode may be recommended.
    auto_offered: bool,
}

impl Planner {
    /// A planner over `tools` whose agents run on `host`; a refine recommends Auto only
    /// when `auto_offered`.
    pub fn new(
        tools: PlanningTools,
        catalog: Arc<ToolCatalog>,
        host: AgentHost,
        auto_offered: bool,
    ) -> Self {
        Self {
            tools,
            catalog,
            host,
            auto_offered,
        }
    }

    /// The main agent, defined by `main`, for the user turn `turn`. It acts with its own
    /// tools and one that asks the user to plan first; while the turn plans, it is offered
    /// the planning tools, `raise`, and one that hands the plan to the user, with the
    /// plan-mode note at the history's tail.
    pub fn user_turn_agent(&self, turn: &TurnContext, main: AgentDefinition) -> Agent {
        let mut acting = ToolRegistry::clone(&main.tools);
        acting.register(EnterPlanModeTool);
        let mut planning = ToolRegistry::clone(&self.tools.registry);
        planning.register(RaiseTool);
        planning.register(ExitPlanModeTool);
        let definition = AgentDefinition {
            tools: Arc::new(acting),
            planning_tools: Some(Arc::new(planning)),
            ..main
        };
        in_plan_mode(self.host.main(definition), USER_TURN_PLAN_ENDING, turn)
    }

    /// The main agent, defined by `main`, for the headless turn `turn`. It acts with its
    /// own tools and one that starts it planning unasked; while it plans, it is offered
    /// the planning tools, `raise`, and one that puts the plan to the user out loud.
    pub fn headless_turn_agent(&self, turn: &TurnContext, main: AgentDefinition) -> Agent {
        let mut acting = ToolRegistry::clone(&main.tools);
        acting.register(EnterSpokenPlanTool);
        let mut planning = ToolRegistry::clone(&self.tools.registry);
        planning.register(RaiseTool);
        planning.register(ProposeSpokenPlanTool {
            checks: self.tools.checks.clone(),
            catalog: Arc::clone(&self.catalog),
        });
        let definition = AgentDefinition {
            tools: Arc::new(acting),
            planning_tools: Some(Arc::new(planning)),
            ..main
        };
        in_plan_mode(self.host.main(definition), SPOKEN_PLAN_ENDING, turn)
    }

    /// An agent that explores a task prompt before it is rewritten: the planning tools
    /// under `system_prompt`, on a history of its own that shares the main slot.
    pub fn refining_agent(&self, system_prompt: String) -> LlmResult<Agent> {
        self.host.child(AgentDefinition::new(
            system_prompt,
            Arc::clone(&self.tools.registry),
            slot_on(MAIN_LANE, SlotHolder::TaskRefine),
        ))
    }

    /// Run a planning turn of `agent` on `ask`, streaming it on `tx`, then ask its history
    /// for the task prompt rewritten as a brief for an unattended run, with the plan of
    /// that brief, each action checked against the machine and `permissions`, and the mode
    /// its runs are best given.
    pub async fn refine(
        &self,
        agent: &Agent,
        ask: PlanAsk,
        permissions: WorkPermissions,
        request_id: String,
        tx: mpsc::Sender<LlmEvent>,
        cancel: CancellationToken,
    ) -> Result<Refinement, PlanError> {
        explore(agent, ask, request_id, tx, &cancel).await?;
        let backend = agent.history();
        let instruction = format!(
            "{REFINE_INSTRUCTION} {PLAN_LAYOUT} {ACTION_KINDS} A step that needs no approval \
             has no actions."
        );
        let draft: RefinementDraft = draft_of(
            backend.as_ref(),
            instruction,
            RefinementDraft::schema(),
            &cancel,
        )
        .await?;
        let (prompt, draft) = draft.into_parts();
        let prompt = TaskPrompt::try_from(prompt)?;
        let checks = self.tools.checks.for_task_run();
        let tools = self.catalog.snapshot();
        let auto_offered = self.auto_offered;
        let (plan, recommended) = on_blocking_pool(move || {
            let plan = draft.into_plan(&checks, &tools, &permissions);
            let allowed = &permissions.allowed;
            let recommended = recommended_mode(&plan, &checks, allowed, auto_offered);
            (plan, recommended)
        })
        .await;
        Ok(Refinement {
            prompt,
            plan,
            recommended,
        })
    }
}

impl PlanAsk {
    fn into_text(self) -> String {
        match self {
            Self::Work(text) => text,
            Self::Revise { shown, feedback } => {
                format!("You gave me this:\n\n{shown}\n\nRevise it with this feedback: {feedback}")
            }
        }
    }
}

/// `agent` with every step of its loop, while `turn` plans, ending with the plan-mode note
/// and `ending`.
fn in_plan_mode(agent: Agent, ending: &str, turn: &TurnContext) -> Agent {
    let history = Arc::clone(agent.history()) as Arc<dyn TurnBackend>;
    agent.driven_through(PlanModeBackend::new(history, ending, turn.clone()))
}

/// Run `agent`'s planning turn on `ask` in plan mode.
async fn explore(
    agent: &Agent,
    ask: PlanAsk,
    request_id: String,
    tx: mpsc::Sender<LlmEvent>,
    cancel: &CancellationToken,
) -> Result<(), PlanError> {
    let turn = TurnContext::answered_by(ConfirmRouter::for_planning(request_id));
    let outcome = in_plan_mode(agent.clone(), FINDINGS_ENDING, &turn)
        .run(ask.into_text(), &turn, tx, cancel.clone())
        .await;
    match outcome.end {
        AgentEnd::Answered | AgentEnd::ToolsWithdrawn | AgentEnd::Asked(_) => Ok(()),
        AgentEnd::Interrupted => Err(PlanError::Cancelled),
        AgentEnd::Failed(error) => Err(error.into()),
    }
}

/// Ask `backend` for its answer to `instruction`, held to `schema` by grammar.
async fn draft_of<T: DeserializeOwned>(
    backend: &dyn LlmBackend,
    instruction: String,
    schema: Map<String, Value>,
    cancel: &CancellationToken,
) -> Result<T, PlanError> {
    let reply = tokio::select! {
        biased;
        () = cancel.cancelled() => return Err(PlanError::Cancelled),
        reply = backend.complete_with_schema(instruction, schema) => reply?,
    };
    serde_json::from_str(&reply).map_err(PlanError::Unreadable)
}

/// A backend whose every step, while its turn plans, ends with the plan-mode note,
/// ahead of any one-shot note the agent loop adds.
#[derive(Debug)]
struct PlanModeBackend {
    inner: Arc<dyn TurnBackend>,
    turn: TurnContext,
    /// [`PLAN_MODE_RULES`] and how the turn should end.
    preamble: String,
    note: Mutex<Option<String>>,
}

impl PlanModeBackend {
    /// `inner` with the plan-mode rules and then `ending` at its tail while `turn` plans.
    fn new(inner: Arc<dyn TurnBackend>, ending: &str, turn: TurnContext) -> Arc<Self> {
        Arc::new(Self {
            inner,
            turn,
            preamble: format!("{PLAN_MODE_RULES} {ending}"),
            note: Mutex::new(None),
        })
    }
}

#[async_trait]
impl TurnBackend for PlanModeBackend {
    async fn push_user(&self, text: String, attachments: Vec<Attachment>) -> LlmResult<()> {
        self.inner.push_user(text, attachments).await
    }

    async fn push_tool_calls(&self, calls: Vec<ToolCall>) -> LlmResult<()> {
        self.inner.push_tool_calls(calls).await
    }

    async fn push_tool_results(&self, results: Vec<ToolResultPayload>) -> LlmResult<()> {
        self.inner.push_tool_results(results).await
    }

    async fn step(&self, tools: Vec<Value>, tx: mpsc::Sender<LlmEvent>) -> LlmResult<StepOutcome> {
        let extra = self.note.lock().take();
        let note = match (self.turn.planning(), extra) {
            (true, Some(extra)) => Some(format!("{}\n\n{extra}", self.preamble)),
            (true, None) => Some(self.preamble.clone()),
            (false, extra) => extra,
        };
        if let Some(note) = note {
            self.inner.set_transient_note(note).await?;
        }
        self.inner.step(tools, tx).await
    }

    async fn push_interrupted_reply(&self, reply: String) -> LlmResult<()> {
        self.note.lock().take();
        self.inner.push_interrupted_reply(reply).await
    }

    async fn set_transient_note(&self, text: String) -> LlmResult<()> {
        *self.note.lock() = Some(text);
        Ok(())
    }
}

/// A tool offered while planning, whose result tells the model when something it tried was
/// refused for needing approval.
#[derive(Debug)]
pub(crate) struct PlanModeTool<T> {
    inner: T,
}

impl<T: Tool> PlanModeTool<T> {
    pub(crate) fn new(inner: T) -> Self {
        Self { inner }
    }
}

#[async_trait]
impl<T: Tool> Tool for PlanModeTool<T> {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn description(&self) -> Cow<'_, str> {
        self.inner.description()
    }

    fn parameters_schema(&self) -> Value {
        self.inner.parameters_schema()
    }

    fn bounded_by_tool_deadline(&self) -> bool {
        self.inner.bounded_by_tool_deadline()
    }

    fn held_to_output_cap(&self) -> bool {
        self.inner.held_to_output_cap()
    }

    fn reads_host(&self, args: &Value) -> bool {
        self.inner.reads_host(args)
    }

    async fn invoke(&self, turn: &TurnContext, args: Value) -> Result<ToolOutput, ToolError> {
        let before = turn.refused_while_planning();
        let mut output = self.inner.invoke(turn, args).await?;
        if turn.refused_while_planning() > before {
            output.output.push_str(REFUSED_NOTE);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests;
