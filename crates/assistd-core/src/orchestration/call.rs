//! A `relay` call as parsed: a plan of steps, each handed to a kind of sub-agent, a fork's
//! brief, a follow-up to a sub-agent the calling run kept, or the stored call to resume.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;

use assistd_config::{AgentSpec, AgentTool, FORK_AGENT_NAME};
use assistd_ipc::{HostName, RelayCallId, RelayStepPlan};
use assistd_tools::{FileScope, MountedInput, ToolError};

use super::PlanLimits;
use super::brief::{Brief, parse_inputs};
use super::map::Map;
use super::plan::{Assignment, Review};
use super::resume::{RESUME, Reused};
use crate::agent::kept;

/// Most levels of sub-agents below the main agent. An agent at the last is not offered
/// `relay`, which is all that ends a tree of agents that name themselves.
pub(crate) const MAX_RELAY_DEPTH: usize = 4;

/// The fields of a step that are text and that no step goes without.
const STEP_TEXT_FIELDS: [&str; 3] = ["agent", "description", "task"];

/// What a continuing call may not pass: the sub-agent is as its first relay made it.
const FIXED_BY_FIRST_RELAY: [&str; 5] = ["agent", "inputs", "sites", "steps", "over"];

/// What a `relay` call asks for.
#[derive(Debug)]
pub(crate) enum Request {
    Start(Call),
    /// Run what is left of the plan that the stored call with this id started.
    Resume(RelayCallId),
}

impl Request {
    /// Takes the stored call a lone `resume` names, else the call [`Call::parse`] reads.
    pub(super) fn parse(
        args: &Value,
        agents: &[Arc<AgentSpec>],
        scope: &FileScope,
        limits: PlanLimits,
    ) -> Result<Self, ToolError> {
        if has_field(args, RESUME) {
            return resumed_call(args)
                .map(Self::Resume)
                .map_err(ToolError::InvalidArgs);
        }
        Call::parse(args, agents, scope, limits).map(Self::Start)
    }
}

/// One validated `relay` call that starts agents.
#[derive(Debug)]
pub(crate) enum Call {
    Plan(Box<Plan>),
    /// A copy of the calling agent, started on this brief.
    Fork(Brief),
    /// The next message to a sub-agent the calling run kept.
    Continue(FollowUp),
}

impl Call {
    /// Takes a follow-up when the call names a sub-agent to `continue`, a fork's brief when
    /// a single task names the fork as its `agent`, else a plan within `limits`. Its
    /// paths resolve in `scope`, the calling agent's.
    pub(super) fn parse(
        args: &Value,
        agents: &[Arc<AgentSpec>],
        scope: &FileScope,
        limits: PlanLimits,
    ) -> Result<Self, ToolError> {
        if has_field(args, "continue") {
            return FollowUp::parse(args, scope)
                .map(Self::Continue)
                .map_err(ToolError::InvalidArgs);
        }
        let forks = args.get("agent").and_then(Value::as_str) == Some(FORK_AGENT_NAME);
        if forks && !has_field(args, "steps") {
            return fork_brief(args, scope)
                .map(Self::Fork)
                .map_err(ToolError::InvalidArgs);
        }
        let plan = Plan::parse(args, agents, scope, limits)?;
        Ok(Self::Plan(Box::new(plan)))
    }

    pub(super) fn has_images(&self) -> bool {
        match self {
            Self::Plan(plan) => plan.steps().any(|step| step.brief.has_images()),
            Self::Fork(brief) => brief.has_images(),
            Self::Continue(follow_up) => follow_up.has_images(),
        }
    }

    /// The files the call's images are read from, as the calling agent names them.
    pub(super) fn image_files(&self) -> Vec<PathBuf> {
        let briefs: Vec<&Brief> = match self {
            Self::Plan(plan) => plan.steps().map(|step| &step.brief).collect(),
            Self::Fork(brief) => vec![brief],
            Self::Continue(follow_up) => vec![&follow_up.brief],
        };
        briefs
            .into_iter()
            .flat_map(Brief::image_files)
            .map(Path::to_path_buf)
            .collect()
    }

    /// Whether the call's result can carry this machine's data: a step is handed files,
    /// is sent an image, or runs or is checked by an agent that `reaches_host_data`, as a
    /// fork may and a kept sub-agent that could. A step on the web alone cannot.
    pub(super) fn brings_host_data(&self, reaches_host_data: impl Fn(&AgentSpec) -> bool) -> bool {
        match self {
            Self::Plan(plan) => plan.steps().any(|step| {
                !step.inputs.is_empty()
                    || step.brief.has_images()
                    || step.map.as_ref().is_some_and(Map::hands_files)
                    || reaches_host_data(&step.spec)
                    || step.checked_by().is_some_and(&reaches_host_data)
            }),
            Self::Fork(_) => true,
            Self::Continue(follow_up) => {
                follow_up.has_images() || kept::brings_host_data(&follow_up.name)
            }
        }
    }
}

/// Steps, each a fresh sub-agent, or one per item of a map, started once the earlier
/// steps it names in `after` have reported and handed their reports. A step no later step
/// names is a sink, whose report the plan returns.
#[derive(Debug)]
pub(crate) struct Plan {
    pub(super) first: Step,
    pub(super) rest: Vec<Step>,
    /// The arguments the plan was read from, which its call is stored with.
    pub(super) arguments: Value,
    /// What the plan takes from the stored call it resumes; nothing for a new plan.
    pub(super) reused: Reused,
}

impl Plan {
    /// Takes either `steps` or a single step's `description`, `task`, `inputs` and `agent`.
    /// Refuses `over` or `join` beside `steps`: they belong to the step run over the list.
    pub(super) fn parse(
        args: &Value,
        agents: &[Arc<AgentSpec>],
        scope: &FileScope,
        limits: PlanLimits,
    ) -> Result<Self, ToolError> {
        let steps = match args.get("steps").filter(|steps| !steps.is_null()) {
            Some(_) if has_field(args, "task") => {
                return Err(ToolError::InvalidArgs(
                    "pass either `steps` or `task`, `inputs` and `agent`, not both".into(),
                ));
            }
            Some(_) if has_field(args, "over") || has_field(args, "join") => {
                return Err(ToolError::InvalidArgs(
                    "`over` and `join` are passed beside `steps`, where they do nothing. Use: \
                     put both inside the one step that is run on each item, next to its `task`"
                        .into(),
                ));
            }
            Some(steps) => parse_steps(steps, agents, scope, limits)?,
            None => {
                vec![Step::parse(args, agents, scope, 1, limits).map_err(ToolError::InvalidArgs)?]
            }
        };
        let mut steps = steps.into_iter();
        let first = steps
            .next()
            .ok_or_else(|| ToolError::InvalidArgs("`steps` must name at least one step".into()))?;
        Ok(Self {
            first,
            rest: steps.collect(),
            arguments: args.clone(),
            reused: Reused::default(),
        })
    }

    pub(super) fn steps(&self) -> impl Iterator<Item = &Step> {
        std::iter::once(&self.first).chain(&self.rest)
    }

    pub(super) fn into_steps(self) -> impl Iterator<Item = Step> {
        std::iter::once(self.first).chain(self.rest)
    }

    /// The number of each step a later step is handed the report of or takes its list
    /// from, with the most reports any step that names it is handed; every other step is
    /// a sink.
    pub(super) fn handed_beside(&self) -> HashMap<usize, usize> {
        let mut beside = HashMap::new();
        for step in self.steps() {
            for earlier in &step.after {
                let most: &mut usize = beside.entry(*earlier).or_default();
                *most = step.after.len().max(*most);
            }
            if let Some(listing) = step.listing_step() {
                beside.entry(listing).or_insert(1);
            }
        }
        beside
    }

    pub(super) fn agents(&self) -> String {
        self.steps()
            .map(|step| step.spec.name.as_str())
            .collect::<Vec<_>>()
            .join(">")
    }
}

/// One step of a plan: a sub-agent run, or as a map one per item of a list.
#[derive(Debug)]
pub(super) struct Step {
    pub(super) brief: Brief,
    pub(super) spec: Arc<AgentSpec>,
    /// Empty unless the sub-agent may read files.
    pub(super) inputs: Vec<MountedInput>,
    /// The task searches its inputs rather than reading them through, so
    /// their size is not checked.
    pub(super) search_only: bool,
    /// The web hosts the sub-agent is handed to read; empty unless it reaches the web.
    pub(super) sites: Vec<HostName>,
    /// The numbers, counted from 1, of the steps whose reports it is handed: ascending,
    /// none twice, and each lower than the step's own.
    pub(super) after: Vec<usize>,
    /// What the step is run across; `None` for a step run once.
    pub(super) map: Option<Map>,
    /// How the step's answer is checked before it ends; never set on a map.
    pub(super) review: Option<Review>,
}

impl Step {
    /// Step `number` of its plan, counted from 1, as `args` describe it. Refuses an `agent`
    /// not among `agents`, files for one that reads none, a path that is not absolute, a
    /// site it may not take, an `after` not earlier, and a map or review `limits` rule out.
    fn parse(
        args: &Value,
        agents: &[Arc<AgentSpec>],
        scope: &FileScope,
        number: usize,
        limits: PlanLimits,
    ) -> Result<Self, String> {
        every_step_field_written(args)?;
        let brief = Brief::parse(args, scope)?;
        let inputs = parse_inputs(args, scope)?;
        let after = parse_after(args, number)?;
        let map = Map::parse(args, scope, number, limits.max_map_items())?;
        let agent = args.get("agent").and_then(Value::as_str);
        if agent == Some(FORK_AGENT_NAME) {
            return Err(
                "a fork cannot be a step of a plan: it is one relay of its own, with `task` \
                 and no `steps`"
                    .into(),
            );
        }
        let spec = agents
            .iter()
            .find(|spec| agent == Some(spec.name.as_str()))
            .ok_or_else(|| {
                format!(
                    "`agent` must be one of {} (got {agent:?})",
                    quoted_names(agents, |_| true)
                )
            })?;
        if !spec.tools.reads_files() && !inputs.is_empty() {
            return Err(format!(
                "a \"{}\" relay gets no `inputs`: it is handed no files. Relay the files \
                 with {} instead.",
                spec.name.as_str(),
                quoted_names(agents, |spec| spec.tools.reads_files())
            ));
        }
        if !spec.tools.reads_files() && map.as_ref().is_some_and(Map::hands_files) {
            return Err(format!(
                "a \"{}\" relay is handed no files, so its `over` can list only lines of \
                 text. Map over files with {} instead.",
                spec.name.as_str(),
                quoted_names(agents, |spec| spec.tools.reads_files())
            ));
        }
        let search_only = args
            .get("search_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let step_sites = parse_sites(args)?;
        if !spec.tools.holds(AgentTool::Web) && !step_sites.is_empty() {
            return Err(format!(
                "a \"{}\" relay gets no `sites`: it has no network",
                spec.name.as_str()
            ));
        }
        let sites = handed_sites(spec, step_sites)?;
        let review = Review::parse(args, agents, &sites, limits.max_review_rounds())?;
        if review.is_some() && map.is_some() {
            return Err(
                "a step with `over` takes no `review`: its report is a join of many                  answers. Use: a later step that checks the report, or say in `join` what                  the joined answer must hold"
                    .into(),
            );
        }
        Ok(Self {
            brief,
            spec: Arc::clone(spec),
            inputs,
            search_only,
            sites,
            after,
            map,
            review,
        })
    }

    /// The review, when its checkers reach the web.
    fn checked_on_web(&self) -> Option<&Review> {
        self.review
            .as_ref()
            .filter(|review| review.spec().tools.holds(AgentTool::Web))
    }

    /// The sites handed to each kind of sub-agent of the step that reaches the web: the
    /// one that does its task, and the checkers of its answer.
    pub(super) fn web_sites(&self) -> impl Iterator<Item = &[HostName]> {
        let own = self.spec.tools.holds(AgentTool::Web);
        let checkers = self.checked_on_web().map(Review::sites);
        own.then_some(self.sites.as_slice())
            .into_iter()
            .chain(checkers)
    }

    /// What the calling agent wrote of the step that goes to a sub-agent on the web: the
    /// task, which a checker is shown too, and what such a checker checks for.
    pub(super) fn web_tasks(&self) -> impl Iterator<Item = &str> {
        let checkers = self.checked_on_web();
        let on_web = self.spec.tools.holds(AgentTool::Web) || checkers.is_some();
        on_web
            .then_some(self.brief.task.as_str())
            .into_iter()
            .chain(checkers.map(Review::check))
    }

    /// The definition the checkers of the step's answer are started from, when it has a
    /// review.
    pub(super) fn checked_by(&self) -> Option<&AgentSpec> {
        self.review.as_ref().map(|review| review.spec().as_ref())
    }

    pub(super) fn plan(&self) -> RelayStepPlan {
        let after = self
            .after
            .iter()
            .map(|earlier| u32::try_from(*earlier).unwrap_or(u32::MAX))
            .collect();
        RelayStepPlan {
            map: self.map.as_ref().map(Map::announced),
            ..self.brief.planned(self.spec.name.as_str(), after)
        }
    }

    /// The step whose file lists the items this step is run across, when one does.
    pub(super) fn listing_step(&self) -> Option<usize> {
        self.map.as_ref().and_then(Map::listing_step)
    }

    /// The numbers of the steps that must have reported before this one starts.
    pub(super) fn waits_on(&self) -> Vec<usize> {
        let listing = self.listing_step();
        let unnamed = listing.filter(|listing| !self.after.contains(listing));
        self.after.iter().copied().chain(unnamed).collect()
    }

    /// What the step's one sub-agent is started on, or each item's before its item, and
    /// the map that makes it several.
    pub(super) fn into_assignment(self) -> (Assignment, Option<Map>) {
        let assignment = Assignment {
            brief: self.brief,
            spec: self.spec,
            inputs: self.inputs,
            sites: self.sites,
            item: None,
            review: self.review,
        };
        (assignment, self.map)
    }
}

/// A `relay` call that continues the sub-agent kept as `name` with `brief`'s task.
#[derive(Debug)]
pub(crate) struct FollowUp {
    pub(super) name: String,
    pub(super) brief: Brief,
}

impl FollowUp {
    /// Refuses a `continue` that is not a name, and anything beside `description`, `task`
    /// and `attachments` passed with it, a `review` among them.
    fn parse(args: &Value, scope: &FileScope) -> Result<Self, String> {
        let name = args
            .get("continue")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or("`continue` must be the name a relay report gave its sub-agent")?;
        if let Some(field) = FIXED_BY_FIRST_RELAY
            .into_iter()
            .find(|field| hands_over(args, field))
        {
            return Err(format!(
                "a relay with `continue` takes no `{field}`: the sub-agent keeps what it was \
                 started with. Pass `description` and `task`, your next message to it"
            ));
        }
        if has_field(args, "review") {
            return Err(
                "a relay with `continue` takes no `review`: only a step of a new relay is                  checked. Read the follow-up's answer yourself, or relay the task again                  with a `review`"
                    .into(),
            );
        }
        Ok(Self {
            name: name.to_string(),
            brief: Brief::parse(args, scope)?,
        })
    }

    fn has_images(&self) -> bool {
        self.brief.has_images()
    }
}

fn parse_steps(
    steps: &Value,
    agents: &[Arc<AgentSpec>],
    scope: &FileScope,
    limits: PlanLimits,
) -> Result<Vec<Step>, ToolError> {
    let steps = steps
        .as_array()
        .ok_or_else(|| ToolError::InvalidArgs("`steps` must be an array of steps".into()))?;
    let max_steps = limits.max_steps();
    if steps.len() > max_steps {
        return Err(ToolError::InvalidArgs(format!(
            "a plan may have at most {max_steps} steps (got {}). Use: a step with `over` \
             for work that repeats across a list",
            steps.len()
        )));
    }
    let steps = steps
        .iter()
        .zip(1..)
        .map(|(step, number)| {
            Step::parse(step, agents, scope, number, limits)
                .map_err(|message| ToolError::InvalidArgs(format!("step {number}: {message}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    match list_left_by_no_one(&steps) {
        Some(refusal) => Err(ToolError::InvalidArgs(refusal)),
        None => Ok(steps),
    }
}

/// Why a step of `steps` cannot take its list from the step it names: that step's
/// sub-agent leaves no files.
fn list_left_by_no_one(steps: &[Step]) -> Option<String> {
    steps
        .iter()
        .zip(1..)
        .find_map(|(step, number): (_, usize)| {
            let listing = step.listing_step()?;
            let lister = &steps[listing - 1].spec;
            (!lister.tools.makes_files()).then(|| {
                format!(
                    "step {number}: `over` takes its list from step {listing}, but a \"{}\" \
                 sub-agent leaves no files. Use: a kind that can write the list for that step",
                    lister.name.as_str()
                )
            })
        })
}

/// Refuses a step that lacks a field every step takes, naming each one it lacks.
fn every_step_field_written(args: &Value) -> Result<(), String> {
    let left_out: Vec<String> = STEP_TEXT_FIELDS
        .iter()
        .filter(|field| {
            let written = args.get(**field).and_then(Value::as_str);
            written.is_none_or(|text| text.trim().is_empty())
        })
        .map(|field| format!("`{field}`"))
        .collect();
    if left_out.is_empty() {
        return Ok(());
    }
    Err(format!(
        "a task takes `agent`, `description` and `task` every time, whatever else it \
         carries: this one leaves out {}",
        left_out.join(" and ")
    ))
}

/// The steps whose reports step `number` is handed: those its `after` lists, in step
/// order, or the step before it when it has no `after`. Refuses an entry that is not the
/// number of an earlier step.
fn parse_after(args: &Value, number: usize) -> Result<Vec<usize>, String> {
    let Some(after) = args.get("after").filter(|after| !after.is_null()) else {
        let previous = (1..number).next_back();
        return Ok(previous.into_iter().collect());
    };
    let mut earlier = after
        .as_array()
        .ok_or("`after` must be an array of step numbers")?
        .iter()
        .map(|named| {
            named
                .as_u64()
                .and_then(|named| usize::try_from(named).ok())
                .filter(|named| (1..number).contains(named))
                .ok_or_else(|| not_an_earlier_step(named, number))
        })
        .collect::<Result<Vec<_>, _>>()?;
    earlier.sort_unstable();
    earlier.dedup();
    Ok(earlier)
}

/// Why step `number` cannot be handed the report of what its `after` gives as `named`.
fn not_an_earlier_step(named: &Value, number: usize) -> String {
    let earlier = match number {
        1 => "it is the first step, so its `after` can only be []".to_string(),
        2 => "it can name only step 1".to_string(),
        _ => format!("it can name only steps 1 to {}", number - 1),
    };
    format!(
        "`after` holds {named}, but a step is handed only the reports of steps before it, \
         numbered from 1: {earlier}"
    )
}

/// Whether `args` gives `field` a value.
fn has_field(args: &Value, field: &str) -> bool {
    args.get(field).is_some_and(|value| !value.is_null())
}

/// The stored call `args` names to resume. Errors when `resume` is not a call's number,
/// or is passed beside anything else.
fn resumed_call(args: &Value) -> Result<RelayCallId, String> {
    let alone = args.as_object().is_some_and(|fields| {
        fields
            .iter()
            .all(|(field, value)| field == RESUME || value.is_null())
    });
    if !alone {
        return Err(format!(
            "`{RESUME}` is passed alone: the plan runs as its call stored it. Use: a new \
             call with its own steps for any other work"
        ));
    }
    args[RESUME]
        .as_i64()
        .filter(|id| *id > 0)
        .map(RelayCallId)
        .ok_or_else(|| format!("`{RESUME}` must be the number a relay result gave its call"))
}

/// Whether `args` gives `field` a value other than an empty list.
fn hands_over(args: &Value, field: &str) -> bool {
    has_field(args, field)
        && args[field]
            .as_array()
            .is_none_or(|handed| !handed.is_empty())
}

/// The brief of a call that forks, which hands over nothing a fork does not hold already,
/// is run once and is not checked.
fn fork_brief(args: &Value, scope: &FileScope) -> Result<Brief, String> {
    if has_field(args, "over") {
        return Err("a fork is run once: it takes no `over`".into());
    }
    if has_field(args, "review") {
        return Err(
            "a fork takes no `review`: it is not kept to revise its answer. Use: a              sub-agent of one of the other kinds for work that should be checked"
                .into(),
        );
    }
    let handed_over = ["inputs", "sites"].into_iter().find(|field| {
        args.get(field)
            .and_then(Value::as_array)
            .is_some_and(|handed| !handed.is_empty())
    });
    if let Some(field) = handed_over {
        return Err(format!(
            "a fork gets no `{field}`: it reaches what you reach. Say in `task` where to look"
        ));
    }
    Brief::parse(args, scope)
}

/// The `sites` of a step's `args` as host names; none when it has no `sites`.
fn parse_sites(args: &Value) -> Result<Vec<HostName>, String> {
    let Some(sites) = args.get("sites") else {
        return Ok(Vec::new());
    };
    sites
        .as_array()
        .ok_or("`sites` must be an array of host names")?
        .iter()
        .map(|site| {
            site.as_str()
                .map(|site| site.trim().to_ascii_lowercase())
                .and_then(|site| HostName::try_from(site).ok())
                .ok_or_else(|| format!("`sites` holds {site}, which is not a host name"))
        })
        .collect()
}

/// The sites a sub-agent started from `spec` is handed: its definition's, then those of
/// `named` it does not list.
pub(super) fn handed_sites(
    spec: &AgentSpec,
    named: Vec<HostName>,
) -> Result<Vec<HostName>, String> {
    let mut sites = spec
        .sites
        .iter()
        .map(|site| HostName::try_from(site.clone()).map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    for site in named {
        if !sites.contains(&site) {
            sites.push(site);
        }
    }
    Ok(sites)
}

/// The quoted names of those of `agents` that `wanted` accepts, as a list for the model to
/// read.
pub(super) fn quoted_names(
    agents: &[Arc<AgentSpec>],
    wanted: impl Fn(&AgentSpec) -> bool,
) -> String {
    agents
        .iter()
        .filter(|spec| wanted(spec))
        .map(|spec| format!("\"{}\"", spec.name.as_str()))
        .collect::<Vec<_>>()
        .join(", ")
}
