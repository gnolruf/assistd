//! A `relay` call as parsed: a plan of steps, each handed to a kind of sub-agent, a fork's
//! brief, or a follow-up to a sub-agent the calling run kept.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;

use assistd_config::{AgentSpec, AgentTool, FORK_AGENT_NAME};
use assistd_ipc::{HostName, RelayStepPlan};
use assistd_tools::{FileScope, MountedInput, ToolError};

use super::brief::{Brief, parse_inputs};
use crate::agent::kept;

/// Most steps one `relay` call may run.
pub(crate) const MAX_PLAN_STEPS: usize = 16;

/// What a continuing call may not pass: the sub-agent is as its first relay made it.
const FIXED_BY_FIRST_RELAY: [&str; 4] = ["agent", "inputs", "sites", "steps"];

/// One validated `relay` call.
#[derive(Debug)]
pub(crate) enum Call {
    Plan(Plan),
    /// A copy of the calling agent, started on this brief.
    Fork(Brief),
    /// The next message to a sub-agent the calling run kept.
    Continue(FollowUp),
}

impl Call {
    /// Takes a follow-up when the call names a sub-agent to `continue`, a fork's brief when
    /// a single task names the fork as its `agent`, else a plan. The paths it names are
    /// read as `scope`, the calling agent's, reads them.
    pub(super) fn parse(
        args: &Value,
        agents: &[Arc<AgentSpec>],
        scope: &FileScope,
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
        Plan::parse(args, agents, scope).map(Self::Plan)
    }

    pub(super) fn has_images(&self) -> bool {
        match self {
            Self::Plan(plan) => plan.steps().any(|step| step.brief.has_images()),
            Self::Fork(brief) => brief.has_images(),
            Self::Continue(follow_up) => follow_up.has_images(),
        }
    }

    /// Whether the call's result can carry this machine's data: a step reaches it or is
    /// sent an image, as a fork may and a kept sub-agent that could. A step on the web
    /// alone reports what the web returned.
    pub(crate) fn brings_host_data(&self) -> bool {
        match self {
            Self::Plan(plan) => plan
                .steps()
                .any(|step| step.reaches_host_data() || step.brief.has_images()),
            Self::Fork(_) => true,
            Self::Continue(follow_up) => {
                follow_up.has_images() || kept::brings_host_data(&follow_up.name)
            }
        }
    }
}

/// Steps, each a fresh sub-agent started once the earlier steps it names in `after` have
/// reported and handed their reports. A step no later step names is a sink, whose report
/// the plan returns.
#[derive(Debug)]
pub(crate) struct Plan {
    pub(super) first: Step,
    pub(super) rest: Vec<Step>,
}

impl Plan {
    /// Takes either `steps` or a single step's `description`, `task`, `inputs` and `agent`.
    fn parse(
        args: &Value,
        agents: &[Arc<AgentSpec>],
        scope: &FileScope,
    ) -> Result<Self, ToolError> {
        let steps = match args.get("steps").filter(|steps| !steps.is_null()) {
            Some(_) if has_field(args, "task") => {
                return Err(ToolError::InvalidArgs(
                    "pass either `steps` or `task`, `inputs` and `agent`, not both".into(),
                ));
            }
            Some(steps) => parse_steps(steps, agents, scope)?,
            None => vec![Step::parse(args, agents, scope, 1).map_err(ToolError::InvalidArgs)?],
        };
        let mut steps = steps.into_iter();
        let first = steps
            .next()
            .ok_or_else(|| ToolError::InvalidArgs("`steps` must name at least one step".into()))?;
        Ok(Self {
            first,
            rest: steps.collect(),
        })
    }

    pub(super) fn steps(&self) -> impl Iterator<Item = &Step> {
        std::iter::once(&self.first).chain(&self.rest)
    }

    pub(super) fn into_steps(self) -> impl Iterator<Item = Step> {
        std::iter::once(self.first).chain(self.rest)
    }

    /// The number of each step whose report a later step is handed, with the most
    /// reports any step that names it is handed; every other step is a sink.
    pub(super) fn handed_beside(&self) -> HashMap<usize, usize> {
        let mut beside = HashMap::new();
        for step in self.steps() {
            for earlier in &step.after {
                let most: &mut usize = beside.entry(*earlier).or_default();
                *most = step.after.len().max(*most);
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

/// One sub-agent run within a plan.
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
}

impl Step {
    /// Whether the sub-agent is shown anything of this machine's: inputs, the index, or
    /// the tools of an MCP server.
    fn reaches_host_data(&self) -> bool {
        !self.inputs.is_empty()
            || self.spec.tools.searches_index()
            || !self.spec.mcp_servers.is_empty()
    }

    /// The step `args` describes as step `number` of its plan, counted from 1. Refuses an
    /// `agent` that is not one of `agents`, inputs for one that may read no files, inputs
    /// that are not absolute after `~` expansion in `scope`, sites that are not host names
    /// or are handed to one off the web, and an `after` that names a step that is not
    /// earlier.
    fn parse(
        args: &Value,
        agents: &[Arc<AgentSpec>],
        scope: &FileScope,
        number: usize,
    ) -> Result<Self, String> {
        let brief = Brief::parse(args, scope)?;
        let inputs = parse_inputs(args, scope)?;
        let after = parse_after(args, number)?;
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
        let mut sites = spec
            .sites
            .iter()
            .map(|site| HostName::try_from(site.clone()).map_err(|error| error.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        for site in step_sites {
            if !sites.contains(&site) {
                sites.push(site);
            }
        }
        Ok(Self {
            brief,
            spec: Arc::clone(spec),
            inputs,
            search_only,
            sites,
            after,
        })
    }

    pub(super) fn plan(&self) -> RelayStepPlan {
        let after = self
            .after
            .iter()
            .map(|earlier| u32::try_from(*earlier).unwrap_or(u32::MAX))
            .collect();
        self.brief.planned(self.spec.name.as_str(), after)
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
    /// and `attachments` passed with it.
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
) -> Result<Vec<Step>, ToolError> {
    let steps = steps
        .as_array()
        .ok_or_else(|| ToolError::InvalidArgs("`steps` must be an array of steps".into()))?;
    if steps.len() > MAX_PLAN_STEPS {
        return Err(ToolError::InvalidArgs(format!(
            "a plan may have at most {MAX_PLAN_STEPS} steps (got {})",
            steps.len()
        )));
    }
    steps
        .iter()
        .zip(1..)
        .map(|(step, number)| {
            Step::parse(step, agents, scope, number)
                .map_err(|message| ToolError::InvalidArgs(format!("step {number}: {message}")))
        })
        .collect()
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

/// Whether `args` gives `field` a value other than an empty list.
fn hands_over(args: &Value, field: &str) -> bool {
    has_field(args, field)
        && args[field]
            .as_array()
            .is_none_or(|handed| !handed.is_empty())
}

/// The brief of a call that forks, which hands over nothing a fork does not hold already.
fn fork_brief(args: &Value, scope: &FileScope) -> Result<Brief, String> {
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

/// The quoted names of those of `agents` that `wanted` accepts, as a list for the model to
/// read.
fn quoted_names(agents: &[Arc<AgentSpec>], wanted: impl Fn(&AgentSpec) -> bool) -> String {
    agents
        .iter()
        .filter(|spec| wanted(spec))
        .map(|spec| format!("\"{}\"", spec.name.as_str()))
        .collect::<Vec<_>>()
        .join(", ")
}
