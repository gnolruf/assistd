//! What is checked before a call starts an agent: that the model sees the images it
//! carries, that the user agrees to the sensitive files it hands over, that a plan's
//! inputs can be handed over and fit a sub-agent, and that its web steps may go to the web.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use assistd_ipc::HostName;
use assistd_tools::policy::{PathGuards, on_blocking_pool, spoken_list, spoken_path};
use assistd_tools::{
    Approval, ConfirmSource, ConfirmationRequest, FileScope, MountedInput, Quarantine, Risk,
    Summary, ToolError, TurnContext, Unattended,
};

use super::call::{Call, Plan, Step};
use super::map::{Written, check_items};
use super::sizing::{self, Measured};
use super::{CallEnd, Orchestrator, WEB_RELAY_DECLINED};
use crate::relay::RELAY;

/// Why a relay to the web asks once the calling turn's history has read this machine.
const WEB_AFTER_HOST_READ: &str = "sends this task to a sub-agent on the web after files or \
     other data on this machine were read, which the task could carry";

/// The result of a web relay on a headless turn that would ask about more sites than a turn
/// with no plan may.
const WEB_RELAY_NEEDS_PLAN: &str = "[error] relay: a voice turn asks about a single web \
     site on its own and about more only in a plan. Use: enter_plan_mode, then `web search` for the \
     sites worth reading, list each one in the plan, and relay with those `sites` once the \
     user agrees";

/// The result of a web relay on a planned headless turn that hands a step no sites.
const WEB_RELAY_NEEDS_SITES: &str = "[error] relay: after a plan every step on the web \
     needs `sites`, the hosts from the plan it should read. Use: the sites the user agreed to";

/// The result of a relay that carries images while the model sees none.
const IMAGES_UNSEEN: &str = "[error] relay: the model loaded now cannot see images, so \
     `attachments` cannot be passed on. Try: describing the images in `task` instead";

/// Sub-agent context budgets of text a file step's inputs may hold before
/// the step is refused, unless it only searches them.
const REFUSAL_BUDGETS: u64 = 2;

/// Share of a sub-agent's context budget, in percent, a relay is sized to,
/// leaving the rest for its reasoning and report.
const TARGET_PERCENT: u64 = 50;

/// How much text the inputs of one sub-agent may hold, in tokens: `limit` before they are
/// refused, and the `target` a refusal says to split them to.
#[derive(Debug, Clone, Copy)]
pub(super) struct InputFit {
    limit: u64,
    target: u64,
}

/// What one file step of a plan hands its sub-agents: its inputs, and the list it is run
/// across when the call writes one.
struct HandedFiles {
    /// The step's number, counted from 1.
    step: usize,
    search_only: bool,
    inputs: Vec<MountedInput>,
    written: Option<Written>,
}

impl HandedFiles {
    /// What each file step of `plan` hands its sub-agents.
    fn of_plan(plan: &Plan) -> Vec<Self> {
        plan.steps()
            .zip(1..)
            .filter(|(step, _)| step.spec.tools.reads_files())
            .map(|(step, number)| Self {
                step: number,
                search_only: step.search_only,
                inputs: step.inputs.clone(),
                written: step.map.as_ref().and_then(|map| map.written().cloned()),
            })
            .collect()
    }

    /// Every file and directory the step names on this machine: its inputs, and the files
    /// of a list it writes, of at most `max_items`. Reads directories for a glob.
    fn host_paths(&self, max_items: usize) -> Result<Vec<PathBuf>, String> {
        let inputs = self.inputs.iter().map(|input| input.source.clone());
        let Some(written) = &self.written else {
            return Ok(inputs.collect());
        };
        let items = written.items(&FileScope::Host, max_items)?;
        let listed = items.into_iter().filter_map(|item| item.input);
        Ok(inputs.chain(listed).collect())
    }

    /// Refuse inputs that cannot be handed over as `scope` opens them or hold more than
    /// `fit` allows, and a written list that comes to no item, to more than `max_items`,
    /// or to an item that cannot be handed over or is too large beside the inputs.
    fn check(&self, scope: &FileScope, fit: InputFit, max_items: usize) -> Result<(), String> {
        check_handed(&self.inputs, self.search_only, scope, fit)?;
        let Some(written) = &self.written else {
            return Ok(());
        };
        let items = written.items(scope, max_items)?;
        check_items(&items, &self.inputs, self.search_only, scope, fit)
    }
}

/// A file or directory a call names on this machine that asks before it is handed over.
#[derive(Debug)]
struct SensitiveFile {
    path: PathBuf,
    /// What the path guards say of a read of it, for the prompt.
    why: String,
}

impl Orchestrator {
    /// How `call` ends when it may not start: it carries images the model cannot see, the
    /// user declined handing over a sensitive file it names, or it is a plan `turn` may not
    /// send to the web or the user declined to; `None` when it may. Errors when a plan's
    /// inputs cannot be handed over or hold too much, or a step's images cannot be loaded.
    pub(crate) async fn check(
        &self,
        call: &Call,
        turn: &TurnContext,
    ) -> Result<Option<CallEnd>, ToolError> {
        if call.has_images() && !self.policy.vision.supported() {
            return Ok(Some(CallEnd::refused(IMAGES_UNSEEN)));
        }
        if let Some(declined) = self.sensitive_files_declined(call, turn).await? {
            return Ok(Some(declined));
        }
        let Call::Plan(plan) = call else {
            return Ok(None);
        };
        self.check_inputs(plan, turn).await?;
        check_images(plan, turn).await?;
        if let Some(refusal) = self.unplanned_web(plan, turn) {
            return Ok(Some(CallEnd::refused(refusal)));
        }
        let web_tasks: Vec<&str> = plan.steps().flat_map(Step::web_tasks).collect();
        let declined = !self.web_tasks_confirmed(&web_tasks, turn).await;
        Ok(declined.then(|| CallEnd::refused(WEB_RELAY_DECLINED)))
    }

    /// The tokens of text a relay's inputs are sized to.
    pub(crate) fn input_target_tokens(&self) -> u64 {
        self.subagent_context_tokens() * TARGET_PERCENT / 100
    }

    /// The tokens of text a file step's inputs may hold before the step is refused.
    pub(crate) fn input_limit_tokens(&self) -> u64 {
        self.subagent_context_tokens() * REFUSAL_BUDGETS
    }

    /// Whether `web_tasks`, the tasks of the steps on the web, may be sent there: there is
    /// none, `turn`'s history has not read this machine, or the user, asked as the calling
    /// agent, approves them as shown.
    pub(super) async fn web_tasks_confirmed(&self, web_tasks: &[&str], turn: &TurnContext) -> bool {
        if web_tasks.is_empty() || !turn.has_read_host() {
            return true;
        }
        let request = ConfirmationRequest {
            tool: RELAY.to_string(),
            script: web_tasks.join("\n\n"),
            matched_pattern: WEB_AFTER_HOST_READ.to_string(),
            summary: Summary::of("sending a task to a sub-agent on the web").because(
                "Files or other data on this machine were read first, and the task could carry \
                 them.",
            ),
            always_allow: Vec::new(),
            risk: Risk::Elevated,
            unattended: Unattended::Never,
            source: ConfirmSource::Main,
        };
        self.gate().confirm(turn, request).await != Approval::Deny
    }

    /// How `call` ends when the user declines handing over an input, list file or image file
    /// the path guards call sensitive; `None` when none is, the user agrees, or the caller is
    /// in a quarantine and hands on what it was handed. Errors when a list cannot be expanded.
    async fn sensitive_files_declined(
        &self,
        call: &Call,
        turn: &TurnContext,
    ) -> Result<Option<CallEnd>, ToolError> {
        if turn.quarantine().is_some() {
            return Ok(None);
        }
        let handed = match call {
            Call::Plan(plan) => HandedFiles::of_plan(plan),
            Call::Fork(_) | Call::Continue(_) => Vec::new(),
        };
        let images = call.image_files();
        if handed.is_empty() && images.is_empty() {
            return Ok(None);
        }
        let sandbox = Arc::clone(&self.policy.sandbox);
        let max_items = self.limits().max_map_items();
        let sensitive = on_blocking_pool(move || {
            let named = host_paths(&handed, images, max_items)?;
            Ok(sensitive_among(&sandbox.path_guards(), named))
        })
        .await
        .map_err(ToolError::InvalidArgs)?;
        let Some(first) = sensitive.first() else {
            return Ok(None);
        };
        let request = hand_over_request(&sensitive, &first.why);
        let declined = self.gate().confirm(turn, request).await == Approval::Deny;
        Ok(declined.then(|| CallEnd::refused(hand_over_declined(&first.why))))
    }

    /// How much text one sub-agent's inputs may hold.
    pub(super) fn input_fit(&self) -> InputFit {
        InputFit {
            limit: self.input_limit_tokens(),
            target: self.input_target_tokens(),
        }
    }

    /// Refuse a plan with a file step whose inputs, or the items of a list it writes,
    /// `turn`'s agent cannot hand over, or that hold more than one sub-agent could get
    /// through, before any step starts.
    async fn check_inputs(&self, plan: &Plan, turn: &TurnContext) -> Result<(), ToolError> {
        let reads = HandedFiles::of_plan(plan);
        let (fit, max_items) = (self.input_fit(), self.limits().max_map_items());
        let scope = turn.file_scope();
        on_blocking_pool(move || {
            reads.iter().try_for_each(|handed| {
                handed
                    .check(&scope, fit, max_items)
                    .map_err(|reason| format!("step {}: {reason}", handed.step))
            })
        })
        .await
        .map_err(ToolError::InvalidArgs)
    }

    /// Why `plan` may not go to the web on the headless turn `turn`. With no plan agreed, it
    /// hands over more unapproved sites than the turn may still ask about; with one, a web step
    /// or checker is handed no sites, or one neither planned nor approved for good.
    fn unplanned_web(&self, plan: &Plan, turn: &TurnContext) -> Option<String> {
        let granted = turn.granted_hosts()?;
        let mut handed_sites = plan.steps().flat_map(Step::web_sites).peekable();
        handed_sites.peek()?;
        let sites_left = turn.unplanned_sites_left();
        let mut unagreed = Vec::new();
        for sites in handed_sites {
            if sites.is_empty() && sites_left.is_none() {
                return Some(WEB_RELAY_NEEDS_SITES.to_string());
            }
            unagreed.extend(sites.iter().map(HostName::as_str).filter(|site| {
                !self.policy.hosts.contains(site)
                    && !granted.iter().any(|host| host.eq_ignore_ascii_case(site))
            }));
        }
        if let Some(left) = sites_left {
            return (left == 0 || unagreed.len() > left).then(|| WEB_RELAY_NEEDS_PLAN.to_string());
        }
        (!unagreed.is_empty()).then(|| {
            format!(
                "[error] relay: the user did not agree to these sites: {}. Use: only sites \
                 from the plan; the sub-agent asks the user itself if it needs another",
                unagreed.join(", ")
            )
        })
    }
}

/// Every path `handed` and `images` name on this machine, the files of a written list of at
/// most `max_items` among them. Errors name the step whose list cannot be expanded. Reads
/// directories, so call it on the blocking pool.
fn host_paths(
    handed: &[HandedFiles],
    images: Vec<PathBuf>,
    max_items: usize,
) -> Result<Vec<PathBuf>, String> {
    let mut named = images;
    for files in handed {
        let paths = files
            .host_paths(max_items)
            .map_err(|reason| format!("step {}: {reason}", files.step))?;
        named.extend(paths);
    }
    Ok(named)
}

/// Each of `named`, once, that `guards` call sensitive to read, a directory with all below
/// it. Blocks on the filesystem.
fn sensitive_among(guards: &PathGuards, named: Vec<PathBuf>) -> Vec<SensitiveFile> {
    let mut checked = HashSet::new();
    named
        .into_iter()
        .filter(|path| checked.insert(path.clone()))
        .filter_map(|path| {
            let why = guards.sensitive_tree_read(&path)?;
            Some(SensitiveFile { path, why })
        })
        .collect()
}

/// The prompt for handing `sensitive` to sub-agents, the first of which asks because of
/// `why`; no mode answers it for the user.
fn hand_over_request(sensitive: &[SensitiveFile], why: &str) -> ConfirmationRequest {
    let paths = || sensitive.iter().map(|file| file.path.as_path());
    let shown: Vec<String> = paths().map(|path| path.display().to_string()).collect();
    let spoken = spoken_list(paths().map(spoken_path));
    ConfirmationRequest {
        tool: RELAY.to_string(),
        script: shown.join("\n"),
        matched_pattern: why.to_string(),
        summary: Summary::of(format!("handing {spoken} to a sub-agent"))
            .because(format!("It {why}.")),
        always_allow: Vec::new(),
        risk: Risk::Elevated,
        unattended: Unattended::Never,
        source: ConfirmSource::Main,
    }
}

/// The result of a relay the user declined to let hand over a file that asks because of
/// `why`.
fn hand_over_declined(why: &str) -> String {
    format!("[error] relay: cancelled by user. It {why}. Try: the task without that path")
}

/// Refuse `inputs` that cannot be handed over as `scope` opens them, or that hold more
/// than `fit` lets one sub-agent read through unless the task is `search_only`. Touches
/// the filesystem, so call it on the blocking pool.
pub(super) fn check_handed(
    inputs: &[MountedInput],
    search_only: bool,
    scope: &FileScope,
    fit: InputFit,
) -> Result<(), String> {
    let opened = Quarantine::open_inputs(inputs, scope).map_err(|error| error.to_string())?;
    if search_only {
        return Ok(());
    }
    let measured: Vec<Measured> = inputs
        .iter()
        .zip(&opened)
        .map(|(input, opened)| Measured::held(input, opened))
        .collect();
    sizing::check_inputs(&measured, fit.limit, fit.target)
}

/// Refuse a plan with a step whose images cannot be loaded, before any step starts.
async fn check_images(plan: &Plan, turn: &TurnContext) -> Result<(), ToolError> {
    for (step, number) in plan.steps().zip(1..) {
        step.brief
            .load_images(turn)
            .await
            .map_err(|reason| ToolError::InvalidArgs(format!("step {number}: {reason}")))?;
    }
    Ok(())
}
