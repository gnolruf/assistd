//! Wire types for saved tasks: a prompt run unattended when one of its
//! triggers fires, and the state of each of its runs.

use std::borrow::Cow;
use std::fmt;
use std::path::PathBuf;

use chrono::{DateTime, NaiveDateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use assistd_utils::net::normalized_host_name;
use assistd_utils::text::{collapse_whitespace, is_bidi_control, is_line_separator};

use crate::{ConfirmSource, ConfirmTerm, Handoff, PermissionMode, Question, QuestionAnswer};

/// Longest task name accepted, in characters.
pub const MAX_TASK_NAME_CHARS: usize = 80;

/// Longest app name accepted, in characters.
pub const MAX_APP_NAME_CHARS: usize = 80;

/// Largest task prompt accepted, in bytes.
pub const MAX_TASK_PROMPT_BYTES: usize = 16 * 1024;

/// Least time between two fires of one task's event triggers when none is given, in seconds.
pub const DEFAULT_EVENT_COOLDOWN_SECS: u32 = 60;

/// How long a burst of path changes is gathered into one fire when not given, in seconds.
pub const DEFAULT_PATH_DEBOUNCE_SECS: u32 = 2;

/// Most runs a `TaskRuns` lists.
pub const MAX_LISTED_RUNS: u32 = 50;

/// Most finished runs a task may keep.
pub const MAX_KEPT_RUNS: u32 = 10_000;

/// A saved task's row id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TaskId(pub i64);

impl fmt::Display for TaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A task run's row id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TaskRunId(pub i64);

impl fmt::Display for TaskRunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Why part of a [`TaskSpec`] was refused.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum TaskSpecError {
    #[error("task name is empty")]
    EmptyName,

    #[error("task name is longer than {MAX_TASK_NAME_CHARS} characters")]
    NameTooLong,

    #[error("task name holds a line break, a control character or a text-direction control")]
    NameNotOneLine,

    #[error("task prompt is empty")]
    EmptyPrompt,

    #[error("task prompt is {0} bytes; the limit is {MAX_TASK_PROMPT_BYTES}")]
    PromptTooLarge(usize),

    #[error("{0:?} is not a host name")]
    NotAHost(String),

    #[error("{0:?} is not an app name")]
    NotAnApp(String),

    #[error("a task keeps 1 to {MAX_KEPT_RUNS} finished runs, not {0}")]
    KeptRunsOutOfRange(u32),
}

/// A task's display name: non-empty, at most [`MAX_TASK_NAME_CHARS`] characters, words one
/// space apart, no character that breaks the line, reorders it or is a control character.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct TaskName(String);

impl TaskName {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for TaskName {
    type Error = TaskSpecError;

    fn try_from(name: String) -> Result<Self, Self::Error> {
        if name.trim().contains(disrupts_line) {
            return Err(TaskSpecError::NameNotOneLine);
        }
        let name = collapse_whitespace(&name);
        if name.is_empty() {
            return Err(TaskSpecError::EmptyName);
        }
        if name.chars().count() > MAX_TASK_NAME_CHARS {
            return Err(TaskSpecError::NameTooLong);
        }
        Ok(Self(name))
    }
}

impl From<TaskName> for String {
    fn from(name: TaskName) -> Self {
        name.0
    }
}

impl fmt::Display for TaskName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&self.0)
    }
}

/// The text a task sends the model: not blank, at most [`MAX_TASK_PROMPT_BYTES`] bytes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct TaskPrompt(String);

impl TaskPrompt {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for TaskPrompt {
    type Error = TaskSpecError;

    fn try_from(prompt: String) -> Result<Self, Self::Error> {
        if prompt.trim().is_empty() {
            return Err(TaskSpecError::EmptyPrompt);
        }
        if prompt.len() > MAX_TASK_PROMPT_BYTES {
            return Err(TaskSpecError::PromptTooLarge(prompt.len()));
        }
        Ok(Self(prompt))
    }
}

impl From<TaskPrompt> for String {
    fn from(prompt: TaskPrompt) -> Self {
        prompt.0
    }
}

/// A web host named exactly: lowercase ASCII letters, digits, `-` and `.`, in labels of 1
/// to 63 bytes that neither start nor end with `-`, at most 253 in all.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct HostName(String);

impl HostName {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for HostName {
    type Error = TaskSpecError;

    /// Trims and lowercases `host` before checking it.
    fn try_from(host: String) -> Result<Self, Self::Error> {
        normalized_host_name(&host)
            .map(Self)
            .ok_or(TaskSpecError::NotAHost(host))
    }
}

impl From<HostName> for String {
    fn from(host: HostName) -> Self {
        host.0
    }
}

impl fmt::Display for HostName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&self.0)
    }
}

/// An app as `ui windows` names it, in lowercase: non-empty, at most [`MAX_APP_NAME_CHARS`]
/// characters, words one space apart, no character that breaks the line, reorders it or is
/// a control character.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct AppName(String);

impl AppName {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for AppName {
    type Error = TaskSpecError;

    /// Lowercases `app` and puts its words one space apart before checking its length.
    fn try_from(app: String) -> Result<Self, Self::Error> {
        let name = collapse_whitespace(&app).to_lowercase();
        if name.is_empty()
            || name.chars().count() > MAX_APP_NAME_CHARS
            || app.trim().contains(disrupts_line)
        {
            return Err(TaskSpecError::NotAnApp(app));
        }
        Ok(Self(name))
    }
}

impl From<AppName> for String {
    fn from(app: AppName) -> Self {
        app.0
    }
}

impl fmt::Display for AppName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&self.0)
    }
}

/// Something a task lets its runs do without asking, whatever their mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskAllowance {
    /// Fetch from `host` over the web.
    WebHost { host: HostName },
    /// Read and act in the windows of `app`.
    AppWindows { app: AppName },
}

impl TaskAllowance {
    pub fn for_each_of(hosts: &[HostName], apps: &[AppName]) -> Vec<Self> {
        let hosts = hosts.iter().cloned().map(|host| Self::WebHost { host });
        let apps = apps.iter().cloned().map(|app| Self::AppWindows { app });
        hosts.chain(apps).collect()
    }

    /// The allowance that lets `action` run unasked; `None` when a task can hold none for it.
    pub fn covering(action: &PlannedAction) -> Option<Self> {
        match action {
            PlannedAction::WebHost { host } => Self::web_host(host),
            PlannedAction::AppWindows { app } => Self::app_windows(app),
            PlannedAction::Program { .. }
            | PlannedAction::McpTool { .. }
            | PlannedAction::App { .. }
            | PlannedAction::Write { .. } => None,
        }
    }

    /// Fetches from `host`; `None` when it is no host name.
    pub fn web_host(host: &str) -> Option<Self> {
        let host = HostName::try_from(host.to_string()).ok()?;
        Some(Self::WebHost { host })
    }

    /// Work in the windows of `app`; `None` when it is no app name.
    pub fn app_windows(app: &str) -> Option<Self> {
        let app = AppName::try_from(app.to_string()).ok()?;
        Some(Self::AppWindows { app })
    }
}

impl fmt::Display for TaskAllowance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WebHost { host } => host.fmt(f),
            Self::AppWindows { app } => app.fmt(f),
        }
    }
}

/// How many finished runs a task keeps, `1..=`[`MAX_KEPT_RUNS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub struct KeptRuns(u32);

impl KeptRuns {
    pub fn get(self) -> u32 {
        self.0
    }
}

impl TryFrom<u32> for KeptRuns {
    type Error = TaskSpecError;

    fn try_from(count: u32) -> Result<Self, Self::Error> {
        if !(1..=MAX_KEPT_RUNS).contains(&count) {
            return Err(TaskSpecError::KeptRunsOutOfRange(count));
        }
        Ok(Self(count))
    }
}

impl From<KeptRuns> for u32 {
    fn from(count: KeptRuns) -> Self {
        count.0
    }
}

impl fmt::Display for KeptRuns {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A saved task: its prompt, what starts it, and how its runs' prompts are answered.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskSpec {
    pub name: TaskName,
    pub prompt: TaskPrompt,
    #[serde(default)]
    pub triggers: Vec<TaskTrigger>,
    pub enabled: bool,
    /// Which of a run's prompts are approved without asking, as in the chat.
    #[serde(default)]
    pub mode: PermissionMode,
    /// Hosts a run's `web` fetches from without asking, on top of the approved hosts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_hosts: Vec<HostName>,
    /// Apps in whose windows a run's `ui` reads and acts without asking; an app approved for
    /// good is not among them unless listed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_apps: Vec<AppName>,
    /// Speak a successful run's final reply and show it as a notification, as a chat reply is.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub announce: bool,
    /// Finished runs kept, with their transcripts; `None` keeps the configured default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept_runs: Option<KeptRuns>,
    /// The sub-agent every run starts on the prompt before the model's first step; refused
    /// at save when the daemon offers no such sub-agent or it is handed files it does not read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handoff: Option<Handoff>,
}

impl TaskSpec {
    /// What a run may do without asking, whatever the task's mode.
    pub fn allowances(&self) -> Vec<TaskAllowance> {
        TaskAllowance::for_each_of(&self.allowed_hosts, &self.allowed_apps)
    }

    /// Add `allowance` to the task's lists; `false` when it was there already.
    pub fn allow(&mut self, allowance: TaskAllowance) -> bool {
        if self.allowances().contains(&allowance) {
            return false;
        }
        match allowance {
            TaskAllowance::WebHost { host } => self.allowed_hosts.push(host),
            TaskAllowance::AppWindows { app } => self.allowed_apps.push(app),
        }
        true
    }
}

/// A condition that starts a run of its task.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskTrigger {
    /// Started on request.
    Manual,
    /// Fires once at local wall-clock time `at`; a time a DST gap skips is read at the
    /// offset in force before the gap.
    At { at: NaiveDateTime },
    /// Recurs at every local time matching the five-field cron expression `cron`.
    Schedule {
        cron: String,
        #[serde(default)]
        missed: MissedFire,
    },
    /// Fires when `event` happens, at most once per `cooldown_secs` seconds for its task.
    Event {
        event: TaskEvent,
        #[serde(default = "default_cooldown_secs")]
        cooldown_secs: u32,
    },
}

/// Something that happened which an [`TaskTrigger::Event`] fires on.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskEvent {
    /// The daemon started and its model first became ready.
    DaemonStarted,
    /// logind's `LockedHint` on the user's graphical session turned false.
    SessionUnlocked,
    /// A file was created, modified or moved in at or under `path`, which must exist and
    /// is tilde-expanded at save; a burst within `debounce_secs` seconds fires once.
    PathChanged {
        path: PathBuf,
        #[serde(default = "default_debounce_secs")]
        debounce_secs: u32,
    },
    /// A run of task `task` finished with `outcome`; a chain that loops is refused at save.
    TaskFinished {
        task: TaskId,
        #[serde(default)]
        outcome: FinishOutcome,
    },
}

/// Which endings of the upstream run fire a [`TaskEvent::TaskFinished`]; a cancelled run
/// fires none.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishOutcome {
    Succeeded,
    Failed,
    #[default]
    Either,
}

/// What a schedule does about fire times that passed while the daemon was down
/// or the machine was suspended.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MissedFire {
    /// Fire once on return, however many fire times passed.
    #[default]
    RunOnce,
    Skip,
}

/// Something a plan step expects to do that may need the user's approval.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlannedAction {
    /// Run `program`, limited to `subcommand` when set.
    Program {
        program: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        subcommand: Option<String>,
    },
    /// Reach exactly `host` over the web.
    WebHost { host: String },
    /// Call the MCP tool with this full name while its definition hashes to `definition`;
    /// `None` covers no call.
    McpTool {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        definition: Option<DefinitionHash>,
    },
    /// Launch the app with this desktop entry id.
    App { desktop_entry: String },
    /// Read and act in the windows of the app `ui windows` lists under this name.
    AppWindows { app: String },
    /// Write files under the directory `under`.
    Write { under: PathBuf },
}

/// SHA-256 of what an MCP server declares a tool to be, in lowercase hex.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DefinitionHash(pub String);

/// A plan's id, fresh for every plan the planner makes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PlanId(pub String);

impl fmt::Display for PlanId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&self.0)
    }
}

/// How the agent means to do a piece of work, and what it expects to need approved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plan {
    pub id: PlanId,
    pub summary: String,
    pub steps: Vec<PlanStep>,
}

/// One step of a [`Plan`] and what it expects to need approved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanStep {
    pub description: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<AnticipatedAction>,
}

/// An action a plan expects to need approved, and whether it will be asked about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnticipatedAction {
    pub action: PlannedAction,
    /// Why the daemon expects the action to fail, such as a program missing from `PATH`;
    /// `None` when it passed every check.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub problem: Option<String>,
    #[serde(default)]
    pub outlook: ActionOutlook,
}

/// Whether the work's permission mode and approvals let an [`AnticipatedAction`] run without
/// asking, as far as the daemon can tell before it runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionOutlook {
    /// An approval or the mode covers it.
    Unasked,
    /// Auto mode's safety judge decides when it runs.
    JudgeDecides,
    #[default]
    Asks,
}

/// The least permissive mode under which a plan's runs stop to ask the fewest times, and the
/// actions that decide it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModeRecommendation {
    pub mode: PermissionMode,
    /// Actions Manual would ask about that `mode` runs unasked or leaves to the safety judge.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covers: Vec<PlannedAction>,
    /// Actions that would still stop a run to ask under `mode`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub still_asks: Vec<PlannedAction>,
}

/// Where a task run has got; only a finished run carries an outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum TaskRunState {
    Queued,
    Running,
    Suspended {
        reason: SuspendReason,
    },
    /// Paused on a confirmation or question nobody was there to answer.
    NeedsInput,
    Succeeded,
    Failed {
        reason: String,
    },
    Cancelled,
}

/// One run of a task as its run history lists it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskRunRecord {
    pub run: TaskRunId,
    /// What started it.
    pub trigger: TaskTrigger,
    pub state: TaskRunState,
    pub queued_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_at: Option<DateTime<Utc>>,
    /// The final reply; set only on a run that succeeded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply: Option<String>,
    /// The transcript session the run holds, set once it started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

/// What a run that needs input waits on the user for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PausedPrompt {
    /// Answered with [`crate::TaskRequest::Confirm`].
    Confirmation(Box<PausedConfirmation>),
    /// Answered with [`crate::TaskRequest::Answer`].
    Questions {
        raise_id: String,
        questions: Vec<Question>,
    },
}

impl PausedPrompt {
    /// The id its answer names, which no other prompt has.
    pub fn id(&self) -> &str {
        match self {
            Self::Confirmation(confirmation) => &confirmation.confirm_id,
            Self::Questions { raise_id, .. } => raise_id,
        }
    }

    /// Why confirmation is needed, or the first question asked and how many follow it, for
    /// display.
    pub fn reason(&self) -> Cow<'_, str> {
        match self {
            Self::Confirmation(confirmation) => confirmation.matched_pattern.as_str().into(),
            Self::Questions { questions, .. } => match questions.as_slice() {
                [] => "".into(),
                [only] => only.text.as_str().into(),
                [first, rest @ ..] => format!("{} (+{} more)", first.text, rest.len()).into(),
            },
        }
    }
}

/// A command a paused run may not run until the user allows it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PausedConfirmation {
    pub confirm_id: String,
    pub tool: String,
    /// What a yes agrees to besides the script.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub terms: Vec<ConfirmTerm>,
    pub script: String,
    /// Why confirmation is needed, for display.
    pub matched_pattern: String,
    /// What an "always" answer lets the task's runs do from then on; `None` when the prompt
    /// offers no such answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowance: Option<TaskAllowance>,
    /// Which agent of the run asked.
    #[serde(default, skip_serializing_if = "ConfirmSource::is_main")]
    pub source: ConfirmSource,
}

/// The task run a transcript session holds, as listed beside the session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskRunSummary {
    pub task: TaskId,
    pub run: TaskRunId,
    pub task_name: TaskName,
    pub state: TaskRunState,
}

/// Why a task run is suspended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SuspendReason {
    /// The user's interaction holds the model.
    UserInteraction,
    /// Another process needs the GPU.
    GpuBusy,
}

/// A change to the task queue, sent as [`crate::TaskRequest::Queue`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskQueueOp {
    /// Place waiting run `run` at index `to` among the waiting runs, 0 starting next;
    /// an index past the end places it last.
    Move { run: TaskRunId, to: u32 },
    /// Drop waiting run `run`, or stop it if it is running.
    Cancel { run: TaskRunId },
    /// Drop the user turn queued by the query with request id `id`, which then ends
    /// with `Done`.
    CancelTurn { id: String },
    /// Start no more runs until [`TaskQueueOp::Resume`]; running ones carry on.
    Pause,
    /// Start runs again, ending the user's interaction if it holds the queue.
    Resume,
}

/// The task queue: its unfinished runs and waiting user turns, what holds each model
/// lane, and whether it is paused or held for the user's interaction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskQueueSnapshot {
    /// Running runs in the order they started, then waiting items in the order they start.
    pub items: Vec<QueueItem>,
    /// One entry per lane the model can decode at once; lane 0 is the main backend's.
    pub lanes: Vec<LaneHolder>,
    pub paused: bool,
    /// Set while the user's interaction keeps runs from the only lane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<InteractionHold>,
}

/// One unfinished item in a [`TaskQueueSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QueueItem {
    Run {
        run: TaskRunId,
        task: TaskId,
        task_name: TaskName,
        state: TaskRunState,
        /// What it waits on the user for; set exactly while `state` is
        /// [`TaskRunState::NeedsInput`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prompt: Option<PausedPrompt>,
        /// When it first took a model lane; `None` while it has never run.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        started_at: Option<DateTime<Utc>>,
    },
    /// A user message waiting its turn behind the queue, by its query's request id.
    UserTurn { id: String, preview: String },
}

/// The user's interaction holding the task queue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InteractionHold {
    /// When the queue resumes unless another user turn arrives; `None` while a turn is
    /// in flight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resumes_at: Option<DateTime<Utc>>,
}

/// What holds one model lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "holder", rename_all = "snake_case")]
pub enum LaneHolder {
    /// The main backend, whether or not a turn is running on it.
    Main,
    Task {
        run: TaskRunId,
    },
    /// A sub-agent of a turn that holds another lane.
    SubAgent,
    Idle,
}

/// A [`crate::RequestBody::Task`] request, tagged by `"action"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum TaskRequest {
    /// List every saved task by name with its next fire time. Emits an `UndecodableTask`
    /// for each one the daemon cannot decode, then `Task`s, then `Done`.
    List,
    /// Create a task, or replace task `task`. Errors when the name is taken, or `spec.mode` is
    /// Auto and the daemon does not allow it. Emits the saved `Task`, then `Done`.
    Save {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        task: Option<TaskId>,
        spec: TaskSpec,
    },
    /// Remove a task and its run history. Emits `Done`.
    Delete { task: TaskId },
    /// Turn a task's triggers on or off. Emits the updated `Task`, then `Done`.
    SetEnabled { task: TaskId, enabled: bool },
    /// Queue a run of `task` on a backend of its own. Emits `TaskRunQueued`, then `Done`,
    /// without waiting for the run.
    Run { task: TaskId },
    /// Cancel run `run`, dropping its turn; errors when it is not queued or running.
    /// Emits `Done`.
    Cancel { run: TaskRunId },
    /// Change the task queue; errors when `op` names a run that is not queued, or moves a
    /// running one. Emits `Done`; the new queue is broadcast as `TaskQueue`.
    Queue { op: TaskQueueOp },
    /// List task `task`'s runs, newest first, at most [`MAX_LISTED_RUNS`]. Emits
    /// `TaskRunRecord`s, then `Done`; errors when there is no such task.
    Runs { task: TaskId },
    /// Answer the `ConfirmRequest` `confirm_id` paused task run `run` waits on, for this once.
    /// Errors when the run is not waiting on it. Emits `Done`.
    Confirm {
        run: TaskRunId,
        confirm_id: String,
        allow: bool,
        /// With `allow`, also add the prompt's [`PausedConfirmation::allowance`] to the task,
        /// emitting the updated `Task` before `Done`; errors when it has none.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        always: bool,
        /// Words for the agent whose command this is, shown in the command's result. A
        /// message that is not blank denies the command whatever `allow` says.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message: Option<String>,
    },
    /// Answer the questions `raise_id` paused task run `run` waits on, with one answer per
    /// question in their order. Errors when the run is not waiting on them. Emits `Done`.
    Answer {
        run: TaskRunId,
        raise_id: String,
        answers: Vec<QuestionAnswer>,
    },
    /// Explore task prompt `prompt` on a backend of its own and rewrite it as a brief for
    /// an unattended run under `mode`, `allowed_hosts` and `allowed_apps`, or with `feedback`
    /// revise the last rewrite of it; a new refine ends the previous one. Emits `TaskRefined`, then
    /// `Done`. Saves nothing. Errors when `mode` is Auto and the daemon does not allow it, or
    /// `feedback` is given and the last refine was not of `prompt`.
    Refine {
        prompt: TaskPrompt,
        #[serde(default)]
        mode: PermissionMode,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        allowed_hosts: Vec<HostName>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        allowed_apps: Vec<AppName>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        feedback: Option<String>,
    },
    /// Check `trigger` as `Save` would for task `task`, or for a new task when `None`.
    /// Emits `TriggerFires`, then `Done`; errors with why a save would refuse it.
    CheckTrigger {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        task: Option<TaskId>,
        trigger: TaskTrigger,
    },
}

fn default_cooldown_secs() -> u32 {
    DEFAULT_EVENT_COOLDOWN_SECS
}

fn default_debounce_secs() -> u32 {
    DEFAULT_PATH_DEBOUNCE_SECS
}

fn disrupts_line(c: char) -> bool {
    c.is_control() || is_line_separator(c) || is_bidi_control(c)
}
