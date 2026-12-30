//! The task editor: a task's name, prompt, agent, permission mode, allowed hosts and
//! apps, announce flag, kept runs, triggers and enabled flag, saved through the daemon, which checks each
//! trigger as written.

use assistd_config::ListItem;
use assistd_ipc::{
    AppName, Handoff, HostName, KeptRuns, ModeRecommendation, PermissionMode, Plan, Request,
    RequestBody, TaskId, TaskName, TaskPrompt, TaskRequest, TaskSpec, TaskSpecError, TaskTrigger,
};
use chrono::{DateTime, Utc};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::prompt_box::{PromptBox, RunPermissions};
use super::trigger_form::{TriggerFields, TriggerForm, UpstreamChoice};
use super::{Outbox, PendingOp};
use crate::mention::mentioned_paths;
use crate::selection::{Selection, cycled};
use crate::settings::{Form, FormAction, ListAction, ListEditor};
use crate::text_editor::{EditAction, EditorShape, TextEditor};

/// One row of the editor, in display order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EditorRow {
    Name,
    Prompt,
    Agent,
    Mode,
    Hosts,
    Apps,
    Announce,
    KeptRuns,
    Enabled,
    Trigger(usize),
    AddTrigger,
}

/// What the daemon offers a task's runs.
#[derive(Debug, Clone, Default)]
pub(crate) struct RunOffers {
    /// Auto mode is allowed, so the mode row offers it.
    pub auto_mode: bool,
    /// The names of the sub-agents a task can be handed to, which the agent row offers.
    pub agents: Vec<String>,
}

/// What the daemon said of one trigger.
pub(crate) enum TriggerCheck {
    /// Waiting on the `TaskCheckTrigger` with this request id.
    Checking { request: String },
    /// Its next fire times; empty for a trigger with none.
    Fires(Vec<DateTime<Utc>>),
    /// Why a save would refuse it.
    Refused(String),
}

pub(crate) struct TriggerRow {
    pub trigger: TaskTrigger,
    pub check: TriggerCheck,
}

/// What the editor is doing with the keys.
pub(crate) enum EditorMode {
    Browse,
    Name(TextEditor),
    KeptRuns(TextEditor),
    Prompt(PromptBox),
    Hosts(ListEditor),
    Apps(ListEditor),
    Trigger(Box<TriggerForm>),
    /// Leaving with unsaved changes: asking whether to save or drop them.
    Unsaved,
    /// Leaving once the `TaskSave` with this request id is done.
    SavingToClose {
        request: String,
    },
    /// Asking whether to delete the saved task.
    ConfirmDelete,
    /// Asking whether to remove the trigger in this row of the triggers.
    ConfirmRemoveTrigger(usize),
}

/// Whether a list box stays open after a key.
enum ListBox {
    Open,
    Closed,
}

/// What an editor key asks of the panel.
pub(super) enum EditorAction {
    Stay,
    Close,
    Delete(TaskId),
}

/// A task as edited.
pub(crate) struct TaskEditor {
    task: Option<TaskId>,
    /// The task as last saved; `None` until a new task is first saved.
    stored: Option<TaskSpec>,
    name: String,
    prompt: String,
    /// The sub-agent every run's prompt is handed to; `None` leaves it with the main agent.
    agent: Option<String>,
    permission: PermissionMode,
    hosts: Vec<HostName>,
    /// The apps in whose windows runs work unasked.
    apps: Vec<AppName>,
    offers: RunOffers,
    announce: bool,
    /// `None` keeps the daemon's configured default.
    kept_runs: Option<KeptRuns>,
    enabled: bool,
    triggers: Vec<TriggerRow>,
    /// Index into [`rows`](Self::rows).
    selected: Selection,
    mode: EditorMode,
    /// Why the last save or step failed.
    error: Option<String>,
}

impl TaskEditor {
    /// An empty, disabled task in Manual mode with no agent, choosing among `offers`.
    pub(super) fn new_task(offers: RunOffers) -> Self {
        Self {
            task: None,
            stored: None,
            name: String::new(),
            prompt: String::new(),
            agent: None,
            permission: PermissionMode::Manual,
            hosts: Vec::new(),
            apps: Vec::new(),
            offers,
            announce: false,
            kept_runs: None,
            enabled: false,
            triggers: Vec::new(),
            selected: Selection::default(),
            mode: EditorMode::Browse,
            error: None,
        }
    }

    /// Saved task `task`, with each of its triggers sent to be checked.
    pub(super) fn existing(
        task: TaskId,
        spec: TaskSpec,
        offers: RunOffers,
        outbox: &mut Outbox,
    ) -> Self {
        let mut editor = Self {
            task: Some(task),
            ..Self::new_task(offers)
        };
        editor.load(spec, outbox);
        editor
    }

    pub(crate) fn task(&self) -> Option<TaskId> {
        self.task
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn prompt(&self) -> &str {
        &self.prompt
    }

    pub(crate) fn agent(&self) -> Option<&str> {
        self.agent.as_deref()
    }

    /// The agent row's sub-agent, shown the paths the prompt mentions as `@path`.
    fn handoff(&self) -> Option<Handoff> {
        self.agent.as_ref().map(|agent| Handoff {
            agent: agent.clone(),
            inputs: mentioned_paths(&self.prompt),
        })
    }

    pub(crate) fn permission(&self) -> PermissionMode {
        self.permission
    }

    pub(crate) fn hosts(&self) -> &[HostName] {
        &self.hosts
    }

    pub(crate) fn apps(&self) -> &[AppName] {
        &self.apps
    }

    pub(crate) fn announce(&self) -> bool {
        self.announce
    }

    pub(crate) fn kept_runs(&self) -> Option<KeptRuns> {
        self.kept_runs
    }

    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn triggers(&self) -> &[TriggerRow] {
        &self.triggers
    }

    pub(crate) fn mode(&self) -> &EditorMode {
        &self.mode
    }

    pub(crate) fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    pub(crate) fn selected_row(&self) -> EditorRow {
        self.rows()
            .get(self.selected.index())
            .copied()
            .unwrap_or(EditorRow::Name)
    }

    /// Every row in display order.
    pub(crate) fn rows(&self) -> Vec<EditorRow> {
        [
            EditorRow::Name,
            EditorRow::Prompt,
            EditorRow::Agent,
            EditorRow::Mode,
            EditorRow::Hosts,
            EditorRow::Apps,
            EditorRow::Announce,
            EditorRow::KeptRuns,
            EditorRow::Enabled,
        ]
        .into_iter()
        .chain((0..self.triggers.len()).map(EditorRow::Trigger))
        .chain([EditorRow::AddTrigger])
        .collect()
    }

    /// Whether any edited field differs from the saved task.
    pub(crate) fn is_modified(&self) -> bool {
        let triggers = self.triggers.iter().map(|row| &row.trigger);
        match &self.stored {
            Some(spec) => {
                self.name != spec.name.as_str()
                    || self.prompt != spec.prompt.as_str()
                    || self.handoff() != spec.handoff
                    || self.permission != spec.mode
                    || self.hosts != spec.allowed_hosts
                    || self.apps != spec.allowed_apps
                    || self.announce != spec.announce
                    || self.kept_runs != spec.kept_runs
                    || self.enabled != spec.enabled
                    || !triggers.eq(&spec.triggers)
            }
            None => {
                !self.name.is_empty()
                    || !self.prompt.is_empty()
                    || self.agent.is_some()
                    || self.permission != PermissionMode::Manual
                    || !self.hosts.is_empty()
                    || !self.apps.is_empty()
                    || self.announce
                    || self.kept_runs.is_some()
                    || !self.triggers.is_empty()
            }
        }
    }

    /// Take the daemon's copy of the task as saved by this editor, reloading every field.
    pub(super) fn adopt_saved(&mut self, task: TaskId, spec: TaskSpec, outbox: &mut Outbox) {
        self.task = Some(task);
        self.error = None;
        self.load(spec, outbox);
    }

    /// Take the daemon's copy after a change to its enabled flag, keeping unsaved edits.
    pub(super) fn refresh_stored(&mut self, spec: TaskSpec) {
        self.stored = Some(spec);
    }

    /// Show why a save failed, staying open if it was to close the editor.
    pub(super) fn set_error(&mut self, message: String) {
        self.leave_saving();
        self.error = Some(message);
    }

    /// Whether the editor closes once save `request` is done.
    pub(super) fn closes_after(&self, request: &str) -> bool {
        matches!(&self.mode, EditorMode::SavingToClose { request: pending } if pending == request)
    }

    fn leave_saving(&mut self) {
        if matches!(self.mode, EditorMode::SavingToClose { .. }) {
            self.mode = EditorMode::Browse;
        }
    }

    /// Record the daemon's answer to the trigger check sent as `request`.
    pub(super) fn record_check(&mut self, request: &str, check: TriggerCheck) {
        if let Some(row) = self.triggers.iter_mut().find(|row| {
            matches!(&row.check, TriggerCheck::Checking { request: pending } if pending == request)
        }) {
            row.check = check;
        }
    }

    fn prompt_box(&mut self) -> Option<&mut PromptBox> {
        match &mut self.mode {
            EditorMode::Prompt(prompt) => Some(prompt),
            _ => None,
        }
    }

    /// Whether the open prompt box waits on a refine.
    pub(super) fn refining(&self) -> bool {
        matches!(&self.mode, EditorMode::Prompt(prompt) if prompt.refining())
    }

    pub(super) fn advance_refine_dots(&mut self) {
        if let Some(prompt) = self.prompt_box() {
            prompt.advance_refine_dots();
        }
    }

    /// Stop the prompt box's refine in flight.
    pub(super) fn cancel_refine(&mut self, outbox: &mut Outbox) {
        if let Some(prompt) = self.prompt_box() {
            prompt.cancel_refine(outbox);
        }
    }

    /// Put the rewrite answering `request` in the prompt box, if it still waits on it.
    pub(super) fn on_refined(
        &mut self,
        request: &str,
        prompt: TaskPrompt,
        plan: &Plan,
        recommended: &ModeRecommendation,
    ) {
        if let Some(prompt_box) = self.prompt_box() {
            prompt_box.on_refined(request, prompt, plan, recommended);
        }
    }

    /// Show why refine `request` failed, if the prompt box still waits on it.
    pub(super) fn on_refine_failed(&mut self, request: &str, message: &str) {
        if self
            .prompt_box()
            .is_some_and(|prompt| prompt.on_refine_ended(request))
        {
            self.error = Some(format!("refine failed: {message}"));
        }
    }

    /// Stop waiting on a refine or save whose answer was lost with the connection.
    pub(super) fn on_connection_lost(&mut self) {
        self.leave_saving();
        if let Some(prompt) = self.prompt_box() {
            prompt.abandon_refine();
        }
    }

    /// Record the columns the open prompt box wraps at.
    pub(crate) fn set_prompt_width(&mut self, width: u16) {
        if let EditorMode::Prompt(editor) = &mut self.mode {
            editor.set_wrap_width(width);
        }
    }

    fn load(&mut self, spec: TaskSpec, outbox: &mut Outbox) {
        self.name = spec.name.as_str().to_string();
        self.prompt = spec.prompt.as_str().to_string();
        self.agent = spec.handoff.as_ref().map(|handoff| handoff.agent.clone());
        self.permission = spec.mode;
        self.hosts.clone_from(&spec.allowed_hosts);
        self.apps.clone_from(&spec.allowed_apps);
        self.announce = spec.announce;
        self.kept_runs = spec.kept_runs;
        self.enabled = spec.enabled;
        let task = self.task;
        self.triggers = spec
            .triggers
            .iter()
            .map(|trigger| checked_row(task, trigger.clone(), outbox))
            .collect();
        self.selected.clamp(self.rows().len());
        self.stored = Some(spec);
    }

    /// Route a key to the open field, form or prompt, else to the rows.
    pub(super) fn on_key(
        &mut self,
        ev: KeyEvent,
        upstreams: &[UpstreamChoice],
        outbox: &mut Outbox,
    ) -> EditorAction {
        match &mut self.mode {
            EditorMode::Browse => return self.on_browse_key(ev, upstreams, outbox),
            EditorMode::Name(editor) => match editor.on_key(ev) {
                EditAction::Apply => {
                    self.name = editor.text().trim().to_string();
                    self.mode = EditorMode::Browse;
                }
                EditAction::Cancel => self.mode = EditorMode::Browse,
                EditAction::Pending => {}
            },
            EditorMode::KeptRuns(editor) => match editor.on_key(ev) {
                EditAction::Apply => match parsed_kept_runs(editor.text()) {
                    Ok(kept_runs) => {
                        self.kept_runs = kept_runs;
                        self.error = None;
                        self.mode = EditorMode::Browse;
                    }
                    Err(reason) => self.error = Some(reason),
                },
                EditAction::Cancel => {
                    self.error = None;
                    self.mode = EditorMode::Browse;
                }
                EditAction::Pending => {}
            },
            EditorMode::Prompt(prompt) => {
                let permissions = RunPermissions {
                    mode: self.permission,
                    allowed_hosts: &self.hosts,
                    allowed_apps: &self.apps,
                };
                match prompt.on_key(ev, permissions, outbox) {
                    Ok(EditAction::Apply) => {
                        self.prompt = prompt.text().text().to_string();
                        self.mode = EditorMode::Browse;
                    }
                    Ok(EditAction::Cancel) => self.mode = EditorMode::Browse,
                    Ok(EditAction::Pending) => self.error = None,
                    Err(reason) => self.error = Some(reason),
                }
            }
            EditorMode::Hosts(list) => {
                let action = list.on_key(ev, &list_values(&self.hosts));
                let applied = apply_list_action(action, &mut self.hosts, list);
                self.finish_list_key(applied);
            }
            EditorMode::Apps(list) => {
                let action = list.on_key(ev, &list_values(&self.apps));
                let applied = apply_list_action(action, &mut self.apps, list);
                self.finish_list_key(applied);
            }
            EditorMode::Trigger(form) => match form.on_key(ev) {
                FormAction::Apply(trigger) => {
                    let replaces = form.fields().replaces;
                    self.error = None;
                    self.mode = EditorMode::Browse;
                    self.place_trigger(replaces, trigger, outbox);
                }
                FormAction::Cancel => {
                    self.error = None;
                    self.mode = EditorMode::Browse;
                }
                FormAction::Pending => self.error = None,
                FormAction::Refused(reason) => self.error = Some(reason),
            },
            EditorMode::Unsaved => return self.on_unsaved_key(ev, outbox),
            EditorMode::SavingToClose { .. } => {
                if ev.code == KeyCode::Esc {
                    self.mode = EditorMode::Browse;
                }
            }
            EditorMode::ConfirmDelete => {
                if let Some(confirmed) = confirmation(ev) {
                    self.mode = EditorMode::Browse;
                    if let Some(task) = self.task.filter(|_| confirmed) {
                        return EditorAction::Delete(task);
                    }
                }
            }
            EditorMode::ConfirmRemoveTrigger(index) => {
                let index = *index;
                if let Some(confirmed) = confirmation(ev) {
                    self.mode = EditorMode::Browse;
                    if confirmed {
                        self.triggers.remove(index);
                    }
                }
            }
        }
        EditorAction::Stay
    }

    /// Enter saves then closes, `d` closes without saving, Esc keeps editing.
    fn on_unsaved_key(&mut self, ev: KeyEvent, outbox: &mut Outbox) -> EditorAction {
        match ev.code {
            KeyCode::Enter => {
                self.mode = match self.save(outbox) {
                    Some(request) => EditorMode::SavingToClose { request },
                    None => EditorMode::Browse,
                };
            }
            KeyCode::Char('d') => return EditorAction::Close,
            KeyCode::Esc => self.mode = EditorMode::Browse,
            _ => {}
        }
        EditorAction::Stay
    }

    /// ↑/↓ move, Enter or Space opens the row, ←/→ change the agent or the mode, Delete or
    /// Backspace removes a trigger and Ctrl+D deletes the saved task, each after asking,
    /// Ctrl+S saves, and Esc leaves, asking first when something is unsaved.
    fn on_browse_key(
        &mut self,
        ev: KeyEvent,
        upstreams: &[UpstreamChoice],
        outbox: &mut Outbox,
    ) -> EditorAction {
        let control = ev.modifiers.contains(KeyModifiers::CONTROL);
        match ev.code {
            KeyCode::Char('s') if control => {
                self.save(outbox);
            }
            KeyCode::Char('d') if control && self.task.is_some() => {
                self.mode = EditorMode::ConfirmDelete;
            }
            KeyCode::Up => self.selected.previous(),
            KeyCode::Down => self.selected.next(self.rows().len()),
            KeyCode::Esc if self.is_modified() => self.mode = EditorMode::Unsaved,
            KeyCode::Esc => return EditorAction::Close,
            KeyCode::Left | KeyCode::Right if self.selected_row() == EditorRow::Agent => {
                self.cycle_agent(ev.code == KeyCode::Right);
            }
            KeyCode::Left | KeyCode::Right if self.selected_row() == EditorRow::Mode => {
                self.cycle_permission(ev.code == KeyCode::Right);
            }
            KeyCode::Enter | KeyCode::Char(' ') => return self.open_row(upstreams),
            KeyCode::Delete | KeyCode::Backspace => {
                if let EditorRow::Trigger(index) = self.selected_row() {
                    self.mode = EditorMode::ConfirmRemoveTrigger(index);
                }
            }
            _ => {}
        }
        EditorAction::Stay
    }

    /// Opens the selected row for editing; a trigger's form offers `upstreams` to wait on.
    fn open_row(&mut self, upstreams: &[UpstreamChoice]) -> EditorAction {
        match self.selected_row() {
            EditorRow::Name => {
                self.mode = EditorMode::Name(TextEditor::new(self.name.clone(), EditorShape::Line));
            }
            EditorRow::Prompt => {
                self.mode = EditorMode::Prompt(PromptBox::new(self.prompt.clone()));
            }
            EditorRow::Agent | EditorRow::Mode => {}
            EditorRow::Hosts => self.mode = EditorMode::Hosts(ListEditor::new(ListItem::Text)),
            EditorRow::Apps => self.mode = EditorMode::Apps(ListEditor::new(ListItem::Text)),
            EditorRow::Announce => self.announce = !self.announce,
            EditorRow::KeptRuns => {
                let shown = self.kept_runs.map(|count| count.to_string());
                self.mode = EditorMode::KeptRuns(TextEditor::new(
                    shown.unwrap_or_default(),
                    EditorShape::Line,
                ));
            }
            EditorRow::Enabled => self.enabled = !self.enabled,
            EditorRow::Trigger(index) => {
                let trigger = &self.triggers[index].trigger;
                let fields = TriggerFields::editing(index, trigger, upstreams.to_vec());
                self.mode = EditorMode::Trigger(Box::new(Form::new(fields)));
            }
            EditorRow::AddTrigger => {
                let fields = TriggerFields::new(upstreams.to_vec());
                self.mode = EditorMode::Trigger(Box::new(Form::new(fields)));
            }
        }
        EditorAction::Stay
    }

    /// Step to the next or previous of no agent and the sub-agents the daemon offers.
    fn cycle_agent(&mut self, forward: bool) {
        let offered = self.offers.agents.iter().map(|name| Some(name.as_str()));
        let choices: Vec<Option<&str>> = std::iter::once(None).chain(offered).collect();
        self.agent = cycled(&choices, self.agent.as_deref(), forward).map(str::to_owned);
    }

    /// Step to the next or previous mode the daemon allows.
    fn cycle_permission(&mut self, forward: bool) {
        let modes = [
            PermissionMode::Manual,
            PermissionMode::AcceptEdits,
            PermissionMode::Auto,
        ];
        let offered = if self.offers.auto_mode { 3 } else { 2 };
        self.permission = cycled(&modes[..offered], self.permission, forward);
    }

    /// The allowed hosts as the list box's entries.
    pub(crate) fn host_entries(&self) -> Vec<toml::Value> {
        list_values(&self.hosts)
    }

    /// The allowed apps as the list box's entries.
    pub(crate) fn app_entries(&self) -> Vec<toml::Value> {
        list_values(&self.apps)
    }

    /// Show why a list box refused a key, or close it when it is done.
    fn finish_list_key(&mut self, applied: Result<ListBox, String>) {
        self.error = match applied {
            Ok(ListBox::Open) => None,
            Ok(ListBox::Closed) => {
                self.mode = EditorMode::Browse;
                None
            }
            Err(reason) => Some(reason),
        };
    }

    /// Put `trigger` in row `replaces`, or after the others, and send it to be checked.
    fn place_trigger(
        &mut self,
        replaces: Option<usize>,
        trigger: TaskTrigger,
        outbox: &mut Outbox,
    ) {
        let row = checked_row(self.task, trigger, outbox);
        match replaces.and_then(|index| self.triggers.get_mut(index)) {
            Some(slot) => *slot = row,
            None => self.triggers.push(row),
        }
    }

    /// Send the edited task to be saved, returning the request id; `None`, with the error
    /// shown, when the fields make no task.
    fn save(&mut self, outbox: &mut Outbox) -> Option<String> {
        match self.draft_spec() {
            Ok(spec) => {
                self.error = None;
                let task = self.task;
                Some(outbox.send(PendingOp::Save, |id| {
                    Request::new(id, RequestBody::Task(TaskRequest::Save { task, spec }))
                }))
            }
            Err(message) => {
                self.error = Some(message);
                None
            }
        }
    }

    fn draft_spec(&self) -> Result<TaskSpec, String> {
        let name = TaskName::try_from(self.name.clone()).map_err(|e| e.to_string())?;
        let prompt = TaskPrompt::try_from(self.prompt.clone()).map_err(|e| e.to_string())?;
        Ok(TaskSpec {
            name,
            prompt,
            triggers: self
                .triggers
                .iter()
                .map(|row| row.trigger.clone())
                .collect(),
            enabled: self.enabled,
            mode: self.permission,
            allowed_hosts: self.hosts.clone(),
            allowed_apps: self.apps.clone(),
            announce: self.announce,
            kept_runs: self.kept_runs,
            handoff: self.handoff(),
        })
    }
}

/// The kept-runs count written as `text`; blank means the configured default.
fn parsed_kept_runs(text: &str) -> Result<Option<KeptRuns>, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let count: u32 = trimmed
        .parse()
        .map_err(|_| format!("{trimmed:?} is not a whole number"))?;
    KeptRuns::try_from(count)
        .map(Some)
        .map_err(|e| e.to_string())
}

/// `Some(true)` for Enter, `Some(false)` for Esc, and `None` for any other key.
pub(super) fn confirmation(ev: KeyEvent) -> Option<bool> {
    match ev.code {
        KeyCode::Enter => Some(true),
        KeyCode::Esc => Some(false),
        _ => None,
    }
}

fn list_values<T: ToString>(listed: &[T]) -> Vec<toml::Value> {
    listed
        .iter()
        .map(|entry| toml::Value::from(entry.to_string()))
        .collect()
}

/// Carry out `action` of the list box `list` on the names it edits; errors with why the
/// entry is refused.
fn apply_list_action<T>(
    action: ListAction,
    listed: &mut Vec<T>,
    list: &mut ListEditor,
) -> Result<ListBox, String>
where
    T: TryFrom<String, Error = TaskSpecError> + PartialEq + ToString,
{
    match action {
        ListAction::Pending => {}
        ListAction::Close => return Ok(ListBox::Closed),
        ListAction::Store { index, value } => {
            place_name(listed, index, &value)?;
            list.close_entry();
        }
        ListAction::Delete(index) => {
            listed.remove(index);
        }
        ListAction::Refused(reason) => return Err(reason),
    }
    Ok(ListBox::Open)
}

/// Put the name `value` holds at `index`, appending when `index` is the count; refuses a
/// value that is no such name or is listed elsewhere.
fn place_name<T>(listed: &mut Vec<T>, index: usize, value: &toml::Value) -> Result<(), String>
where
    T: TryFrom<String, Error = TaskSpecError> + PartialEq + ToString,
{
    let text = value.as_str().unwrap_or_default().to_string();
    let name = T::try_from(text).map_err(|e| e.to_string())?;
    let listed_elsewhere = listed
        .iter()
        .enumerate()
        .any(|(at, other)| at != index && *other == name);
    if listed_elsewhere {
        return Err(format!("{} is already allowed", name.to_string()));
    }
    match listed.get_mut(index) {
        Some(slot) => *slot = name,
        None => listed.push(name),
    }
    Ok(())
}

/// A row for `trigger` of task `task`, its check sent through `outbox`.
fn checked_row(task: Option<TaskId>, trigger: TaskTrigger, outbox: &mut Outbox) -> TriggerRow {
    let check = trigger.clone();
    let request = outbox.send(PendingOp::CheckTrigger, |id| {
        Request::new(
            id,
            RequestBody::Task(TaskRequest::CheckTrigger {
                task,
                trigger: check,
            }),
        )
    });
    TriggerRow {
        trigger,
        check: TriggerCheck::Checking { request },
    }
}
