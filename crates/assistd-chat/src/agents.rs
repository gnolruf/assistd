//! The `/agents` panel: the sub-agents a daemon started now would offer, and the form that
//! writes the user's own to the agent files.

use std::fs;
use std::mem;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use assistd_config::{
    AgentCatalog, AgentFileError, AgentOrigin, AgentSpec, ConfigDocument, ConfigError,
};
use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use self::form::AgentFields;
use super::selection::Selection;
use super::settings::{
    Feedback, Form, FormAction, FormFields, ServerEntry, ServerList, ServerListAction,
    ServerListState, server_name,
};

mod form;

pub(crate) use form::{AgentDraft, AgentField, AgentForm};

const RESTART_NOTE: &str = "restart the daemon (systemctl --user restart assistd) to apply";
/// The config key of the MCP server tables.
const SERVERS_KEY: &str = "mcp.servers";

/// What a row of the list holds.
pub(crate) enum AgentRow<'a> {
    Agent(&'a AgentSpec),
    Refused(&'a AgentFileError),
    /// The row that adds an agent.
    Add,
}

impl AgentRow<'_> {
    /// The agent file behind the row, which a built-in agent and the add row have none of.
    pub(crate) fn file(&self) -> Option<&Path> {
        match self {
            Self::Agent(AgentSpec {
                origin: AgentOrigin::File(path),
                ..
            }) => Some(path),
            Self::Refused(refused) => Some(&refused.path),
            Self::Agent(_) | Self::Add => None,
        }
    }
}

/// What the panel is doing with the selected row.
pub(crate) enum AgentsState {
    Browse,
    /// Changing its agent, or adding one when the add row is selected.
    Form(Box<AgentForm>),
    /// Choosing the MCP servers the agent in `form` may call, out of the config's.
    Servers {
        form: Box<AgentForm>,
        list: ServerList,
    },
    /// Leaving the form with unsaved changes: waiting for save, discard or keep editing.
    Unsaved(Box<AgentForm>),
    /// Waiting for y or n before deleting its file.
    ConfirmDelete,
}

/// The agents list over the agent files beside a config file.
pub(crate) struct AgentsPanel {
    /// The config the files are checked against, saved at each change to its MCP servers.
    document: ConfigDocument,
    dir: PathBuf,
    catalog: AgentCatalog,
    /// Ctrl+O: whether the list starts with the built-in agents, which no form changes.
    built_ins_listed: bool,
    /// Index into the listed agents, then the catalog's refused files, then the add row.
    selected: Selection,
    state: AgentsState,
    feedback: Option<Feedback>,
}

impl AgentsPanel {
    /// The agents of the directory beside the config at `config_path`. Errors when that
    /// config cannot be read or parsed.
    pub(crate) fn open(config_path: &Path) -> Result<Self, ConfigError> {
        let document = ConfigDocument::open(config_path)?;
        let dir = AgentCatalog::dir_beside(config_path);
        let catalog = AgentCatalog::load(&dir, document.config());
        Ok(Self {
            document,
            dir,
            catalog,
            built_ins_listed: false,
            selected: Selection::default(),
            state: AgentsState::Browse,
            feedback: None,
        })
    }

    pub(crate) fn catalog(&self) -> &AgentCatalog {
        &self.catalog
    }

    pub(crate) fn built_ins_listed(&self) -> bool {
        self.built_ins_listed
    }

    /// The agents the list holds: the user's own, after the built-in ones while those are
    /// listed.
    pub(crate) fn listed_agents(&self) -> &[AgentSpec] {
        let hidden = if self.built_ins_listed {
            0
        } else {
            self.built_in_count()
        };
        &self.catalog.agents[hidden..]
    }

    fn built_in_count(&self) -> usize {
        self.catalog
            .agents
            .partition_point(|agent| agent.origin == AgentOrigin::BuiltIn)
    }

    /// The directory the agent files are kept in.
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn selected(&self) -> usize {
        self.selected.index()
    }

    pub(crate) fn state(&self) -> &AgentsState {
        &self.state
    }

    /// The agent form on screen, which the server list hides while it is open.
    pub(crate) fn form_mut(&mut self) -> Option<&mut AgentForm> {
        match &mut self.state {
            AgentsState::Form(form) | AgentsState::Unsaved(form) => Some(form),
            AgentsState::Browse | AgentsState::Servers { .. } | AgentsState::ConfirmDelete => None,
        }
    }

    /// The `[[mcp.servers]]` entries in effect.
    pub(crate) fn servers(&self) -> &[toml::Value] {
        self.document
            .file_value(SERVERS_KEY)
            .or_else(|| self.document.default_value(SERVERS_KEY))
            .and_then(toml::Value::as_array)
            .map_or(&[], Vec::as_slice)
    }

    pub(crate) fn feedback(&self) -> Option<&Feedback> {
        self.feedback.as_ref()
    }

    pub(crate) fn selected_row(&self) -> AgentRow<'_> {
        let agents = self.listed_agents();
        let index = self.selected.index();
        let refused = index.checked_sub(agents.len());
        match (agents.get(index), refused) {
            (Some(agent), _) => AgentRow::Agent(agent),
            (None, Some(index)) => self
                .catalog
                .refused
                .get(index)
                .map_or(AgentRow::Add, AgentRow::Refused),
            (None, None) => AgentRow::Add,
        }
    }

    fn add_row(&self) -> usize {
        self.listed_agents().len() + self.catalog.refused.len()
    }

    /// Breaks when the panel closes.
    pub(crate) fn on_key(&mut self, ev: KeyEvent) -> ControlFlow<()> {
        if !matches!(ev.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
            return ControlFlow::Continue(());
        }
        match &mut self.state {
            AgentsState::Browse => return self.on_browse_key(ev),
            AgentsState::ConfirmDelete => self.on_confirm_delete_key(ev),
            AgentsState::Unsaved(_) => self.on_unsaved_key(ev),
            AgentsState::Servers { .. } => self.on_servers_key(ev),
            AgentsState::Form(form) if saves(form, ev) => self.save_form(),
            AgentsState::Form(form) if opens_servers(form, ev) => self.open_servers(),
            AgentsState::Form(form) => match form.on_key(ev) {
                FormAction::Pending => {}
                FormAction::Cancel => self.leave_form(),
                FormAction::Apply(draft) => self.store(&draft),
                FormAction::Refused(reason) => self.feedback = Some(Feedback::Error(reason)),
            },
        }
        ControlFlow::Continue(())
    }

    fn on_browse_key(&mut self, ev: KeyEvent) -> ControlFlow<()> {
        let add_row = self.add_row();
        let has_file = self.selected_row().file().is_some();
        match ev.code {
            KeyCode::Char('c') if ev.modifiers.contains(KeyModifiers::CONTROL) => {
                return ControlFlow::Break(());
            }
            KeyCode::Char('o') if ev.modifiers.contains(KeyModifiers::CONTROL) => {
                self.toggle_built_ins();
            }
            KeyCode::Esc | KeyCode::Char('q') => return ControlFlow::Break(()),
            KeyCode::Up | KeyCode::Char('k') => self.selected.previous(),
            KeyCode::Down | KeyCode::Char('j') => self.selected.next(add_row + 1),
            KeyCode::Home => self.selected = Selection::default(),
            KeyCode::End => self.selected = Selection::at(add_row),
            KeyCode::Enter => self.open_selected(),
            KeyCode::Char('a') | KeyCode::Insert => {
                self.selected = Selection::at(add_row);
                self.open_selected();
            }
            KeyCode::Char('d') | KeyCode::Delete | KeyCode::Backspace if has_file => {
                self.state = AgentsState::ConfirmDelete;
                self.feedback = None;
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }

    /// Lists the built-in agents or stops listing them, the selection staying on its row
    /// or moving to the first when its row leaves the list.
    fn toggle_built_ins(&mut self) {
        let built_ins = self.built_in_count();
        let index = self.selected.index();
        self.built_ins_listed = !self.built_ins_listed;
        self.selected = Selection::at(if self.built_ins_listed {
            index + built_ins
        } else {
            index.saturating_sub(built_ins)
        });
        self.feedback = None;
    }

    /// Opens the form on the selected agent file or a blank one; a built-in agent and a
    /// refused file only say why they stay as they are.
    fn open_selected(&mut self) {
        let fields = match self.selected_row() {
            AgentRow::Add => AgentFields::blank(),
            AgentRow::Agent(agent) if matches!(agent.origin, AgentOrigin::File(_)) => {
                AgentFields::of(agent)
            }
            AgentRow::Agent(agent) => {
                let note = format!("{} is built in and cannot be changed", agent.display_name);
                self.feedback = Some(Feedback::Note(note));
                return;
            }
            AgentRow::Refused(refused) => {
                let reason = format!("fix {} by hand: {}", refused.path.display(), refused.issue);
                self.feedback = Some(Feedback::Error(reason));
                return;
            }
        };
        self.state = AgentsState::Form(Box::new(Form::new(fields)));
        self.feedback = None;
    }

    /// Stores what the open form holds; one that cannot be stored stays open with the reason.
    fn save_form(&mut self) {
        let AgentsState::Form(form) = &self.state else {
            return;
        };
        match form.fields().output() {
            Ok(draft) => self.store(&draft),
            Err(reason) => self.feedback = Some(Feedback::Error(reason)),
        }
    }

    /// Returns to the list, asking first when the form holds unsaved changes.
    fn leave_form(&mut self) {
        if let AgentsState::Form(form) = mem::replace(&mut self.state, AgentsState::Browse)
            && form.fields().is_modified()
        {
            self.state = AgentsState::Unsaved(form);
        }
        self.feedback = None;
    }

    /// Enter saves then returns to the list, `d` returns without saving, Esc keeps editing.
    fn on_unsaved_key(&mut self, ev: KeyEvent) {
        match ev.code {
            KeyCode::Enter => {
                self.keep_editing();
                self.save_form();
            }
            KeyCode::Char('d' | 'D') => self.state = AgentsState::Browse,
            KeyCode::Esc => self.keep_editing(),
            _ => {}
        }
    }

    fn keep_editing(&mut self) {
        if let AgentsState::Unsaved(form) = mem::replace(&mut self.state, AgentsState::Browse) {
            self.state = AgentsState::Form(form);
        }
    }

    fn open_servers(&mut self) {
        if let AgentsState::Form(form) = mem::replace(&mut self.state, AgentsState::Browse) {
            let list = ServerList::new();
            self.state = AgentsState::Servers { form, list };
        }
        self.feedback = None;
    }

    /// Space allows the selected server or stops allowing it; every other key is the
    /// server list's, whose changes are saved to the config at once.
    fn on_servers_key(&mut self, ev: KeyEvent) {
        let servers = self.servers().to_vec();
        let AgentsState::Servers { form, list } = &mut self.state else {
            return;
        };
        let selected = servers.get(list.selected()).map(server_name);
        let browsing = matches!(list.state(), ServerListState::Browse);
        if let (KeyCode::Char(' '), true, Some(name)) = (ev.code, browsing, selected) {
            form.fields_mut().toggle_mcp_server(name);
            return;
        }
        match list.on_key(ev, &servers) {
            ServerListAction::Pending => {}
            ServerListAction::Close => self.close_servers(),
            ServerListAction::Store { index, server } => {
                let renamed = entry_name(&server).map(str::to_owned);
                self.change_servers(selected, renamed.as_deref(), |document| {
                    document.put_table(SERVERS_KEY, index, &server)
                });
            }
            ServerListAction::Delete(index) => {
                self.change_servers(selected, None, |document| {
                    document.remove_table(SERVERS_KEY, index)
                });
            }
            ServerListAction::Refused(reason) => self.feedback = Some(Feedback::Error(reason)),
        }
    }

    fn close_servers(&mut self) {
        if let AgentsState::Servers { form, .. } =
            mem::replace(&mut self.state, AgentsState::Browse)
        {
            self.state = AgentsState::Form(form);
        }
        self.feedback = None;
    }

    /// Makes `edit` to the config's servers and saves it, the server once called `old`
    /// staying allowed as `new`; a refused edit leaves the server's form open with the reason.
    fn change_servers(
        &mut self,
        old: Option<&str>,
        new: Option<&str>,
        edit: impl FnOnce(&mut ConfigDocument) -> Result<(), ConfigError>,
    ) {
        let mut changed = self.document.clone();
        if let Err(refused) = edit(&mut changed).and_then(|()| changed.save().map(drop)) {
            self.feedback = Some(Feedback::Error(format!("not saved: {refused}")));
            return;
        }
        self.document = changed;
        self.catalog = AgentCatalog::load(&self.dir, self.document.config());
        if let AgentsState::Servers { form, list } = &mut self.state {
            list.close_form();
            if let Some(old) = old {
                form.fields_mut().rename_mcp_server(old, new);
            }
        }
        self.feedback = Some(Feedback::Note(format!(
            "servers saved to {}; {RESTART_NOTE}",
            self.document.path().display()
        )));
    }

    fn on_confirm_delete_key(&mut self, ev: KeyEvent) {
        match ev.code {
            KeyCode::Char('y' | 'Y') => self.delete_selected(),
            KeyCode::Char('n' | 'N') | KeyCode::Esc => self.state = AgentsState::Browse,
            _ => {}
        }
    }

    /// Writes `draft` over the selected agent's file, or as a new one, and lists it; a
    /// draft the daemon would refuse stays in the form with the reason.
    fn store(&mut self, draft: &AgentDraft) {
        let replacing = self.selected_row().file().map(Path::to_path_buf);
        let stored = AgentCatalog::store(
            &self.dir,
            draft.name.as_str(),
            &draft.file,
            replacing.as_deref(),
            self.document.config(),
        );
        match stored {
            Ok(_) => {
                self.reload();
                let stored_at = self
                    .listed_agents()
                    .iter()
                    .position(|agent| agent.name == draft.name);
                self.selected = Selection::at(stored_at.unwrap_or(0));
                self.feedback = Some(Feedback::Note(format!(
                    "saved {}; {RESTART_NOTE}",
                    draft.name.as_str()
                )));
            }
            Err(refused) => self.feedback = Some(Feedback::Error(refused.issue.to_string())),
        }
    }

    fn delete_selected(&mut self) {
        let Some(path) = self.selected_row().file().map(Path::to_path_buf) else {
            self.state = AgentsState::Browse;
            return;
        };
        let deleted = fs::remove_file(&path);
        self.reload();
        self.selected.clamp(self.add_row() + 1);
        self.feedback = Some(match deleted {
            Ok(()) => Feedback::Note(format!("deleted {}; {RESTART_NOTE}", path.display())),
            Err(error) => Feedback::Error(format!("{} not deleted: {error}", path.display())),
        });
    }

    /// Reads the agent files again and returns to the list.
    fn reload(&mut self) {
        self.catalog = AgentCatalog::load(&self.dir, self.document.config());
        self.state = AgentsState::Browse;
    }
}

/// Whether `ev` is the Ctrl+S that saves `form`, which no box is open over.
fn saves(form: &AgentForm, ev: KeyEvent) -> bool {
    ev.code == KeyCode::Char('s')
        && ev.modifiers.contains(KeyModifiers::CONTROL)
        && form.open_list().is_none()
        && form.open_prose().is_none()
}

/// Whether `ev` is the Enter that opens the server list from `form`'s MCP servers row.
fn opens_servers(form: &AgentForm, ev: KeyEvent) -> bool {
    ev.code == KeyCode::Enter && form.focus() == AgentField::McpServers
}

/// The name `server` gives its `[[mcp.servers]]` entry.
fn entry_name(server: &ServerEntry) -> Option<&str> {
    server
        .iter()
        .find_map(|(key, value)| (key == "name").then(|| value.as_str()).flatten())
}

#[cfg(test)]
mod tests {
    use std::slice;

    use assistd_config::Config;

    use super::*;

    fn press(panel: &mut AgentsPanel, code: KeyCode) {
        let _ = panel.on_key(KeyEvent::new(code, KeyModifiers::NONE));
    }

    fn typed(panel: &mut AgentsPanel, text: &str) {
        for c in text.chars() {
            press(panel, KeyCode::Char(c));
        }
    }

    fn file_agents(panel: &AgentsPanel) -> Vec<&AgentSpec> {
        panel.catalog().agents[AgentSpec::built_ins().len()..]
            .iter()
            .collect()
    }

    #[test]
    fn an_agent_is_added_refused_renamed_and_deleted_through_the_form() {
        let root = tempfile::tempdir().unwrap();
        let mut panel = AgentsPanel::open(&root.path().join("config.toml")).unwrap();

        assert!(matches!(panel.selected_row(), AgentRow::Add));
        let _ = panel.on_key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
        assert!(matches!(panel.selected_row(), AgentRow::Add));
        press(&mut panel, KeyCode::Home);
        press(&mut panel, KeyCode::Enter);
        assert!(matches!(panel.feedback(), Some(Feedback::Note(_))));
        assert!(matches!(panel.state(), AgentsState::Browse));
        let _ = panel.on_key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
        assert!(matches!(panel.selected_row(), AgentRow::Add));

        press(&mut panel, KeyCode::Char('a'));
        typed(&mut panel, "Web Research");
        press(&mut panel, KeyCode::Down);
        typed(&mut panel, "For reading release notes.");
        press(&mut panel, KeyCode::Down);
        press(&mut panel, KeyCode::Enter);
        typed(&mut panel, "Read the notes.");
        press(&mut panel, KeyCode::Enter);
        for _ in ["read", "web access"] {
            press(&mut panel, KeyCode::Down);
        }
        press(&mut panel, KeyCode::Right);
        press(&mut panel, KeyCode::Down);
        press(&mut panel, KeyCode::Enter);
        press(&mut panel, KeyCode::Enter);
        typed(&mut panel, "docs.rs");
        press(&mut panel, KeyCode::Enter);
        press(&mut panel, KeyCode::Esc);
        press(&mut panel, KeyCode::Down);
        press(&mut panel, KeyCode::Enter);
        assert!(matches!(panel.feedback(), Some(Feedback::Error(_))));
        assert!(file_agents(&panel).is_empty());

        for _ in [
            "sites",
            "web access",
            "read",
            "prompt",
            "description",
            "name",
        ] {
            press(&mut panel, KeyCode::Up);
        }
        for _ in "Web Research".chars() {
            press(&mut panel, KeyCode::Backspace);
        }
        typed(&mut panel, "Release Notes");
        press(&mut panel, KeyCode::Enter);
        let [notes] = file_agents(&panel)[..] else {
            panic!("one agent must be saved: {:?}", panel.catalog().agents);
        };
        assert_eq!(notes.name.as_str(), "release_notes");
        assert_eq!(notes.display_name, "Release Notes");
        assert_eq!(notes.prompt, "Read the notes.");
        assert!(notes.capabilities.web_access && !notes.capabilities.read);
        assert_eq!(notes.sites, ["docs.rs"]);
        assert!(matches!(panel.selected_row(), AgentRow::Agent(agent) if agent.name == notes.name));

        press(&mut panel, KeyCode::Enter);
        typed(&mut panel, " (v2)");
        for _ in ["description", "prompt"] {
            press(&mut panel, KeyCode::Down);
        }
        press(&mut panel, KeyCode::Esc);
        assert!(matches!(panel.state(), AgentsState::Unsaved(_)));
        press(&mut panel, KeyCode::Esc);
        let _ = panel.on_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
        assert!(matches!(panel.state(), AgentsState::Browse));
        let names: Vec<&str> = file_agents(&panel)
            .iter()
            .map(|agent| agent.name.as_str())
            .collect();
        assert_eq!(names, ["release_notes_v2"]);

        press(&mut panel, KeyCode::Char('d'));
        press(&mut panel, KeyCode::Char('y'));
        let loaded = AgentCatalog::load(panel.dir(), &Config::default());
        assert_eq!(loaded.agents, AgentSpec::built_ins());
        assert!(loaded.refused.is_empty());
    }

    #[test]
    fn an_agents_mcp_servers_are_ticked_in_the_configs_list_and_follow_a_rename() {
        let root = tempfile::tempdir().unwrap();
        let config_path = root.path().join("config.toml");
        fs::write(
            &config_path,
            "[[mcp.servers]]\nname = \"files\"\ncommand = \"npx\"\n",
        )
        .unwrap();
        let mut panel = AgentsPanel::open(&config_path).unwrap();

        press(&mut panel, KeyCode::Char('a'));
        typed(&mut panel, "notes");
        press(&mut panel, KeyCode::Down);
        typed(&mut panel, "For reading my notes.");
        for _ in [
            "prompt",
            "read",
            "web access",
            "index search",
            "mcp servers",
        ] {
            press(&mut panel, KeyCode::Down);
        }
        press(&mut panel, KeyCode::Enter);
        press(&mut panel, KeyCode::Char(' '));
        press(&mut panel, KeyCode::Enter);
        typed(&mut panel, "_ro");
        press(&mut panel, KeyCode::Enter);
        assert!(matches!(panel.feedback(), Some(Feedback::Note(_))));
        press(&mut panel, KeyCode::Esc);
        press(&mut panel, KeyCode::Up);
        press(&mut panel, KeyCode::Enter);

        let saved = Config::load(&config_path).unwrap();
        let [server] = saved.mcp.servers.as_slice() else {
            panic!("one server must be saved: {:?}", saved.mcp.servers);
        };
        assert_eq!(server.name.as_str(), "files_ro");
        let [notes] = file_agents(&panel)[..] else {
            panic!("one agent must be saved: {:?}", panel.catalog().agents);
        };
        assert_eq!(
            notes.capabilities.mcp_servers,
            slice::from_ref(&server.name)
        );
    }
}
