//! The form one agent is written in: its name, when to pick it, its prompt, a switch for
//! each tool, the agents it may start and the MCP servers it may call.

use assistd_config::{AgentFile, AgentName, AgentSpec, AgentTool, AgentTools};

use crate::settings::{FieldValue, Form, FormFields};
use crate::text_editor::{EditorShape, TextEditor};

pub(crate) type AgentForm = Form<AgentFields>;

/// An agent as the form leaves it: its identifier and the keys of its file.
pub(crate) struct AgentDraft {
    pub name: AgentName,
    pub file: AgentFile,
}

/// One row of the form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentField {
    Name,
    Description,
    Prompt,
    Tool(AgentTool),
    Sites,
    Agents,
    McpServers,
}

impl AgentField {
    fn label(self) -> &'static str {
        match self {
            Self::Name => "Name",
            Self::Description => "Description",
            Self::Prompt => "Prompt",
            Self::Tool(tool) => tool.as_str(),
            Self::Sites => "Sites",
            Self::Agents => "Agents",
            Self::McpServers => "MCP servers",
        }
    }

    /// One line on what the field holds, shown while it is focused.
    pub(crate) fn help(self) -> String {
        let help = match self {
            Self::Name => {
                "Display name for the agent lists; the identifier derived from it names the \
                 agent's file and is what the main model selects the agent by"
            }
            Self::Description => {
                "When this agent should be selected; the main model reads it to choose between \
                 agents"
            }
            Self::Prompt => {
                "Instructions specific to this agent, appended to the system prompt every \
                 sub-agent receives"
            }
            Self::Tool(tool) => return format!("Tool: {}", tool_help(tool)),
            Self::Sites => {
                "Host names, such as docs.rs, the agent is directed to consult on every run"
            }
            Self::Agents => {
                "Identifiers of the agents this one may start with relay, such as \
                 web_research; it may list itself, and needs at least one"
            }
            Self::McpServers => "MCP servers whose tools the agent may call; Enter selects them",
        };
        help.to_string()
    }
}

/// An agent being written: the listed sites and agents are kept while their rows are
/// hidden, so switching `web` or `relay` back on loses nothing.
pub(crate) struct AgentFields {
    name: TextEditor,
    /// The display name and identifier the agent was loaded with.
    loaded: Option<(String, AgentName)>,
    /// The keys the form held when it opened.
    opened: AgentFile,
    description: TextEditor,
    prompt: String,
    tools: AgentTools,
    mcp_servers: Vec<String>,
    sites: Vec<String>,
    agents: Vec<String>,
}

impl AgentFields {
    /// An agent with the tools that reach nothing outside its sandbox, and every other field
    /// empty.
    pub(super) fn blank() -> Self {
        Self {
            name: line(String::new()),
            loaded: None,
            opened: AgentFile::default(),
            description: line(String::new()),
            prompt: String::new(),
            tools: AgentTools::local(),
            mcp_servers: Vec::new(),
            sites: Vec::new(),
            agents: Vec::new(),
        }
    }

    /// The fields `agent` was loaded with.
    pub(super) fn of(agent: &AgentSpec) -> Self {
        let mut fields = Self {
            name: line(agent.display_name.clone()),
            loaded: Some((agent.display_name.clone(), agent.name.clone())),
            opened: AgentFile::default(),
            description: line(agent.description.clone()),
            prompt: agent.prompt.clone(),
            tools: agent.tools.clone(),
            mcp_servers: agent
                .mcp_servers
                .iter()
                .map(|server| server.as_str().to_owned())
                .collect(),
            sites: agent.sites.clone(),
            agents: agent
                .agents
                .iter()
                .map(|started| started.as_str().to_owned())
                .collect(),
        };
        fields.opened = fields.keys();
        fields
    }

    /// Whether saving now would write anything the form did not open with.
    pub(super) fn is_modified(&self) -> bool {
        self.keys() != self.opened
    }

    /// The keys the shown rows set, under the name as typed, with every enabled tool
    /// listed; hidden sites and agents are left out.
    fn keys(&self) -> AgentFile {
        let tools = self.tools.iter().map(|tool| tool.as_str().to_owned());
        let shown = |tool: AgentTool, entries: &[String]| {
            if self.tools.holds(tool) {
                entries.to_vec()
            } else {
                Vec::new()
            }
        };
        AgentFile {
            name: self.name.text().trim().to_string(),
            description: self.description.text().trim().to_string(),
            tools: Some(tools.collect()),
            agents: shown(AgentTool::Relay, &self.agents),
            mcp_servers: self.mcp_servers.clone(),
            sites: shown(AgentTool::Web, &self.sites),
            prompt: self.prompt.clone(),
        }
    }

    /// The identifier the typed name gives the agent, or the one it was loaded with while
    /// its name is unchanged; `None` while the name holds no ASCII letter or digit.
    fn identifier(&self) -> Option<AgentName> {
        let name = self.name.text().trim();
        match &self.loaded {
            Some((loaded, identifier)) if loaded == name => Some(identifier.clone()),
            _ => AgentName::from_display_name(name),
        }
    }

    /// The names of the MCP servers the agent may call.
    pub(crate) fn mcp_servers(&self) -> &[String] {
        &self.mcp_servers
    }

    /// Allows the server `name`, or stops allowing it.
    pub(super) fn toggle_mcp_server(&mut self, name: &str) {
        match self.mcp_servers.iter().position(|server| server == name) {
            Some(index) => {
                self.mcp_servers.remove(index);
            }
            None => self.mcp_servers.push(name.to_string()),
        }
    }

    /// Keeps the server once called `old` allowed under `new`, or drops it with `None`.
    pub(super) fn rename_mcp_server(&mut self, old: &str, new: Option<&str>) {
        let Some(index) = self.mcp_servers.iter().position(|server| server == old) else {
            return;
        };
        match new {
            Some(new) => self.mcp_servers[index] = new.to_string(),
            None => {
                self.mcp_servers.remove(index);
            }
        }
    }
}

impl FormFields for AgentFields {
    type Field = AgentField;
    type Output = AgentDraft;

    /// One row for each tool; the sites row shows under `web` and the agents row under
    /// `relay` while that tool is enabled.
    fn fields(&self) -> Vec<AgentField> {
        let tools = AgentTool::ALL.into_iter().flat_map(|tool| {
            let listed_under = match tool {
                AgentTool::Web => Some(AgentField::Sites),
                AgentTool::Relay => Some(AgentField::Agents),
                _ => None,
            };
            [
                Some(AgentField::Tool(tool)),
                listed_under.filter(|_| self.tools.holds(tool)),
            ]
        });
        [
            AgentField::Name,
            AgentField::Description,
            AgentField::Prompt,
        ]
        .into_iter()
        .chain(tools.flatten())
        .chain([AgentField::McpServers])
        .collect()
    }

    fn label(field: AgentField) -> &'static str {
        field.label()
    }

    fn value(&self, field: AgentField) -> FieldValue<'_> {
        match field {
            AgentField::Name => FieldValue::Text(&self.name),
            AgentField::Description => FieldValue::Text(&self.description),
            AgentField::Prompt => FieldValue::Prose(&self.prompt),
            AgentField::Tool(tool) => on_off(self.tools.holds(tool)),
            AgentField::McpServers => listed(&self.mcp_servers),
            AgentField::Sites => listed(&self.sites),
            AgentField::Agents => listed(&self.agents),
        }
    }

    fn derived(&self, field: AgentField) -> Option<String> {
        let identifier = self.identifier().filter(|_| field == AgentField::Name)?;
        Some(identifier.as_str().to_owned())
    }

    fn text_mut(&mut self, field: AgentField) -> Option<&mut TextEditor> {
        match field {
            AgentField::Name => Some(&mut self.name),
            AgentField::Description => Some(&mut self.description),
            _ => None,
        }
    }

    fn cycle(&mut self, field: AgentField, _forward: bool) {
        if let AgentField::Tool(tool) = field {
            self.tools.toggle(tool);
        }
    }

    fn list_mut(&mut self, field: AgentField) -> Option<&mut Vec<String>> {
        match field {
            AgentField::Sites => Some(&mut self.sites),
            AgentField::Agents => Some(&mut self.agents),
            _ => None,
        }
    }

    /// An entry is kept trimmed.
    fn list_entry(
        _field: AgentField,
        text: String,
        _entries: &[String],
        _index: usize,
    ) -> Result<String, String> {
        Ok(text.trim().to_string())
    }

    fn prose_mut(&mut self, field: AgentField) -> Option<&mut String> {
        (field == AgentField::Prompt).then_some(&mut self.prompt)
    }

    /// The identifier and the keys the form holds, without a name that is the identifier.
    fn output(&self) -> Result<AgentDraft, String> {
        let identifier = self
            .identifier()
            .ok_or("the name needs at least one letter or digit")?;
        let mut file = self.keys();
        if file.name == identifier.as_str() {
            file.name.clear();
        }
        Ok(AgentDraft {
            name: identifier,
            file,
        })
    }
}

fn line(text: String) -> TextEditor {
    TextEditor::new(text, EditorShape::Line)
}

fn on_off(on: bool) -> FieldValue<'static> {
    FieldValue::Choice(if on { "enabled" } else { "disabled" })
}

fn listed(entries: &[String]) -> FieldValue<'_> {
    FieldValue::List {
        entries,
        summary: entries.join(", "),
    }
}

/// What enabling `tool` gives the agent, for the line under the form.
fn tool_help(tool: AgentTool) -> &'static str {
    match tool {
        AgentTool::Bash => {
            "runs shell scripts in the agent's sandbox, without network; a script can create \
             and change files there"
        }
        AgentTool::Cat => "reads a file the agent was handed or made",
        AgentTool::Docs => "reads a document from your document index",
        AgentTool::Echo => "prints text, to pipe into another command",
        AgentTool::Grep => "searches files for a pattern",
        AgentTool::Head => "reads the first lines of a file",
        AgentTool::Ls => "lists a directory",
        AgentTool::Relay => {
            "starts the agents listed below as sub-agents of this one, each in a sandbox of \
             its own, and returns their reports"
        }
        AgentTool::Search => "searches your indexed documents, saved memories and past sessions",
        AgentTool::Sort => "sorts lines",
        AgentTool::Tail => "reads the last lines of a file",
        AgentTool::Ui => {
            "reads the windows of the apps you grant it, presses what they show and types into \
             them, as you and outside its sandbox; needs tools.ui.enabled"
        }
        AgentTool::Uniq => "drops repeated lines",
        AgentTool::Wc => "counts lines, words and bytes",
        AgentTool::Web => "searches the web and fetches pages",
        AgentTool::Write => {
            "creates and replaces files in the agent's sandbox; the files it is handed never \
             change"
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use assistd_config::{AgentCatalog, Config};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    use super::*;
    use crate::settings::FormAction;

    const AGENTS: [&str; 4] = [
        "description = \"Answers from memory.\"\ntools = [\"echo\", \"search\"]\n",
        "name = \"Rust Review\"\n\
         description = \"For reviewing Rust changes.\"\n\
         tools = [\"cat\", \"grep\", \"web\"]\n\
         sites = [\"docs.rs\"]\n\
         prompt = '''\n\
         You review Rust changes.\n\
         Match paths with \\.rs$ only.'''\n",
        "description = \"Runs nothing.\"\ntools = []\n",
        "description = \"Splits work up.\"\ntools = [\"cat\", \"relay\"]\n\
         agents = [\"agent_3\", \"file_review\"]\n",
    ];

    #[test]
    fn every_agent_file_survives_the_form_unchanged() {
        for (index, text) in AGENTS.into_iter().enumerate() {
            let dir = tempfile::tempdir().unwrap();
            fs::write(dir.path().join(format!("agent_{index}.toml")), text).unwrap();
            let catalog = AgentCatalog::load(dir.path(), &Config::default());
            let agent = catalog.agents.last().unwrap();
            let mut form = Form::new(AgentFields::of(agent));

            match form.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)) {
                FormAction::Apply(draft) => {
                    assert_eq!(draft.name.as_str(), format!("agent_{index}"));
                    assert_eq!(draft.file, toml::from_str::<AgentFile>(text).unwrap());
                }
                FormAction::Refused(reason) => panic!("{text} was refused: {reason}"),
                FormAction::Pending | FormAction::Cancel => panic!("{text} did not apply"),
            }
        }
    }
}
