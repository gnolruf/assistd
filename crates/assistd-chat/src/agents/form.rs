//! The form one agent is written in: its name, when to pick it, its prompt, what it may
//! reach and the commands it is offered.

use assistd_config::{AgentCapabilities, AgentCommand, AgentFile, AgentSpec};

use crate::settings::{FieldValue, Form, FormFields};
use crate::text_editor::{EditorShape, TextEditor};

/// The form over one agent's fields.
pub(crate) type AgentForm = Form<AgentFields>;

/// An agent as the form leaves it: its name and the keys of its file.
pub(crate) struct AgentDraft {
    pub name: String,
    pub file: AgentFile,
}

/// One row of the form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentField {
    Name,
    Description,
    Prompt,
    Read,
    WebAccess,
    Sites,
    IndexSearch,
    McpServers,
    Tools,
    Commands,
}

impl AgentField {
    fn label(self) -> &'static str {
        match self {
            Self::Name => "Name",
            Self::Description => "Description",
            Self::Prompt => "Prompt",
            Self::Read => "Read",
            Self::WebAccess => "Web access",
            Self::Sites => "Sites",
            Self::IndexSearch => "Index search",
            Self::McpServers => "MCP servers",
            Self::Tools => "Tools",
            Self::Commands => "Commands",
        }
    }

    /// One line on what the field holds, shown while it is focused.
    pub(crate) fn help(self) -> String {
        let help = match self {
            Self::Name => "what the model calls it: a lowercase letter, then letters, digits or _",
            Self::Description => "when to pick this agent; the main model reads it to choose",
            Self::Prompt => "its own instructions, added to what every sub-agent is told",
            Self::Read => "on lets it read the files and directories it is handed",
            Self::WebAccess => "on lets it search the web and fetch pages",
            Self::Sites => "host names, such as docs.rs, it is told to read on every run",
            Self::IndexSearch => "on lets it search your documents, memories and past sessions",
            Self::McpServers => "the MCP servers whose tools it may call; Enter chooses them",
            Self::Tools => "every command its permissions give it, or only the ones you list",
            Self::Commands => return format!("any of {}", command_names().join(", ")),
        };
        help.to_string()
    }
}

/// An agent being written: the listed commands and sites are kept while their rows are
/// hidden, so switching back loses nothing.
pub(crate) struct AgentFields {
    name: TextEditor,
    description: TextEditor,
    prompt: String,
    read: bool,
    web_access: bool,
    index_search: bool,
    mcp_servers: Vec<String>,
    /// `commands` are the only ones offered; otherwise every command is.
    narrowed: bool,
    commands: Vec<String>,
    sites: Vec<String>,
}

impl AgentFields {
    /// An agent that reaches nothing, with every field empty.
    pub(super) fn blank() -> Self {
        Self {
            name: line(String::new()),
            description: line(String::new()),
            prompt: String::new(),
            read: false,
            web_access: false,
            index_search: false,
            mcp_servers: Vec::new(),
            narrowed: false,
            commands: Vec::new(),
            sites: Vec::new(),
        }
    }

    /// The fields `agent` was loaded with.
    pub(super) fn of(agent: &AgentSpec) -> Self {
        let capabilities = &agent.capabilities;
        let commands = agent.commands.as_deref();
        Self {
            name: line(agent.name.as_str().to_owned()),
            description: line(agent.description.clone()),
            prompt: agent.prompt.clone(),
            read: capabilities.read,
            web_access: capabilities.web_access,
            index_search: capabilities.index_search,
            mcp_servers: capabilities
                .mcp_servers
                .iter()
                .map(|server| server.as_str().to_owned())
                .collect(),
            narrowed: commands.is_some(),
            commands: commands
                .unwrap_or_default()
                .iter()
                .map(|command| command.as_str().to_owned())
                .collect(),
            sites: agent.sites.clone(),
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

    /// The commands row shows only while the tools are narrowed, the sites row only with
    /// web access.
    fn fields(&self) -> Vec<AgentField> {
        [
            (true, AgentField::Name),
            (true, AgentField::Description),
            (true, AgentField::Prompt),
            (true, AgentField::Read),
            (true, AgentField::WebAccess),
            (self.web_access, AgentField::Sites),
            (true, AgentField::IndexSearch),
            (true, AgentField::McpServers),
            (true, AgentField::Tools),
            (self.narrowed, AgentField::Commands),
        ]
        .into_iter()
        .filter_map(|(shown, field)| shown.then_some(field))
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
            AgentField::Read => on_off(self.read),
            AgentField::WebAccess => on_off(self.web_access),
            AgentField::IndexSearch => on_off(self.index_search),
            AgentField::McpServers => listed(&self.mcp_servers),
            AgentField::Tools => FieldValue::Choice(if self.narrowed {
                "only the commands listed"
            } else {
                "every command"
            }),
            AgentField::Commands => listed(&self.commands),
            AgentField::Sites => listed(&self.sites),
        }
    }

    fn text_mut(&mut self, field: AgentField) -> Option<&mut TextEditor> {
        match field {
            AgentField::Name => Some(&mut self.name),
            AgentField::Description => Some(&mut self.description),
            _ => None,
        }
    }

    fn cycle(&mut self, field: AgentField, _forward: bool) {
        match field {
            AgentField::Read => self.read = !self.read,
            AgentField::WebAccess => self.web_access = !self.web_access,
            AgentField::IndexSearch => self.index_search = !self.index_search,
            AgentField::Tools => self.narrowed = !self.narrowed,
            _ => {}
        }
    }

    fn list_mut(&mut self, field: AgentField) -> Option<&mut Vec<String>> {
        match field {
            AgentField::Commands => Some(&mut self.commands),
            AgentField::Sites => Some(&mut self.sites),
            _ => None,
        }
    }

    /// An entry is kept trimmed, and a command must be one a sub-agent can run.
    fn list_entry(
        field: AgentField,
        text: String,
        _entries: &[String],
        _index: usize,
    ) -> Result<String, String> {
        let entry = text.trim();
        let names = command_names();
        if field == AgentField::Commands && !names.contains(&entry) {
            return Err(format!(
                "{entry} is not a command; use one of {}",
                names.join(", ")
            ));
        }
        Ok(entry.to_string())
    }

    fn prose_mut(&mut self, field: AgentField) -> Option<&mut String> {
        (field == AgentField::Prompt).then_some(&mut self.prompt)
    }

    /// The name and the keys the shown rows set; hidden commands and sites are left out.
    fn output(&self) -> Result<AgentDraft, String> {
        let name = self.name.text().trim();
        if name.is_empty() {
            return Err("name is empty".to_string());
        }
        let capabilities = AgentCapabilities {
            read: self.read,
            web_access: self.web_access,
            index_search: self.index_search,
            mcp_servers: Vec::new(),
        };
        let sites = if self.web_access {
            self.sites.clone()
        } else {
            Vec::new()
        };
        Ok(AgentDraft {
            name: name.to_string(),
            file: AgentFile {
                description: self.description.text().trim().to_string(),
                capabilities: capabilities
                    .names()
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                mcp_servers: self.mcp_servers.clone(),
                commands: self.narrowed.then(|| self.commands.clone()),
                sites,
                prompt: self.prompt.clone(),
            },
        })
    }
}

fn line(text: String) -> TextEditor {
    TextEditor::new(text, EditorShape::Line)
}

fn on_off(on: bool) -> FieldValue<'static> {
    FieldValue::Choice(if on { "on" } else { "off" })
}

fn listed(entries: &[String]) -> FieldValue<'_> {
    FieldValue::List {
        entries,
        summary: entries.join(", "),
    }
}

fn command_names() -> Vec<&'static str> {
    AgentCommand::ALL
        .into_iter()
        .map(AgentCommand::as_str)
        .collect()
}

#[cfg(test)]
mod tests {
    use std::fs;

    use assistd_config::{AgentCatalog, Config};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    use super::*;
    use crate::settings::FormAction;

    const AGENTS: [&str; 3] = [
        "description = \"Answers from memory.\"\n",
        "description = \"For reviewing Rust changes.\"\n\
         capabilities = [\"read\", \"web_access\", \"index_search\"]\n\
         commands = [\"cat\", \"grep\", \"web\"]\n\
         sites = [\"docs.rs\"]\n\
         prompt = '''\n\
         You review Rust changes.\n\
         Match paths with \\.rs$ only.'''\n",
        "description = \"Runs nothing.\"\ncapabilities = [\"read\"]\ncommands = []\n",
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
                    assert_eq!(draft.name, format!("agent_{index}"));
                    assert_eq!(draft.file, toml::from_str::<AgentFile>(text).unwrap());
                }
                FormAction::Refused(reason) => panic!("{text} was refused: {reason}"),
                FormAction::Pending | FormAction::Cancel => panic!("{text} did not apply"),
            }
        }
    }
}
