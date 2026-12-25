//! Sub-agent definitions: the ones assistd ships, and one per `<name>.toml` file in the
//! `agents` directory beside the config.

use std::collections::BTreeSet;
use std::fs::{self, DirBuilder};
use std::io::{self, Read};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use assistd_utils::fs::{open_regular, replace_private_file};
use assistd_utils::net::normalized_host_name;

use crate::defaults::bounded;
use crate::errors::{AgentFileError, AgentFileIssue};
use crate::mcp::McpServerName;
use crate::settings::{DescribeSettings, describe_fields};
use crate::top::{CONFIG_DIR_MODE, Config};
use crate::values::Bounded;

/// Most tool-calling steps one turn of any agent may take.
pub const MAX_TOOL_STEPS: u32 = 200;

/// Longest agent name, in bytes.
pub const MAX_AGENT_NAME_BYTES: usize = 48;

/// The `agent` a relay passes to fork the calling agent, which no definition may take.
pub const FORK_AGENT_NAME: &str = "fork";

/// The built-in agent that works in the user's desktop apps.
pub const DESKTOP_AGENT_NAME: &str = "desktop";

/// Largest agent file read, in bytes.
pub const MAX_AGENT_FILE_BYTES: u64 = 64 * 1024;

const AGENTS_DIR: &str = "agents";
/// Put before an identifier that would otherwise start with a digit.
const LEADING_DIGIT_PREFIX: &str = "agent_";
const AGENT_FILE_EXTENSION: &str = "toml";

const DESKTOP_DESCRIPTION: &str = "For work in a desktop app: reading what a window shows, \
     pressing its buttons and filling in its fields, and where a window can only be looked \
     at, clicking in it. Its task must name the app and say what is to be done there.";

const DESKTOP_PROMPT: &str = "You work in the user's desktop apps with `ui`. It acts as the \
     user, outside your sandbox: what you press is really pressed.\n\
     Read a window with `ui tree` before you act in it. Act by element, with `press`, `set` \
     or `type` on a number that reading listed, and strike a key only where no element does \
     the same. Read the window again after each action and go on from what it shows, not \
     from what you expected.\n\
     Where `ui` has `look`, it shows you a window as an image, and `click` and `scroll` act \
     at a position in that image. They are for two cases only: a window that `ui windows` \
     marks `no`, and a part of a window that `ui tree` does not list, such as a canvas or a \
     game. What `ui tree` lists you act on by its number, never by position. Look again \
     after each click or scroll and go on from what the image shows.\n\
     Three things are never yours to decide. Stop and ask with `raise` instead:\n\
     - Which app, window, element or value is meant, when the task does not say. Never make \
     up a value the task did not give, and never go on past a field it gave none for.\n\
     - A step that cannot be undone, such as sending, submitting, paying or deleting, unless \
     the task names that step. A task that only says to finish, handle or deal with \
     something has not named it.\n\
     - What the user's session and apps are set up to publish. A window that `ui windows` \
     marks `no` gives you no text and takes no key: only `look`, `click` and `scroll` work \
     in it, and only where `ui` has them. When the task needs more of such a window than \
     they do, run `ui setup` and pass on in full what it says of that window: what is \
     missing, each change that fixes it and what the change costs. You never make such a \
     change, and you never close or restart an app.\n\
     Where you have no `raise`, stop there and say in your answer what is left to do.\n\
     Do only what the task asks. Report what you did and what the window showed at the end.";

/// How much work one `relay` call may plan.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct AgentsConfig {
    /// Most steps one plan may have, `1..=200`. The model is told to plan within a tenth
    /// of it for a small task (at least 3) and three tenths for a medium one (at least
    /// 6), neither above this number; `1` leaves only single-step relays.
    pub max_plan_steps: Bounded<1, 200>,
    /// Most items one map step may run over, `1..=1000`, each a sub-agent run of its
    /// own. A map over more is refused before any of it starts; `1` runs a map as one
    /// step.
    pub max_map_items: Bounded<1, 1000>,
    /// Most rounds one step's review may take, `1..=10`, each a checker's run and, when
    /// it asks for changes, another turn of the step's sub-agent. `1` checks an answer
    /// once and has nothing revised.
    pub max_review_rounds: Bounded<1, 10>,
}

impl DescribeSettings for AgentsConfig {
    describe_fields! {
        max_plan_steps => (
            "most steps in a plan",
            "Largest plan one relay may run; small and medium plans scale down from it"
        ),
        max_map_items => (
            "most items in a map step",
            "A step run over a longer list is refused; each item is a sub-agent run"
        ),
        max_review_rounds => (
            "most rounds of a review",
            "Times a checker may read one step's answer; a round that asks for changes has it revised"
        ),
    }
}

impl Default for AgentsConfig {
    fn default() -> Self {
        Self {
            max_plan_steps: bounded(50),
            max_map_items: bounded(100),
            max_review_rounds: bounded(3),
        }
    }
}

/// What a relay's `agent` names: a lowercase ASCII letter, then lowercase letters, digits
/// or `_`, at most [`MAX_AGENT_NAME_BYTES`] in all.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AgentName(String);

impl AgentName {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The identifier of an agent shown as `display_name`: its ASCII letters and digits in
    /// lowercase, each run of anything else as one `_`, cut to [`MAX_AGENT_NAME_BYTES`].
    /// `None` when `display_name` holds no ASCII letter or digit.
    pub fn from_display_name(display_name: &str) -> Option<Self> {
        let words: Vec<String> = display_name
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|word| !word.is_empty())
            .map(str::to_ascii_lowercase)
            .collect();
        let mut identifier = words.join("_");
        if identifier.starts_with(|c: char| c.is_ascii_digit()) {
            identifier.insert_str(0, LEADING_DIGIT_PREFIX);
        }
        identifier.truncate(MAX_AGENT_NAME_BYTES);
        Self::parse(identifier.trim_end_matches('_'))
    }

    fn parse(name: &str) -> Option<Self> {
        let mut bytes = name.bytes();
        let valid = name.len() <= MAX_AGENT_NAME_BYTES
            && bytes.next().is_some_and(|first| first.is_ascii_lowercase())
            && bytes.all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_');
        valid.then(|| Self(name.to_owned()))
    }
}

/// One kind of sub-agent a relay can run a task as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentSpec {
    pub name: AgentName,
    /// What lists show it as; its name when its file gives none.
    pub display_name: String,
    pub origin: AgentOrigin,
    /// When to pick it, as the calling model is told.
    pub description: String,
    /// Its own instructions, which follow the part of its system prompt the daemon writes.
    pub prompt: String,
    pub tools: AgentTools,
    /// The MCP servers whose tools it may call.
    pub mcp_servers: Vec<McpServerName>,
    /// Web hosts it is handed on every run; valid host names, empty unless it holds `web`.
    pub sites: Vec<String>,
    /// The agents it may start with `relay`: none twice, and none unless it holds `relay`.
    pub agents: Vec<AgentName>,
}

impl AgentSpec {
    /// The names of its tools, then `mcp:<name>` for each of its MCP servers and
    /// `agent:<name>` for each agent it may start.
    pub fn reach_names(&self) -> Vec<String> {
        let servers = self
            .mcp_servers
            .iter()
            .map(|server| format!("mcp:{}", server.as_str()));
        let agents = self
            .agents
            .iter()
            .map(|agent| format!("agent:{}", agent.as_str()));
        self.tools
            .iter()
            .map(|tool| tool.as_str().to_owned())
            .chain(servers)
            .chain(agents)
            .collect()
    }

    /// The built-in definitions a daemon under `config` offers: `desktop` only with
    /// `tools.ui.enabled`.
    pub fn built_ins(config: &Config) -> Vec<Self> {
        Self::shipped()
            .into_iter()
            .filter(|agent| config.tools.ui.enabled || !agent.tools.holds(AgentTool::Ui))
            .collect()
    }

    /// Every definition assistd ships, whose names no file may take.
    fn shipped() -> Vec<Self> {
        vec![
            Self::built_in(
                "file_review",
                "File Review",
                "For documents, logs and code too large to read here.",
                "You review local files handed to you: documents, logs and code.",
                AgentTools::local(),
            ),
            Self::built_in(
                "web_research",
                "Web Research",
                "For research and reading web pages, alone or beside local files it is handed, \
                 such as checking a project's dependencies for advisories or a config against \
                 its upstream documentation.",
                "You research on the web: search, read the pages that answer the task, and \
                 name the URLs your report relies on. When you are handed local files, read \
                 what the task needs from them too and name the paths you relied on.",
                AgentTools::local().with(AgentTool::Web),
            ),
            Self::built_in(
                DESKTOP_AGENT_NAME,
                "Desktop",
                DESKTOP_DESCRIPTION,
                DESKTOP_PROMPT,
                AgentTools::desktop(),
            ),
        ]
    }

    fn built_in(
        name: &str,
        display_name: &str,
        description: &str,
        prompt: &str,
        tools: AgentTools,
    ) -> Self {
        Self {
            name: AgentName(name.to_owned()),
            display_name: display_name.to_owned(),
            origin: AgentOrigin::BuiltIn,
            description: description.to_owned(),
            prompt: prompt.to_owned(),
            tools,
            mcp_servers: Vec::new(),
            sites: Vec::new(),
            agents: Vec::new(),
        }
    }

    /// The definition the file at `path` holds, named for the file. Errors when the file
    /// cannot be read or breaks a rule of [`AgentFileIssue`] under `config`.
    fn from_file(path: &Path, config: &Config) -> Result<Self, AgentFileIssue> {
        let stem = path
            .file_stem()
            .map_or_default(|stem| stem.to_string_lossy().into_owned());
        let name = file_agent_name(&stem)?;
        let text = read_capped(path)?;
        let file: AgentFile = toml::from_str(&text).map_err(|error| AgentFileIssue::Parse {
            line: error_line(&text, &error),
            message: error.message().to_owned(),
        })?;
        Self::checked(name, AgentOrigin::File(path.to_path_buf()), file, config)
    }

    /// The definition `file` makes of the agent `name`. Errors when a key breaks a rule of
    /// [`AgentFileIssue`] under `config`; whether each of `agents` exists is not checked.
    fn checked(
        name: AgentName,
        origin: AgentOrigin,
        file: AgentFile,
        config: &Config,
    ) -> Result<Self, AgentFileIssue> {
        let description = file.description.trim().to_owned();
        if description.is_empty() {
            return Err(AgentFileIssue::BlankDescription);
        }
        let tools = match &file.tools {
            Some(names) => parse_tools(names)?,
            None => AgentTools::local(),
        };
        if tools.holds(AgentTool::Ui) && !config.tools.ui.enabled {
            return Err(AgentFileIssue::UiOff);
        }
        let sites = parse_sites(&file.sites)?;
        if !sites.is_empty() && !tools.holds(AgentTool::Web) {
            return Err(AgentFileIssue::SitesWithoutWeb);
        }
        let agents = parse_agents(&file.agents)?;
        match (tools.holds(AgentTool::Relay), agents.is_empty()) {
            (true, true) => return Err(AgentFileIssue::RelayWithoutAgents),
            (false, false) => return Err(AgentFileIssue::AgentsWithoutRelay),
            _ => {}
        }
        let display_name = match file.name.trim() {
            "" => name.as_str().to_owned(),
            display_name => display_name.to_owned(),
        };
        Ok(Self {
            name,
            display_name,
            origin,
            description,
            prompt: file.prompt.trim().to_owned(),
            tools,
            mcp_servers: parse_mcp_servers(file.mcp_servers, config)?,
            sites,
            agents,
        })
    }
}

/// Where a definition comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentOrigin {
    BuiltIn,
    File(PathBuf),
}

/// The tools a sub-agent holds, which decide what it reaches: `web` the network, `docs`
/// and `search` the index, `ui` the windows of the apps the user grants, a command that
/// reads files the inputs it is handed, and `relay` sub-agents of its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentTools(BTreeSet<AgentTool>);

impl AgentTools {
    /// Every tool that reaches nothing outside the agent's quarantine, which a file that
    /// sets no `tools` gets.
    pub fn local() -> Self {
        AgentTool::ALL
            .into_iter()
            .filter(|tool| tool.is_local())
            .collect()
    }

    fn desktop() -> Self {
        Self::local()
            .iter()
            .filter(|tool| *tool != AgentTool::Bash)
            .chain([AgentTool::Ui])
            .collect()
    }

    #[must_use]
    pub fn with(mut self, tool: AgentTool) -> Self {
        self.0.insert(tool);
        self
    }

    pub fn toggle(&mut self, tool: AgentTool) {
        if !self.0.remove(&tool) {
            self.0.insert(tool);
        }
    }

    pub fn holds(&self, tool: AgentTool) -> bool {
        self.0.contains(&tool)
    }

    pub fn iter(&self) -> impl Iterator<Item = AgentTool> {
        self.0.iter().copied()
    }

    /// Whether any reads a file, so the agent can be handed inputs.
    pub fn reads_files(&self) -> bool {
        self.iter().any(AgentTool::reads_files)
    }

    /// Whether any queries the document index, saved memories and past sessions.
    pub fn searches_index(&self) -> bool {
        self.holds(AgentTool::Docs) || self.holds(AgentTool::Search)
    }

    /// Whether any creates or changes a file in the agent's quarantine.
    pub fn makes_files(&self) -> bool {
        self.holds(AgentTool::Write) || self.holds(AgentTool::Bash)
    }
}

impl FromIterator<AgentTool> for AgentTools {
    fn from_iter<I: IntoIterator<Item = AgentTool>>(tools: I) -> Self {
        Self(tools.into_iter().collect())
    }
}

/// A tool an agent file may list: a command of the sub-agent's `run`, or `relay`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AgentTool {
    Bash,
    Cat,
    Docs,
    Echo,
    Grep,
    Head,
    Ls,
    /// The `relay` tool, which starts the agents the file's `agents` names.
    Relay,
    Search,
    Sort,
    Tail,
    Ui,
    Uniq,
    Wc,
    Web,
    Write,
}

impl AgentTool {
    pub const ALL: [Self; 16] = [
        Self::Bash,
        Self::Cat,
        Self::Docs,
        Self::Echo,
        Self::Grep,
        Self::Head,
        Self::Ls,
        Self::Relay,
        Self::Search,
        Self::Sort,
        Self::Tail,
        Self::Ui,
        Self::Uniq,
        Self::Wc,
        Self::Web,
        Self::Write,
    ];

    /// The name the tool is called by, and a file's `tools` lists it under.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bash => "bash",
            Self::Cat => "cat",
            Self::Docs => "docs",
            Self::Echo => "echo",
            Self::Grep => "grep",
            Self::Head => "head",
            Self::Ls => "ls",
            Self::Relay => "relay",
            Self::Search => "search",
            Self::Sort => "sort",
            Self::Tail => "tail",
            Self::Ui => "ui",
            Self::Uniq => "uniq",
            Self::Wc => "wc",
            Self::Web => "web",
            Self::Write => "write",
        }
    }

    fn is_local(self) -> bool {
        !matches!(
            self,
            Self::Docs | Self::Relay | Self::Search | Self::Ui | Self::Web
        )
    }

    fn reads_files(self) -> bool {
        matches!(
            self,
            Self::Bash
                | Self::Cat
                | Self::Grep
                | Self::Head
                | Self::Ls
                | Self::Sort
                | Self::Tail
                | Self::Uniq
                | Self::Wc
        )
    }
}

/// The sub-agents a daemon offers: the built-in definitions, then each file that was
/// accepted, by name; and why each other file was refused.
#[derive(Debug)]
pub struct AgentCatalog {
    pub agents: Vec<AgentSpec>,
    pub refused: Vec<AgentFileError>,
}

impl AgentCatalog {
    /// The `agents` directory beside the config file at `config_path`.
    pub fn dir_beside(config_path: &Path) -> PathBuf {
        config_path
            .parent()
            .unwrap_or(Path::new(""))
            .join(AGENTS_DIR)
    }

    /// The built-ins and the `.toml` files of `dir`, each checked against `config`. A
    /// missing directory holds no files; one that cannot be listed is itself refused.
    pub fn load(dir: &Path, config: &Config) -> Self {
        let mut catalog = Self {
            agents: AgentSpec::built_ins(config),
            refused: Vec::new(),
        };
        let files = match agent_files(dir) {
            Ok(files) => files,
            Err(source) => {
                catalog.refused.push(AgentFileError {
                    path: dir.to_path_buf(),
                    issue: AgentFileIssue::Read(source),
                });
                return catalog;
            }
        };
        for path in files {
            match AgentSpec::from_file(&path, config) {
                Ok(agent) => catalog.agents.push(agent),
                Err(issue) => catalog.refused.push(AgentFileError { path, issue }),
            }
        }
        catalog.refuse_unknown_agents();
        catalog
    }

    /// Refuses each file whose `agents` names an agent the catalog does not hold, until
    /// every name left is of an agent that loaded.
    fn refuse_unknown_agents(&mut self) {
        while let Some((index, unknown)) =
            self.agents.iter().enumerate().find_map(|(index, agent)| {
                let unknown = agent.agents.iter().find(|named| !self.holds(named))?;
                Some((index, unknown.as_str().to_owned()))
            })
        {
            let agent = self.agents.remove(index);
            if let AgentOrigin::File(path) = agent.origin {
                let issue = AgentFileIssue::UnknownAgent(unknown);
                self.refused.push(AgentFileError { path, issue });
            }
        }
    }

    fn holds(&self, name: &AgentName) -> bool {
        self.agents.iter().any(|agent| agent.name == *name)
    }

    /// Writes `file` as agent `name` to `<name>.toml` in `dir`, creating `dir`, and returns
    /// the path. `replacing`, the file the agent was read from, is removed when the name
    /// changed. Errors, writing nothing, as a load of `dir` would, or when the name is taken.
    pub fn store(
        dir: &Path,
        name: &str,
        file: &AgentFile,
        replacing: Option<&Path>,
        config: &Config,
    ) -> Result<PathBuf, AgentFileError> {
        let path = dir.join(format!("{name}.{AGENT_FILE_EXTENSION}"));
        let overwrites = replacing == Some(path.as_path());
        let stored = file_text(name, &path, file, config).and_then(|(agent, text)| {
            if !overwrites && path.exists() {
                return Err(AgentFileIssue::NameTaken);
            }
            Self::load(dir, config).check_agents_of(&agent, replacing)?;
            let renamed_from = replacing.filter(|_| !overwrites);
            write_agent_file(dir, &path, &text, renamed_from).map_err(AgentFileIssue::Write)
        });
        match stored {
            Ok(()) => Ok(path),
            Err(issue) => Err(AgentFileError { path, issue }),
        }
    }

    /// Errors when `agent`, stored in place of the file at `replacing`, would name an agent
    /// that is neither itself nor another the catalog holds.
    fn check_agents_of(
        &self,
        agent: &AgentSpec,
        replacing: Option<&Path>,
    ) -> Result<(), AgentFileIssue> {
        let stays = |other: &&AgentSpec| match (&other.origin, replacing) {
            (AgentOrigin::File(path), Some(replaced)) => path != replaced,
            _ => true,
        };
        let unknown = agent.agents.iter().find(|named| {
            **named != agent.name
                && !self
                    .agents
                    .iter()
                    .filter(stays)
                    .any(|other| other.name == **named)
        });
        match unknown {
            Some(unknown) => Err(AgentFileIssue::UnknownAgent(unknown.as_str().to_owned())),
            None => Ok(()),
        }
    }
}

/// An agent file's keys as written.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentFile {
    /// What lists show the agent as; empty shows the file's name.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    pub description: String,
    /// Unset gives every tool that reaches nothing outside the agent's quarantine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<String>>,
    /// The agents it may start; needs `relay` in `tools`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub agents: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mcp_servers: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sites: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub prompt: String,
}

/// The `.toml` files directly in `dir`, sorted by path; none when `dir` does not exist.
fn agent_files(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut files = entries
        .map(|entry| entry.map(|entry| entry.path()))
        .filter(|path| {
            path.as_ref().map_or(true, |path| {
                path.extension()
                    .is_some_and(|extension| extension == AGENT_FILE_EXTENSION)
            })
        })
        .collect::<io::Result<Vec<_>>>()?;
    files.sort();
    Ok(files)
}

/// `name` as the name of an agent a file defines, which no built-in has.
fn file_agent_name(name: &str) -> Result<AgentName, AgentFileIssue> {
    let parsed = AgentName::parse(name).ok_or_else(|| AgentFileIssue::InvalidName {
        name: name.to_owned(),
    })?;
    let built_in = AgentSpec::shipped()
        .iter()
        .any(|built_in| built_in.name == parsed);
    if built_in || name == FORK_AGENT_NAME {
        return Err(AgentFileIssue::BuiltInName(name.to_owned()));
    }
    Ok(parsed)
}

/// The agent `file` defines as `name` at `path`, and the text of that file, its prompt
/// closed by a line break. Errors when a load of that file would under `config`.
fn file_text(
    name: &str,
    path: &Path,
    file: &AgentFile,
    config: &Config,
) -> Result<(AgentSpec, String), AgentFileIssue> {
    let name = file_agent_name(name)?;
    let origin = AgentOrigin::File(path.to_path_buf());
    let agent = AgentSpec::checked(name, origin, file.clone(), config)?;
    let written = AgentFile {
        description: agent.description.clone(),
        prompt: match agent.prompt.as_str() {
            "" => String::new(),
            prompt => format!("{prompt}\n"),
        },
        ..file.clone()
    };
    let text = toml::to_string(&written).map_err(AgentFileIssue::Serialize)?;
    let bytes = u64::try_from(text.len()).unwrap_or(u64::MAX);
    if bytes > MAX_AGENT_FILE_BYTES {
        return Err(AgentFileIssue::TooLarge { bytes });
    }
    Ok((agent, text))
}

fn write_agent_file(
    dir: &Path,
    path: &Path,
    text: &str,
    renamed_from: Option<&Path>,
) -> io::Result<()> {
    DirBuilder::new()
        .recursive(true)
        .mode(CONFIG_DIR_MODE)
        .create(dir)?;
    replace_private_file(path, text.as_bytes())?;
    renamed_from.map_or(Ok(()), fs::remove_file)
}

/// The text of the regular file at `path`, refused past [`MAX_AGENT_FILE_BYTES`].
fn read_capped(path: &Path) -> Result<String, AgentFileIssue> {
    let (file, bytes) = open_regular(path).map_err(AgentFileIssue::Read)?;
    if bytes > MAX_AGENT_FILE_BYTES {
        return Err(AgentFileIssue::TooLarge { bytes });
    }
    let mut text = String::new();
    file.take(MAX_AGENT_FILE_BYTES)
        .read_to_string(&mut text)
        .map_err(AgentFileIssue::Read)?;
    Ok(text)
}

/// The line of `text` that `error` points at.
fn error_line(text: &str, error: &toml::de::Error) -> Option<usize> {
    error
        .span()
        .and_then(|span| text.get(..span.start))
        .map(|before| before.matches('\n').count() + 1)
}

fn parse_tools(names: &[String]) -> Result<AgentTools, AgentFileIssue> {
    names
        .iter()
        .map(|name| {
            AgentTool::ALL
                .into_iter()
                .find(|tool| tool.as_str() == name)
                .ok_or_else(|| AgentFileIssue::UnknownTool(name.clone()))
        })
        .collect()
}

fn parse_mcp_servers(
    names: Vec<String>,
    config: &Config,
) -> Result<Vec<McpServerName>, AgentFileIssue> {
    names
        .into_iter()
        .map(|name| {
            config
                .mcp
                .servers
                .iter()
                .map(|server| &server.name)
                .find(|server| server.as_str() == name)
                .cloned()
                .ok_or(AgentFileIssue::UnknownMcpServer(name))
        })
        .collect()
}

/// `names` as agent names, each once; one that no agent could have names none that exists.
fn parse_agents(names: &[String]) -> Result<Vec<AgentName>, AgentFileIssue> {
    let mut agents = Vec::with_capacity(names.len());
    for name in names {
        let agent =
            AgentName::parse(name).ok_or_else(|| AgentFileIssue::UnknownAgent(name.clone()))?;
        if !agents.contains(&agent) {
            agents.push(agent);
        }
    }
    Ok(agents)
}

fn parse_sites(sites: &[String]) -> Result<Vec<String>, AgentFileIssue> {
    sites
        .iter()
        .map(|site| {
            normalized_host_name(site).ok_or_else(|| AgentFileIssue::NotAHost(site.clone()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const REVIEWER: &str = "\
        name = \"Rust Review\"\n\
        description = \"For reviewing Rust changes against my checklist.\"\n\
        tools = [\"cat\", \"grep\", \"web\"]\n\
        sites = [\"Docs.RS\"]\n\
        prompt = '''\n\
        You review Rust changes.\n\
        Match paths with \\.rs$ only.\n\
        '''\n";

    /// What loading a directory holding `text` as `<name>.toml` gives for that file.
    fn loaded(name: &str, text: &str) -> Result<AgentSpec, AgentFileIssue> {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join(format!("{name}.toml")), text).unwrap();
        fs::write(dir.path().join("README.md"), "not an agent").unwrap();
        let mut catalog = AgentCatalog::load(dir.path(), &Config::default());
        assert_eq!(
            catalog.agents.len() + catalog.refused.len(),
            AgentSpec::built_ins(&Config::default()).len() + 1
        );
        match catalog.refused.pop() {
            Some(refused) => Err(refused.issue),
            None => Ok(catalog.agents.pop().unwrap()),
        }
    }

    fn with_keys(keys: &str) -> String {
        format!("description = \"d\"\n{keys}\n")
    }

    #[test]
    fn a_valid_file_loads_after_the_built_ins_with_every_field() {
        let agent = loaded("rust_review", REVIEWER).unwrap();

        assert_eq!(agent.name.as_str(), "rust_review");
        assert_eq!(agent.display_name, "Rust Review");
        assert!(matches!(agent.origin, AgentOrigin::File(_)));
        assert_eq!(
            agent.description,
            "For reviewing Rust changes against my checklist."
        );
        assert_eq!(
            agent.prompt,
            "You review Rust changes.\nMatch paths with \\.rs$ only."
        );
        let tools: Vec<AgentTool> = agent.tools.iter().collect();
        assert_eq!(tools, [AgentTool::Cat, AgentTool::Grep, AgentTool::Web]);
        assert_eq!(agent.sites, ["docs.rs"]);
    }

    #[test]
    fn a_file_that_sets_no_tools_reaches_nothing_outside_its_quarantine() {
        let agent = loaded("plain", &with_keys("")).unwrap();

        assert!(agent.tools.reads_files() && agent.tools.makes_files());
        let reaches_out = [
            AgentTool::Web,
            AgentTool::Docs,
            AgentTool::Search,
            AgentTool::Relay,
            AgentTool::Ui,
        ]
        .into_iter()
        .any(|tool| agent.tools.holds(tool));
        assert!(!reaches_out, "{:?}", agent.tools);
    }

    #[test]
    fn a_stored_agent_loads_as_written_and_a_refused_one_writes_nothing() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("agents");
        let config = Config::default();
        let file: AgentFile = toml::from_str(REVIEWER).unwrap();

        let path = AgentCatalog::store(&dir, "rust_review", &file, None, &config).unwrap();
        let taken = AgentCatalog::store(&dir, "rust_review", &file, None, &config);
        assert!(matches!(
            taken.map_err(|refused| refused.issue),
            Err(AgentFileIssue::NameTaken)
        ));
        let unknown = AgentFile {
            tools: Some(vec!["curl".to_owned()]),
            ..file.clone()
        };
        let refused = AgentCatalog::store(&dir, "other", &unknown, None, &config);
        assert!(matches!(
            refused.map_err(|refused| refused.issue),
            Err(AgentFileIssue::UnknownTool(_))
        ));
        let renamed = AgentCatalog::store(&dir, "reviewer", &file, Some(&path), &config).unwrap();

        let catalog = AgentCatalog::load(&dir, &config);
        assert!(catalog.refused.is_empty(), "{:?}", catalog.refused);
        let [stored] = &catalog.agents[AgentSpec::built_ins(&config).len()..] else {
            panic!("one file must be left: {:?}", catalog.agents);
        };
        assert_eq!(stored.name.as_str(), "reviewer");
        assert_eq!(stored.origin, AgentOrigin::File(renamed));
        assert_eq!(
            stored.prompt,
            "You review Rust changes.\nMatch paths with \\.rs$ only."
        );
        assert_eq!(stored.sites, ["docs.rs"]);
    }

    #[test]
    fn an_identifier_made_from_a_display_name_is_always_a_valid_agent_name() {
        let identifier = |display_name: &str| {
            let name = AgentName::from_display_name(display_name)?;
            assert_eq!(AgentName::parse(name.as_str()).as_ref(), Some(&name));
            Some(name.0)
        };

        assert_eq!(identifier("Rust Review").as_deref(), Some("rust_review"));
        assert_eq!(
            identifier("  C++ / code-review (v2)! ").as_deref(),
            Some("c_code_review_v2")
        );
        assert_eq!(
            identifier("3D Printing").as_deref(),
            Some("agent_3d_printing")
        );
        assert_eq!(identifier("Café").as_deref(), Some("caf"));
        assert_eq!(identifier("rust_review").as_deref(), Some("rust_review"));
        let cut = identifier(&format!("{} b", "a".repeat(MAX_AGENT_NAME_BYTES - 1))).unwrap();
        assert_eq!(cut, "a".repeat(MAX_AGENT_NAME_BYTES - 1));
        assert_eq!(identifier(" -- "), None);
        assert_eq!(identifier("日本語"), None);
    }

    #[test]
    fn a_missing_directory_holds_only_the_built_ins() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::default();

        let catalog = AgentCatalog::load(&dir.path().join("agents"), &config);

        assert_eq!(catalog.agents, AgentSpec::built_ins(&config));
        assert!(catalog.refused.is_empty());
    }

    #[test]
    fn ui_is_held_only_while_it_is_on() {
        let mut config = Config::default();
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("clicker.toml"),
            with_keys("tools = [\"ui\"]"),
        )
        .unwrap();
        let holders = |config: &Config| -> Vec<String> {
            AgentCatalog::load(dir.path(), config)
                .agents
                .iter()
                .filter(|agent| agent.tools.holds(AgentTool::Ui))
                .map(|agent| agent.name.as_str().to_owned())
                .collect()
        };

        assert!(holders(&config).is_empty());
        let off = AgentCatalog::load(dir.path(), &config);
        assert!(matches!(
            off.refused.as_slice(),
            [AgentFileError {
                issue: AgentFileIssue::UiOff,
                ..
            }]
        ));
        assert!(matches!(
            loaded("desktop", &with_keys("")),
            Err(AgentFileIssue::BuiltInName(name)) if name == DESKTOP_AGENT_NAME
        ));

        config.tools.ui.enabled = true;
        assert_eq!(holders(&config), [DESKTOP_AGENT_NAME, "clicker"]);
    }

    #[test]
    fn a_file_is_refused_for_its_name_or_its_shape() {
        let valid = with_keys("");
        assert!(matches!(
            loaded("Rust-Review", &valid),
            Err(AgentFileIssue::InvalidName { name }) if name == "Rust-Review"
        ));
        assert!(matches!(
            loaded("web_research", &valid),
            Err(AgentFileIssue::BuiltInName(name)) if name == "web_research"
        ));
        assert!(matches!(
            loaded("blank", "description = \" \"\n"),
            Err(AgentFileIssue::BlankDescription)
        ));
        let prose = loaded("prose", "You review Rust changes.\n");
        assert!(
            matches!(&prose, Err(AgentFileIssue::Parse { line: Some(1), .. })),
            "{prose:?}"
        );
        let mistyped = loaded("mistyped", &with_keys("tols = [\"web\"]"));
        assert!(
            matches!(
                &mistyped,
                Err(AgentFileIssue::Parse { line: Some(2), message })
                    if message.contains("tols")
            ),
            "{mistyped:?}"
        );
    }

    #[test]
    fn a_file_is_refused_for_what_it_names_that_does_not_exist() {
        let refused = |keys: &str| loaded("agent", &with_keys(keys));
        assert!(matches!(
            refused("tools = [\"cat\", \"curl\"]"),
            Err(AgentFileIssue::UnknownTool(name)) if name == "curl"
        ));
        assert!(matches!(
            refused("mcp_servers = [\"github\"]"),
            Err(AgentFileIssue::UnknownMcpServer(name)) if name == "github"
        ));
        assert!(matches!(
            refused("tools = [\"web\"]\nsites = [\"https://docs.rs/\"]"),
            Err(AgentFileIssue::NotAHost(site)) if site == "https://docs.rs/"
        ));
        assert!(matches!(
            refused("tools = [\"cat\"]\nsites = [\"docs.rs\"]"),
            Err(AgentFileIssue::SitesWithoutWeb)
        ));
        assert!(matches!(
            refused("tools = [\"cat\", \"relay\"]"),
            Err(AgentFileIssue::RelayWithoutAgents)
        ));
        assert!(matches!(
            refused("tools = [\"cat\"]\nagents = [\"file_review\"]"),
            Err(AgentFileIssue::AgentsWithoutRelay)
        ));
        assert!(matches!(
            refused("tools = [\"relay\"]\nagents = [\"fork\"]"),
            Err(AgentFileIssue::UnknownAgent(name)) if name == "fork"
        ));
    }

    #[test]
    fn the_agents_a_file_may_start_are_checked_once_every_file_is_read() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::default();
        let starting = |agents: &str| with_keys(&format!("tools = [\"relay\"]\nagents = {agents}"));
        let files = [
            ("helper", with_keys("")),
            ("leans", starting("[\"orphan\"]")),
            ("orphan", starting("[\"gone\"]")),
            (
                "splitter",
                starting("[\"splitter\", \"file_review\", \"helper\", \"helper\"]"),
            ),
        ];
        for (name, text) in &files {
            fs::write(dir.path().join(format!("{name}.toml")), text).unwrap();
        }

        let catalog = AgentCatalog::load(dir.path(), &config);

        let [helper, splitter] = &catalog.agents[AgentSpec::built_ins(&config).len()..] else {
            panic!("two files must load: {:?}", catalog.agents);
        };
        assert_eq!(helper.name.as_str(), "helper");
        let started: Vec<&str> = splitter.agents.iter().map(AgentName::as_str).collect();
        assert_eq!(started, ["splitter", "file_review", "helper"]);
        let refused: Vec<(&str, &AgentFileIssue)> = catalog
            .refused
            .iter()
            .map(|refused| {
                let name = refused.path.file_stem().and_then(|stem| stem.to_str());
                (name.unwrap(), &refused.issue)
            })
            .collect();
        assert!(
            matches!(
                refused.as_slice(),
                [
                    ("orphan", AgentFileIssue::UnknownAgent(gone)),
                    ("leans", AgentFileIssue::UnknownAgent(orphan)),
                ] if gone == "gone" && orphan == "orphan"
            ),
            "{refused:?}"
        );

        let AgentOrigin::File(path) = &splitter.origin else {
            panic!("{:?}", splitter.origin);
        };
        let file: AgentFile = toml::from_str(&files[3].1).unwrap();
        let renamed = AgentCatalog::store(dir.path(), "divider", &file, Some(path), &config);
        assert!(matches!(
            renamed.map_err(|refused| refused.issue),
            Err(AgentFileIssue::UnknownAgent(name)) if name == "splitter"
        ));
        assert!(path.exists() && !dir.path().join("divider.toml").exists());
        AgentCatalog::store(dir.path(), "splitter", &file, Some(path), &config).unwrap();
    }
}
