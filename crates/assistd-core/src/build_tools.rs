//! `build_tools`: assembles the tool registries from config and the subsystem handles.

use std::fs::{DirBuilder, DirEntry, Permissions};
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use thiserror::Error;
use tokio::sync::watch;
use tracing::warn;

use assistd_accessibility::AccessibilityClient;
use assistd_config::{
    AgentSpec, BashSandboxMode, Config, McpStdioTransport, McpTransport, NoDefaultDirError,
    WritablePath,
};
use assistd_embed::EmbedderHandle;
use assistd_memory::{SemanticStore, SessionId};
use assistd_search::{SearchError, SearxngClient};
use assistd_tools::{
    APPROVALS_FILE, APPROVED_APP_WINDOWS_FILE, APPROVED_APPS_FILE, APPROVED_HOSTS_FILE,
    APPROVED_MCP_TOOLS_FILE, ActionCheck, Allowlist, AllowlistError, ApprovalGate, Approvals,
    CommandRegistry, ConfirmationGate, MemoryOps, OpenPrompts, OutputCap, PinnedApprovalGate,
    PinnedApprovals, PresentSpec, Protected, RememberTool, RunTool, SandboxError, SandboxInfo,
    SandboxRequest, SharedDirs, StandingApprovals, ToolRegistry, ToolSandbox, VisionGate,
    commands::{
        BashCommand, BashPolicyCfg, DocsCommand, LaunchEnv, SavedSessions, ScreenshotCommand,
        SearchCommand, Searched, SeeCommand, UiApprovals, WebCommand, WmCommand, WriteCommand,
        WritePolicyCfg, register_readers,
    },
    presentation::is_spill_file_name,
    probe_sandbox,
};
use assistd_utils::child_server::ChildServerStatus;
use assistd_utils::path::expand_tilde_from_env;
use assistd_utils::readiness::ReadinessCell;
use assistd_wm::Abilities;

use crate::agent::OfferedAgents;
use crate::orchestration::{AnswerDirs, RelayDeps, RelayPolicy, UiParts};
use crate::planner::{PlanModeTool, PlanningTools};
use crate::raise::RaiseTool;
use crate::relay::RelayTool;
use crate::scratch;

/// Mode for the spill and scratch directories and any parents created for
/// them.
pub(crate) const OVERFLOW_DIR_MODE: u32 = 0o700;

/// Why [`build_tools`] could not assemble the tool registry.
#[derive(Debug, Error)]
pub enum BuildToolsError {
    #[error(transparent)]
    NoDefaultDir(#[from] NoDefaultDirError),

    #[error("failed to clear tools.output.overflow_dir {}: {source}", path.display())]
    ClearOverflowDir {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to create tools.output.overflow_dir {}: {source}", path.display())]
    CreateOverflowDir {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to create tools.scratch.dir {}: {source}", path.display())]
    CreateScratchDir {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error(transparent)]
    Sandbox(#[from] SandboxError),

    #[error("config file {} has no directory", path.display())]
    ConfigDir { path: PathBuf },

    #[error(transparent)]
    Allowlist(#[from] AllowlistError),

    #[error(
        "tools.write.writable_paths contains no resolvable directories; \
         fix ~/.config/assistd/config.toml"
    )]
    NoWritablePaths,

    #[error(transparent)]
    SearchClient(#[from] SearchError),
}

/// Subsystem handles [`build_tools`] wires into the tool registry.
#[derive(Debug)]
pub struct BuildToolsDeps<'a> {
    pub config: &'a Config,
    /// The file `config` was loaded from; its directory holds the
    /// allowlist approvals and is protected from commands.
    pub config_path: &'a Path,
    pub overflow_dir: PathBuf,
    /// The sandbox from [`probe_tool_sandbox`] that subprocesses run in.
    pub sandbox: Arc<SandboxInfo>,
    pub confirmation_gate: Arc<dyn ConfirmationGate>,
    pub vision_gate: Arc<VisionGate>,
    pub memory_ops: Arc<MemoryOps>,
    pub embedder: Arc<EmbedderHandle>,
    pub semantic: Arc<dyn SemanticStore>,
    /// The active session, whose messages still in context `search` excludes.
    pub current_session: watch::Receiver<SessionId>,
    pub compositor: Abilities,
    /// The accessibility bus `ui` reads windows over; `None` leaves sub-agents without `ui`.
    pub accessibility: Option<Arc<AccessibilityClient>>,
    /// Counts the prompts the user has yet to answer; `ui` acts only while there are none.
    pub open_prompts: OpenPrompts,
    /// Readiness of the SearXNG instance `web search` goes through.
    pub web_search: Arc<ReadinessCell<ChildServerStatus>>,
    pub relay: RelayDeps,
    /// The kinds of sub-agent `relay` offers.
    pub agents: Vec<AgentSpec>,
    /// The MCP tools approved with "always allow", which a plan's actions are checked against.
    pub mcp_approvals: PinnedApprovalGate,
}

/// The registries [`build_tools`] assembles.
#[derive(Debug)]
pub struct BuiltTools {
    /// What ordinary turns are offered.
    pub registry: Arc<ToolRegistry>,
    pub planning: PlanningTools,
    /// The sub-agents the registry's `relay` runs.
    pub sub_agents: OfferedAgents,
}

/// The tool sandbox for `config` (config dirs, the canonical `own_dirs`, `answers` and the
/// configured child programs read-only, scratch and spill dirs shared), or why the model gets no tools. Creates the
/// scratch dir; errors if it or a config dir cannot be set up, or a required `bwrap` is missing.
pub fn probe_tool_sandbox(
    config: &Config,
    config_path: &Path,
    own_dirs: &[PathBuf],
    answers: &AnswerDirs,
) -> Result<ToolSandbox, BuildToolsError> {
    let config_dir = canonical_config_dir(config_path)?;
    let scratch = scratch::prepare(&config.tools.scratch)?;
    Ok(probe_sandbox(
        sandbox_request(config.tools.bash.sandbox),
        config.tools.bash.bwrap_extra_args.clone(),
        Protected {
            dirs: [
                &[config_dir, agents_config_dir(config_path)?],
                own_dirs,
                &[answers.read_host.clone(), answers.host_free.clone()],
            ]
            .concat(),
            host_free: vec![answers.host_free.clone()],
            sockets: vec![assistd_ipc::socket_path()],
            programs: child_programs(config),
        },
        SharedDirs {
            scratch: Some(scratch.dir),
            scratch_cap: scratch.cap,
            read_only: vec![config.tools.output.resolved_overflow_dir()?],
        },
    )?)
}

/// The programs `config` names for the daemon to start, those of disabled features included,
/// since enabling one later starts what is there by then.
fn child_programs(config: &Config) -> Vec<PathBuf> {
    let servers = [
        config.model.server_binary.as_str(),
        config.search.command.program(),
    ];
    let mcp_servers = config
        .mcp
        .servers
        .iter()
        .filter_map(|server| match &server.transport {
            McpTransport::Stdio(stdio) => Some(mcp_programs(stdio)),
            McpTransport::Http(_) => None,
        })
        .flatten();
    servers
        .into_iter()
        .map(PathBuf::from)
        .chain(mcp_servers)
        .collect()
}

/// The command of `stdio`, or, for a bare name looked up on a `PATH` of the server's own, every
/// path there it may be found at, since a program put in an earlier directory would win.
fn mcp_programs(stdio: &McpStdioTransport) -> Vec<PathBuf> {
    let is_bare_name = stdio.command.components().count() == 1;
    match stdio.env.get("PATH").filter(|_| is_bare_name) {
        Some(server_path) => std::env::split_paths(server_path)
            .filter(|dir| !dir.as_os_str().is_empty())
            .map(|dir| dir.join(&stdio.command))
            .collect(),
        None => vec![stdio.command.clone()],
    }
}

/// The MCP tools approved with "always allow", kept beside the config file. Errors when
/// the config directory cannot be resolved or the approvals file cannot be read.
pub fn mcp_tool_approvals(config_path: &Path) -> Result<PinnedApprovals, BuildToolsError> {
    let config_dir = canonical_config_dir(config_path)?;
    Ok(PinnedApprovals::load(
        config_dir.join(APPROVED_MCP_TOOLS_FILE),
    )?)
}

/// The cap on what a tool call returns, its overflow spilled into `overflow_dir`.
fn output_cap(config: &Config, overflow_dir: PathBuf) -> Arc<OutputCap> {
    Arc::new(OutputCap::new(PresentSpec::from_config(
        &config.tools.output,
        overflow_dir,
    )))
}

/// Assemble the tool registry: the built-in commands behind `run`, `docs` among them only
/// with `documents.enabled` and `search` with that or `memory.enabled`, `relay`, whose
/// sub-agents alone get `ui`, `raise` and, with `memory.enabled`, `remember`; and beside it
/// the planning registry. Removes earlier spill files from [`BuildToolsDeps::overflow_dir`].
pub fn build_tools(deps: BuildToolsDeps<'_>) -> Result<BuiltTools, BuildToolsError> {
    let BuildToolsDeps {
        config,
        config_path,
        overflow_dir,
        sandbox,
        confirmation_gate,
        vision_gate,
        memory_ops,
        embedder,
        semantic,
        current_session,
        compositor,
        accessibility,
        open_prompts,
        web_search,
        relay,
        agents,
        mcp_approvals,
    } = deps;

    clear_overflow_dir(&overflow_dir)?;
    let config_dir = canonical_config_dir(config_path)?;
    let scratch_dir = sandbox.shared.scratch.clone();
    let (bash_cfg, write_cfg) = file_policies(config, &config_dir, &sandbox)?;

    let (search, approved_hosts) = web_access(config, &config_dir, &confirmation_gate, web_search)?;
    let (approved, checks) = action_checks(
        &config_dir,
        &sandbox,
        &bash_cfg,
        &approved_hosts,
        mcp_approvals,
    )?;
    let output_cap = output_cap(config, overflow_dir);
    let stored_text = StoredText {
        config,
        embedder: &embedder,
        semantic: &semantic,
        sessions: SavedSessions {
            transcripts: Arc::clone(&memory_ops.transcripts),
            current: current_session,
        },
        output_cap: &output_cap,
    };
    let planning = planning_tools(PlanningToolDeps {
        commands: planning_commands(PlanningCommandDeps {
            bash_cfg: Arc::clone(&bash_cfg),
            approved_hosts: approved_hosts.clone(),
            sandbox: Arc::clone(&sandbox),
            confirmation_gate: Arc::clone(&confirmation_gate),
            search: search.clone(),
            docs: stored_text.docs_command(),
            stored_search: stored_text.search_command(),
        }),
        output_cap: Arc::clone(&output_cap),
        scratch_dir: scratch_dir.as_deref(),
        checks,
    });
    let relay = RelayTool::new(
        relay,
        RelayPolicy {
            sandbox: Arc::clone(&sandbox),
            bash: Arc::clone(&bash_cfg),
            gate: Arc::clone(&confirmation_gate),
            hosts: approved_hosts.clone(),
            search: search.clone(),
            docs: stored_text.docs_command(),
            stored_search: stored_text.search_command(),
            output: config.tools.output.clone(),
            vision: Arc::clone(&vision_gate),
            ui: accessibility.map(|client| UiParts {
                client,
                compositor: compositor.clone(),
                approved: ui_approvals(&approved),
                open_prompts,
            }),
        },
        agents,
    );
    let sub_agents = relay.offered_agents();
    let commands = builtin_commands(BuiltinCommandDeps {
        bash_cfg,
        write_cfg,
        approved_hosts,
        approved_apps: approved.apps,
        sandbox,
        confirmation_gate,
        vision_gate,
        compositor,
        launch_env: launch_env(config),
        search,
        docs: stored_text.docs_command(),
        stored_search: stored_text.search_command(),
    });

    let run = run_tool(commands, &output_cap, scratch_dir.as_deref());
    let remember = config.memory.enabled.then(|| RememberTool::new(memory_ops));
    Ok(BuiltTools {
        registry: Arc::new(main_registry(run, relay, remember, output_cap)),
        planning,
        sub_agents,
    })
}

fn ui_approvals(approved: &StandingApprovals) -> UiApprovals {
    UiApprovals {
        windows: Arc::clone(&approved.app_windows),
        launches: Arc::clone(&approved.apps),
    }
}

fn main_registry(
    run: RunTool,
    relay: RelayTool,
    remember: Option<RememberTool>,
    output_cap: Arc<OutputCap>,
) -> ToolRegistry {
    let mut tools = ToolRegistry::with_output_cap(output_cap);
    tools.register(run);
    tools.register(relay);
    tools.register(RaiseTool);
    if let Some(remember) = remember {
        tools.register(remember);
    }
    tools
}

/// What the commands over stored text are built from.
struct StoredText<'a> {
    config: &'a Config,
    embedder: &'a Arc<EmbedderHandle>,
    semantic: &'a Arc<dyn SemanticStore>,
    sessions: SavedSessions,
    output_cap: &'a OutputCap,
}

impl StoredText<'_> {
    /// `docs` over the document index, its results sized to fit the output cap;
    /// `None` unless `documents.enabled`.
    fn docs_command(&self) -> Option<DocsCommand> {
        self.config
            .documents
            .enabled
            .then(|| DocsCommand::new(self.semantic.clone(), self.output_cap.spec()))
    }

    /// `search` over sessions and memories with `memory.enabled` and over documents
    /// with `documents.enabled`; `None` when both are off.
    fn search_command(&self) -> Option<SearchCommand> {
        let sessions = self.config.memory.enabled.then(|| self.sessions.clone());
        let searched = Searched::enabled(sessions, self.config.documents.enabled)?;
        Some(SearchCommand::new(
            Arc::clone(self.embedder),
            self.semantic.clone(),
            searched,
            self.config.embedding.top_k.get() as usize,
            self.output_cap.spec(),
        ))
    }
}

/// The standing approvals, those of apps loaded from `config_dir`, and the checks a plan's
/// actions face: the sandbox's programs, and the approvals and edit scope that let an action
/// run unasked.
fn action_checks(
    config_dir: &Path,
    sandbox: &SandboxInfo,
    bash_cfg: &BashPolicyCfg,
    hosts: &ApprovalGate,
    mcp_tools: PinnedApprovalGate,
) -> Result<(StandingApprovals, ActionCheck), BuildToolsError> {
    let load = |file: &str| Approvals::load(config_dir.join(file)).map(Arc::new);
    let standing = StandingApprovals {
        programs: Arc::clone(&bash_cfg.allowlist),
        hosts: hosts.clone(),
        apps: load(APPROVED_APPS_FILE)?,
        app_windows: load(APPROVED_APP_WINDOWS_FILE)?,
        mcp_tools,
        edit_scope: bash_cfg.edit_scope.clone(),
    };
    let checks = ActionCheck::new(sandbox.search_path(), Some(standing.clone()));
    Ok((standing, checks))
}

/// The `bash` and `write` policies: `config_dir` protected, `write` refusing every
/// directory the sandbox protects, and the sandbox's scratch directory writable.
fn file_policies(
    config: &Config,
    config_dir: &Path,
    sandbox: &SandboxInfo,
) -> Result<(Arc<BashPolicyCfg>, Arc<WritePolicyCfg>), BuildToolsError> {
    let protected_dirs = vec![config_dir.to_path_buf()];
    let allowlist = Allowlist::load(sandbox.search_path(), config_dir.join(APPROVALS_FILE))?;
    let scratch_dir = sandbox.shared.scratch.clone();
    let writable_paths: Vec<PathBuf> =
        resolve_writable_paths(config.tools.write.writable_paths.as_slice())
            .into_iter()
            .chain(scratch_dir.clone())
            .collect();
    let bash_cfg = Arc::new(BashPolicyCfg {
        timeout: Duration::from_secs(config.tools.bash.timeout_secs.get()),
        allowlist: Arc::new(allowlist),
        protected: protected_dirs.clone(),
        scratch: scratch_dir,
        edit_scope: writable_paths.clone(),
    });
    let write_cfg = Arc::new(
        WritePolicyCfg::new(writable_paths)
            .ok_or(BuildToolsError::NoWritablePaths)?
            .protecting([protected_dirs, sandbox.protected.dirs.clone()].concat()),
    );
    Ok((bash_cfg, write_cfg))
}

/// The SearXNG client `web search` uses, if search is on, and the gate for web hosts.
fn web_access(
    config: &Config,
    config_dir: &Path,
    gate: &Arc<dyn ConfirmationGate>,
    web_search: Arc<ReadinessCell<ChildServerStatus>>,
) -> Result<(Option<SearxngClient>, ApprovalGate), BuildToolsError> {
    let search = config
        .search
        .enabled
        .then(|| SearxngClient::new(config.search.listen_addr(), web_search))
        .transpose()?;
    let approved_hosts = ApprovalGate::new(
        Arc::clone(gate),
        Arc::new(Approvals::load(config_dir.join(APPROVED_HOSTS_FILE))?),
    );
    Ok((search, approved_hosts))
}

pub(crate) struct PlanningToolDeps<'a> {
    pub(crate) commands: CommandRegistry,
    pub(crate) output_cap: Arc<OutputCap>,
    pub(crate) scratch_dir: Option<&'a Path>,
    pub(crate) checks: ActionCheck,
}

/// `run` over `commands`, reporting refusals as [`PlanModeTool`] does.
pub(crate) fn planning_tools(deps: PlanningToolDeps<'_>) -> PlanningTools {
    let PlanningToolDeps {
        commands,
        output_cap,
        scratch_dir,
        checks,
    } = deps;
    let run = RunTool::new(Arc::new(commands), Arc::clone(&output_cap));
    let mut registry = ToolRegistry::with_output_cap(output_cap);
    registry.register(PlanModeTool::new(match scratch_dir {
        Some(scratch_dir) => run.with_scratch_dir(scratch_dir),
        None => run,
    }));
    PlanningTools {
        registry: Arc::new(registry),
        checks,
    }
}

pub(crate) struct PlanningCommandDeps {
    pub(crate) bash_cfg: Arc<BashPolicyCfg>,
    pub(crate) approved_hosts: ApprovalGate,
    pub(crate) sandbox: Arc<SandboxInfo>,
    pub(crate) confirmation_gate: Arc<dyn ConfirmationGate>,
    pub(crate) search: Option<SearxngClient>,
    pub(crate) docs: Option<DocsCommand>,
    pub(crate) stored_search: Option<SearchCommand>,
}

/// The commands of a planning turn: the readers, `web`, `docs` and `search` when given, and `bash`, with no
/// "always allow" approvals, so a script or text program run unasked is read-only by its own class.
pub(crate) fn planning_commands(deps: PlanningCommandDeps) -> CommandRegistry {
    let PlanningCommandDeps {
        bash_cfg,
        approved_hosts,
        sandbox,
        confirmation_gate,
        search,
        docs,
        stored_search,
    } = deps;
    let unapproved = BashPolicyCfg {
        allowlist: Arc::new(Allowlist::unsaved(sandbox.search_path())),
        ..BashPolicyCfg::clone(&bash_cfg)
    };
    let unapproved = Arc::new(unapproved);
    let mut commands = CommandRegistry::new();
    register_readers(&mut commands, &unapproved, &sandbox, &confirmation_gate);
    commands.register(WebCommand::new(approved_hosts, search));
    if let Some(docs) = docs {
        commands.register(docs);
    }
    if let Some(stored_search) = stored_search {
        commands.register(stored_search);
    }
    commands.register(BashCommand::new(unapproved, sandbox, confirmation_gate));
    commands
}

struct BuiltinCommandDeps {
    bash_cfg: Arc<BashPolicyCfg>,
    write_cfg: Arc<WritePolicyCfg>,
    approved_hosts: ApprovalGate,
    approved_apps: Arc<Approvals>,
    sandbox: Arc<SandboxInfo>,
    confirmation_gate: Arc<dyn ConfirmationGate>,
    vision_gate: Arc<VisionGate>,
    compositor: Abilities,
    launch_env: LaunchEnv,
    search: Option<SearxngClient>,
    docs: Option<DocsCommand>,
    stored_search: Option<SearchCommand>,
}

fn launch_env(config: &Config) -> LaunchEnv {
    if config.tools.ui.enabled {
        LaunchEnv::Accessible
    } else {
        LaunchEnv::Inherited
    }
}

fn builtin_commands(deps: BuiltinCommandDeps) -> CommandRegistry {
    let BuiltinCommandDeps {
        bash_cfg,
        write_cfg,
        approved_hosts,
        approved_apps,
        sandbox,
        confirmation_gate,
        vision_gate,
        compositor,
        launch_env,
        search,
        docs,
        stored_search,
    } = deps;

    let mut commands = CommandRegistry::new();
    register_readers(&mut commands, &bash_cfg, &sandbox, &confirmation_gate);
    commands.register(WriteCommand::new(
        write_cfg,
        confirmation_gate.clone(),
        sandbox.clone(),
    ));
    commands.register(SeeCommand::new(
        vision_gate.clone(),
        sandbox.clone(),
        confirmation_gate.clone(),
    ));
    commands.register(ScreenshotCommand::new(compositor.clone(), vision_gate));
    commands.register(WebCommand::new(approved_hosts, search));
    if let Some(docs) = docs {
        commands.register(docs);
    }
    if let Some(stored_search) = stored_search {
        commands.register(stored_search);
    }
    commands.register(BashCommand::new(
        bash_cfg.clone(),
        sandbox.clone(),
        confirmation_gate.clone(),
    ));
    if let Some(wm) = WmCommand::new(compositor, confirmation_gate, approved_apps, launch_env) {
        commands.register(wm);
    }
    commands
}

/// `run` over `commands`, working in `scratch_dir` when there is one.
fn run_tool(
    commands: CommandRegistry,
    output_cap: &Arc<OutputCap>,
    scratch_dir: Option<&Path>,
) -> RunTool {
    let run = RunTool::new(Arc::new(commands), Arc::clone(output_cap));
    match scratch_dir {
        Some(scratch_dir) => run.with_scratch_dir(scratch_dir),
        None => run,
    }
}

fn clear_overflow_dir(overflow_dir: &Path) -> Result<(), BuildToolsError> {
    let create_error = |source| BuildToolsError::CreateOverflowDir {
        path: overflow_dir.to_path_buf(),
        source,
    };
    let clear_error = |source| BuildToolsError::ClearOverflowDir {
        path: overflow_dir.to_path_buf(),
        source,
    };
    DirBuilder::new()
        .recursive(true)
        .mode(OVERFLOW_DIR_MODE)
        .create(overflow_dir)
        .map_err(create_error)?;
    std::fs::set_permissions(overflow_dir, Permissions::from_mode(OVERFLOW_DIR_MODE))
        .map_err(create_error)?;
    for entry in std::fs::read_dir(overflow_dir).map_err(clear_error)? {
        let entry = entry.map_err(clear_error)?;
        if is_spill_entry(&entry) {
            std::fs::remove_file(entry.path()).map_err(clear_error)?;
        }
    }
    Ok(())
}

fn is_spill_entry(entry: &DirEntry) -> bool {
    let named_like_spill = entry.file_name().to_str().is_some_and(is_spill_file_name);
    named_like_spill && entry.file_type().is_ok_and(|kind| !kind.is_dir())
}

fn canonical_config_dir(config_path: &Path) -> Result<PathBuf, BuildToolsError> {
    std::fs::canonicalize(config_path)
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf))
        .ok_or_else(|| BuildToolsError::ConfigDir {
            path: config_path.to_path_buf(),
        })
}

/// The canonical directory `config_path` itself is in, which the agent files are loaded
/// beside; not [`canonical_config_dir`] when the config file is a symlink.
fn agents_config_dir(config_path: &Path) -> Result<PathBuf, BuildToolsError> {
    std::path::absolute(config_path)
        .ok()
        .and_then(|path| std::fs::canonicalize(path.parent()?).ok())
        .ok_or_else(|| BuildToolsError::ConfigDir {
            path: config_path.to_path_buf(),
        })
}

fn sandbox_request(mode: BashSandboxMode) -> SandboxRequest {
    match mode {
        BashSandboxMode::Auto => SandboxRequest::Auto,
        BashSandboxMode::Bwrap => SandboxRequest::Bwrap,
        BashSandboxMode::None => SandboxRequest::None,
    }
}

/// Canonicalize each configured writable path, dropping (with a warning)
/// those that do not exist.
fn resolve_writable_paths(raw_paths: &[WritablePath]) -> Vec<PathBuf> {
    raw_paths
        .iter()
        .filter_map(|raw| {
            let expanded = expand_tilde_from_env(raw.as_str());
            std::fs::canonicalize(&expanded)
                .inspect_err(|e| {
                    warn!(
                        target: "assistd::policy",
                        path = %expanded.display(),
                        error = %e,
                        "tools.write.writable_paths entry does not exist; dropping from allowlist"
                    );
                })
                .ok()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_overflow_dir_removes_only_spill_files_and_restricts_the_dir() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("assistd/output");
        std::fs::create_dir_all(dir.join("keep-1.txt")).unwrap();
        for spill in ["cmd-1.txt", "mcp-files-12.txt"] {
            std::fs::write(dir.join(spill), b"stale").unwrap();
        }
        std::fs::write(dir.join("notes.txt"), b"user data").unwrap();
        std::os::unix::fs::symlink("/etc/passwd", dir.join("cmd-2.txt")).unwrap();
        std::fs::set_permissions(&dir, Permissions::from_mode(0o755)).unwrap();

        clear_overflow_dir(&dir).unwrap();

        let mut left: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(left, ["keep-1.txt", "notes.txt"]);
        let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, OVERFLOW_DIR_MODE);
    }
    #[test]
    fn a_bare_mcp_command_is_named_everywhere_its_own_path_may_find_it() {
        let server = |command: &str, path: Option<&str>| McpStdioTransport {
            command: command.into(),
            args: Vec::new(),
            env: path
                .map(|path| ("PATH".to_owned(), path.to_owned()))
                .into_iter()
                .collect(),
            read: Vec::new(),
            write: Vec::new(),
            network: false,
        };
        let own_path = Some("/srv/first::/srv/second");
        for (stdio, expected) in [
            (
                server("notes", own_path),
                &["/srv/first/notes", "/srv/second/notes"][..],
            ),
            (server("/opt/notes", own_path), &["/opt/notes"]),
            (server("notes", None), &["notes"]),
        ] {
            let expected: Vec<PathBuf> = expected.iter().map(PathBuf::from).collect();
            assert_eq!(mcp_programs(&stdio), expected);
        }
    }
}
