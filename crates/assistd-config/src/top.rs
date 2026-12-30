//! The top-level `Config`: loading, writing and cross-key validation.

use std::collections::HashSet;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use assistd_utils::path::{canonical_existing, lexical_clean};
use serde::{Deserialize, Serialize};

use crate::agents::AgentsConfig;
use crate::chat::ChatConfig;
use crate::compositor::CompositorConfig;
use crate::defaults::CONFIRMATION_PROMPT_SECS;
use crate::documents::DocumentsConfig;
use crate::embedding::EmbeddingConfig;
use crate::errors::{ConfigError, ConfigIssue};
use crate::mcp::McpConfig;
use crate::memory::MemoryConfig;
use crate::model::ModelConfig;
use crate::notifications::NotificationsConfig;
use crate::search::SearchConfig;
use crate::settings::{DescribeSettings, describe_fields};
use crate::sleep::SleepConfig;
use crate::tasks::TasksConfig;
use crate::timeouts::TimeoutsConfig;
use crate::tools::{ToolsConfig, ToolsOutputConfig};
use crate::voice::VoiceConfig;

pub(crate) const CONFIG_DIR_MODE: u32 = 0o700;
const CONFIG_FILE_MODE: u32 = 0o600;
const GROUP_OR_WORLD_READABLE: u32 = 0o044;
const SAMPLE_CONFIG: &str = include_str!("../../../config/config.sample.toml");

/// Top-level assistd configuration, deserialized from `config.toml`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Config {
    pub model: ModelConfig,
    pub chat: ChatConfig,
    pub voice: VoiceConfig,
    pub compositor: CompositorConfig,
    pub sleep: SleepConfig,
    pub tools: ToolsConfig,
    pub memory: MemoryConfig,
    pub embedding: EmbeddingConfig,
    pub documents: DocumentsConfig,
    pub search: SearchConfig,
    pub mcp: McpConfig,
    #[serde(skip)]
    pub timeouts: TimeoutsConfig,
    pub notifications: NotificationsConfig,
    pub tasks: TasksConfig,
    pub agents: AgentsConfig,
}

impl DescribeSettings for Config {
    describe_fields! {
        model => nested,
        chat => nested,
        voice => nested,
        compositor => nested,
        sleep => nested,
        tools => nested,
        memory => nested,
        embedding => nested,
        documents => nested,
        search => nested,
        mcp => nested,
        timeouts => skip,
        notifications => nested,
        tasks => nested,
        agents => nested,
    }
}

impl Config {
    /// Fails with [`ConfigError::Validation`] listing [`Self::issues`] when
    /// there are any.
    pub fn validate(&self) -> Result<(), ConfigError> {
        ConfigError::reject(self.issues())
    }

    /// Every rule between keys, and between a key and this machine, that
    /// this config breaks; the field types hold each key's own rules.
    pub fn issues(&self) -> Vec<ConfigIssue> {
        let mut issues = Vec::new();
        validate_chat(&mut issues, &self.chat, &self.model);
        validate_sleep(&mut issues, &self.sleep);
        validate_tool_dirs(&mut issues, &self.tools);
        validate_tool_output_share(&mut issues, &self.tools.output, &self.chat);
        validate_tool_timeouts(&mut issues, self);
        validate_ports(&mut issues, self);
        validate_mcp(&mut issues, &self.mcp);
        validate_documents(&mut issues, &self.documents, &self.embedding);
        issues
    }

    /// `$XDG_CONFIG_HOME/assistd/config.toml`, or `~/.config/assistd/config.toml`.
    /// Errors when no home directory can be found.
    pub fn default_path() -> Result<PathBuf, ConfigError> {
        let config_dir = dirs::config_dir().ok_or(ConfigError::NoConfigDir)?;
        Ok(config_dir.join("assistd/config.toml"))
    }

    /// `explicit`, or [`Self::default_path`] when there is none.
    pub fn path_or_default(explicit: Option<PathBuf>) -> Result<PathBuf, ConfigError> {
        explicit.map_or_else(Self::default_path, Ok)
    }

    /// Loads the config at `path`, failing with [`ConfigError::Validation`]
    /// on any issue [`Self::load_with_issues`] finds.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let (config, issues) = Self::load_with_issues(path)?;
        ConfigError::reject(issues)?;
        Ok(config)
    }

    /// Deserializes the TOML file at `path`, beside an issue for each key the
    /// schema does not know, then [`Self::issues`].
    pub fn load_with_issues(path: &Path) -> Result<(Self, Vec<ConfigIssue>), ConfigError> {
        let content = fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        let parse_error = |source| ConfigError::parse(path, &content, &source);
        let config: Self = toml::from_str(&content).map_err(parse_error)?;
        let raw: toml::Table = toml::from_str(&content).map_err(parse_error)?;
        let unknown = config.unknown_keys(&raw)?;
        config.warn_if_credentials_exposed(path);
        config.warn_if_default_mode_not_offered();
        let issues = config.issues_after_unknown_keys(&unknown);
        Ok((config, issues))
    }

    /// An issue for each of `unknown_keys`, then [`Self::issues`].
    pub(crate) fn issues_after_unknown_keys(&self, unknown_keys: &[String]) -> Vec<ConfigIssue> {
        unknown_keys
            .iter()
            .map(|key| ConfigIssue::UnknownKey { key: key.clone() })
            .chain(self.issues())
            .collect()
    }

    /// Dotted paths of the keys in `raw` that no field of `self` accounts
    /// for, given that `self` was deserialized from `raw`.
    pub fn unknown_keys(&self, raw: &toml::Table) -> Result<Vec<String>, ConfigError> {
        let known = toml::Table::try_from(self)?;
        let mut unknown = Vec::new();
        collect_unknown_keys(raw, &known, "", &mut unknown);
        Ok(unknown)
    }

    /// Writes the annotated sample config, which sets no key, to `path` as an
    /// owner-only file, creating missing parent directories owner-only.
    /// Errors if the file already exists.
    pub fn write_sample(path: &Path) -> Result<(), ConfigError> {
        if let Some(parent) = path.parent() {
            create_private_dir_all(parent)?;
        }
        create_private_file(path)?
            .write_all(SAMPLE_CONFIG.as_bytes())
            .map_err(|source| ConfigError::Write {
                path: path.to_path_buf(),
                source,
            })
    }

    fn exposes_mcp_secrets(&self, mode: u32) -> bool {
        mode & GROUP_OR_WORLD_READABLE != 0
            && self
                .mcp
                .servers
                .iter()
                .any(|server| server.transport.sets_secrets())
    }

    fn warn_if_default_mode_not_offered(&self) {
        if self.tools.default_permission_mode != self.tools.effective_default_mode() {
            tracing::warn!(
                target: "assistd::config",
                "tools.default_permission_mode = \"auto\" needs tools.allow_auto_mode; using manual"
            );
        }
    }

    fn warn_if_credentials_exposed(&self, path: &Path) {
        let exposed = fs::metadata(path)
            .is_ok_and(|metadata| self.exposes_mcp_secrets(metadata.permissions().mode()));
        if exposed {
            tracing::warn!(
                target: "assistd::config",
                "{} is readable by other users and sets mcp.servers[].env, headers or client_secret; \
                 run `chmod 600 {}` to keep those values private",
                path.display(),
                path.display()
            );
        }
    }
}

pub(crate) fn create_private_dir_all(dir: &Path) -> Result<(), ConfigError> {
    DirBuilder::new()
        .recursive(true)
        .mode(CONFIG_DIR_MODE)
        .create(dir)
        .map_err(|source| ConfigError::CreateDir {
            path: dir.to_path_buf(),
            source,
        })
}

fn create_private_file(path: &Path) -> Result<File, ConfigError> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(CONFIG_FILE_MODE)
        .open(path)
        .map_err(|source| match source.kind() {
            io::ErrorKind::AlreadyExists => ConfigError::AlreadyExists(path.to_path_buf()),
            _ => ConfigError::Write {
                path: path.to_path_buf(),
                source,
            },
        })
}

/// Walks `raw` alongside `known`, the serialized parsed config, which holds
/// every schema key because defaults fill the ones `raw` omits.
fn collect_unknown_keys(
    raw: &toml::Table,
    known: &toml::Table,
    prefix: &str,
    unknown: &mut Vec<String>,
) {
    for (key, raw_value) in raw {
        let path = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        match (raw_value, known.get(key)) {
            (_, None) => unknown.push(path),
            (toml::Value::Table(raw_table), Some(toml::Value::Table(known_table))) => {
                collect_unknown_keys(raw_table, known_table, &path, unknown);
            }
            (toml::Value::Array(raw_items), Some(toml::Value::Array(known_items))) => {
                collect_unknown_array_keys(raw_items, known_items, &path, unknown);
            }
            _ => {}
        }
    }
}

fn collect_unknown_array_keys(
    raw_items: &[toml::Value],
    known_items: &[toml::Value],
    path: &str,
    unknown: &mut Vec<String>,
) {
    for (index, items) in raw_items.iter().zip(known_items).enumerate() {
        if let (toml::Value::Table(raw_table), toml::Value::Table(known_table)) = items {
            collect_unknown_keys(raw_table, known_table, &format!("{path}[{index}]"), unknown);
        }
    }
}

fn validate_chat(issues: &mut Vec<ConfigIssue>, chat: &ChatConfig, model: &ModelConfig) {
    let total =
        u64::from(chat.max_history_tokens.get()) + u64::from(chat.max_response_tokens.get());
    let budget = model.context_budget();
    if total > u64::from(budget) {
        issues.push(ConfigIssue::HistoryAndResponseOverBudget { total, budget });
    }
    if chat.max_reasoning_tokens >= chat.max_response_tokens {
        issues.push(ConfigIssue::ReasoningNotBelowResponse);
    }
    if chat.summary_target_tokens >= chat.max_history_tokens {
        issues.push(ConfigIssue::SummaryNotBelowHistory);
    }
}

fn validate_sleep(issues: &mut Vec<ConfigIssue>, sleep: &SleepConfig) {
    if sleep.idle_to_drowsy_mins > 0
        && sleep.idle_to_sleep_mins > 0
        && sleep.idle_to_sleep_mins <= sleep.idle_to_drowsy_mins
    {
        issues.push(ConfigIssue::SleepNotAfterDrowsy);
    }
}

fn validate_tool_dirs(issues: &mut Vec<ConfigIssue>, tools: &ToolsConfig) {
    let owned_by_others = owned_by_others();
    for (key, dir) in [
        ("tools.scratch.dir", tools.scratch.resolved_dir()),
        (
            "tools.output.overflow_dir",
            tools.output.resolved_overflow_dir(),
        ),
    ] {
        match dir.map(|dir| lexical_clean(&dir)) {
            Ok(dir) if holds_any(&dir, &owned_by_others) => {
                issues.push(ConfigIssue::SharedToolDir { key, dir });
            }
            Ok(_) => {}
            Err(no_default) => issues.push(no_default.into()),
        }
    }
    let Ok(scratch) = tools.scratch.resolved_dir() else {
        return;
    };
    let dir = symlinks_resolved(&scratch);
    let own_dir = read_only_own_dirs()
        .map(|own_dir| symlinks_resolved(&own_dir))
        .find(|own_dir| dir.starts_with(own_dir));
    if let Some(own_dir) = own_dir {
        issues.push(ConfigIssue::ScratchInOwnDir { dir, own_dir });
    }
}

/// One tool result's head must leave room for the rest of the history.
fn validate_tool_output_share(
    issues: &mut Vec<ConfigIssue>,
    output: &ToolsOutputConfig,
    chat: &ChatConfig,
) {
    let head_tokens = u64::from(output.max_kb.get()) * 1024 / 4;
    let allowed = u64::from(chat.max_history_tokens.get()) / 4;
    if head_tokens > allowed {
        issues.push(ConfigIssue::ToolOutputOverShare {
            max_kb: output.max_kb.get(),
            head_tokens,
            allowed,
        });
    }
}

/// A tool's own timeout must leave it time to finish before the tool-call
/// deadline cuts it off.
fn validate_tool_timeouts(issues: &mut Vec<ConfigIssue>, config: &Config) {
    let mcp_timeouts = config
        .mcp
        .servers
        .iter()
        .enumerate()
        .filter(|_| config.mcp.enabled)
        .map(|(index, server)| {
            (
                format!("mcp.servers[{index}].request_timeout_secs"),
                server.request_timeout_secs,
            )
        });
    let bash_timeout = (
        "tools.bash.timeout_secs".to_string(),
        config.tools.bash.timeout_secs,
    );
    let max_secs = config.timeouts.max_tool_timeout_secs();
    for (key, timeout) in std::iter::once(bash_timeout).chain(mcp_timeouts) {
        if timeout.get() > max_secs {
            issues.push(ConfigIssue::ToolTimeoutOverValve {
                key,
                timeout_secs: timeout.get(),
                max_secs,
                valve_secs: config.timeouts.tool_call_secs,
                confirmation_secs: CONFIRMATION_PROMPT_SECS,
            });
        }
    }
}

fn validate_ports(issues: &mut Vec<ConfigIssue>, config: &Config) {
    let Config {
        model,
        embedding,
        search,
        ..
    } = config;
    if embedding.enabled && embedding.port == model.port {
        issues.push(ConfigIssue::PortClash {
            key: "embedding.port",
            other: "model.port (the model server)",
        });
    }
    if search.enabled && search.port == model.port {
        issues.push(ConfigIssue::PortClash {
            key: "search.port",
            other: "model.port (the model server)",
        });
    }
    if search.enabled && embedding.enabled && search.port == embedding.port {
        issues.push(ConfigIssue::PortClash {
            key: "search.port",
            other: "embedding.port (the embedding server)",
        });
    }
}

fn validate_mcp(issues: &mut Vec<ConfigIssue>, mcp: &McpConfig) {
    if !mcp.enabled {
        return;
    }
    let mut seen_names = HashSet::new();
    for (index, server) in mcp.servers.iter().enumerate() {
        if !seen_names.insert(&server.name) {
            issues.push(ConfigIssue::DuplicateMcpServer {
                index,
                name: server.name.as_str().to_owned(),
            });
        }
    }
}

fn validate_documents(
    issues: &mut Vec<ConfigIssue>,
    documents: &DocumentsConfig,
    embedding: &EmbeddingConfig,
) {
    if documents.enabled && !embedding.enabled {
        issues.push(ConfigIssue::DocumentsWithoutEmbedding);
    }
    let (filesystem_roots, roots): (Vec<PathBuf>, Vec<PathBuf>) = documents
        .roots
        .iter()
        .map(|root| symlinks_resolved(root.as_path()))
        .partition(|root| root.parent().is_none());
    if !filesystem_roots.is_empty() {
        issues.push(ConfigIssue::DocumentRootIsFilesystemRoot);
    }
    let own_dirs = own_dirs();
    for (index, root) in roots.iter().enumerate() {
        if let Some(outer) = enclosing_root(&roots, index) {
            issues.push(ConfigIssue::NestedDocumentRoots {
                inner: root.clone(),
                outer: outer.clone(),
            });
        }
        if let Some(own_dir) = own_dirs.iter().find(|dir| overlap(root, dir)) {
            issues.push(ConfigIssue::DocumentRootOverlapsOwnDir {
                root: root.clone(),
                own_dir: own_dir.clone(),
            });
        }
    }
}

/// The root that `roots[index]` sits under, or the earlier root it repeats.
fn enclosing_root(roots: &[PathBuf], index: usize) -> Option<&PathBuf> {
    let inner = &roots[index];
    roots.iter().enumerate().find_map(|(other, outer)| {
        let encloses = if outer == inner {
            other < index
        } else {
            inner.starts_with(outer)
        };
        encloses.then_some(outer)
    })
}

/// Whether one of the two directories is, or sits under, the other.
fn overlap(first: &Path, second: &Path) -> bool {
    first.starts_with(second) || second.starts_with(first)
}

/// `path` as the kernel would reach it, as far as it exists; cleaned lexically otherwise.
fn symlinks_resolved(path: &Path) -> PathBuf {
    canonical_existing(path).unwrap_or_else(|| lexical_clean(path))
}

/// assistd's config, data, state and cache directories, symlinks resolved.
fn own_dirs() -> Vec<PathBuf> {
    [
        dirs::config_dir(),
        dirs::data_dir(),
        dirs::state_dir(),
        dirs::cache_dir(),
    ]
    .into_iter()
    .flatten()
    .map(|dir| symlinks_resolved(&dir.join("assistd")))
    .collect()
}

/// Whether `dir` is `/`, or holds one of `owned`: the daemon restricts a tool
/// directory to its owner and removes old files from it at startup.
fn holds_any(dir: &Path, owned: &[PathBuf]) -> bool {
    dir.parent().is_none() || owned.iter().any(|owned| owned.starts_with(dir))
}

/// `$HOME` and assistd's config, data and state directories, which no tool directory may hold.
fn owned_by_others() -> Vec<PathBuf> {
    dirs::home_dir()
        .into_iter()
        .chain(read_only_own_dirs())
        .collect()
}

/// assistd's config, data and state directories, which commands see read-only.
fn read_only_own_dirs() -> impl Iterator<Item = PathBuf> {
    [dirs::config_dir(), dirs::data_dir(), dirs::state_dir()]
        .into_iter()
        .flatten()
        .map(|dir| dir.join("assistd"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MCP_SERVER_WITH_ENV: &str = r#"
    [[mcp.servers]]
    name = "github"
    command = "github-mcp"
    env = { API_TOKEN = "secret" }
"#;

    const MCP_SERVER_WITHOUT_ENV: &str = r#"
    [[mcp.servers]]
    name = "filesystem"
    command = "npx"
"#;

    fn mode_of(path: &Path) -> u32 {
        fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn write_sample_creates_owner_only_file_and_new_parent_dirs() {
        let root = tempfile::tempdir().unwrap();
        let outer = root.path().join("outer");
        let inner = outer.join("assistd");
        let path = inner.join("config.toml");

        Config::write_sample(&path).unwrap();

        assert_eq!(mode_of(&path), 0o600);
        assert_eq!(mode_of(&inner), 0o700);
        assert_eq!(mode_of(&outer), 0o700);
        assert_eq!(Config::load(&path).unwrap(), Config::default());
    }

    #[test]
    fn write_sample_leaves_existing_parent_mode_alone() {
        let root = tempfile::tempdir().unwrap();
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o755)).unwrap();

        Config::write_sample(&root.path().join("config.toml")).unwrap();

        assert_eq!(mode_of(root.path()), 0o755);
    }

    #[test]
    fn write_sample_refuses_to_overwrite_an_existing_file() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("config.toml");
        fs::write(&path, "# mine\n").unwrap();

        let error = Config::write_sample(&path).unwrap_err();

        assert!(matches!(error, ConfigError::AlreadyExists(ref existing) if existing == &path));
        assert_eq!(fs::read_to_string(&path).unwrap(), "# mine\n");
    }

    #[test]
    fn only_a_readable_file_with_mcp_env_is_exposed() {
        let with_env: Config = toml::from_str(MCP_SERVER_WITH_ENV).unwrap();
        assert!(with_env.exposes_mcp_secrets(0o640));
        assert!(with_env.exposes_mcp_secrets(0o604));
        assert!(!with_env.exposes_mcp_secrets(0o600));
        let without_env: Config = toml::from_str(MCP_SERVER_WITHOUT_ENV).unwrap();
        assert!(!without_env.exposes_mcp_secrets(0o644));
    }

    #[test]
    fn a_rejected_mcp_header_value_is_not_echoed_by_load() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("config.toml");
        fs::write(
            &path,
            "[[mcp.servers]]\nname = \"remote\"\nurl = \"https://h/mcp\"\n\
             headers = { Authorization = \"Bearer hunter2\\n\" }\n",
        )
        .unwrap();

        let message = Config::load_with_issues(&path).unwrap_err().to_string();

        assert!(message.contains("Authorization"), "{message}");
        assert!(message.contains("line 4"), "{message}");
        assert!(!message.contains("hunter2"), "{message}");
    }

    #[test]
    fn a_mistyped_key_fails_to_load() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("config.toml");
        fs::write(&path, "[chat]\nmax_histroy_tokens = 4096\n").unwrap();

        let err = Config::load(&path).unwrap_err();

        assert!(
            matches!(
                &err,
                ConfigError::Validation(issues)
                    if *issues == [ConfigIssue::UnknownKey { key: "chat.max_histroy_tokens".into() }]
            ),
            "{err}"
        );
    }
}
