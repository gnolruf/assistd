//! assistd configuration schema. An omitted key takes its value from its
//! table's `Default`; an unknown key is a [`ConfigIssue`], and a value its
//! field's type refuses is a parse error.

pub mod agents;
pub mod chat;
pub mod compositor;
pub mod custom_args;
pub mod defaults;
pub mod document;
pub mod documents;
pub mod embedding;
pub mod errors;
mod home_path;
pub mod mcp;
pub mod memory;
pub mod model;
pub mod notifications;
pub mod search;
pub mod settings;
pub mod sleep;
pub mod tasks;
pub mod theme;
pub mod timeouts;
pub mod tools;
pub mod top;
pub mod values;
pub mod voice;

pub use agents::{
    AgentCatalog, AgentFile, AgentName, AgentOrigin, AgentSpec, AgentTool, AgentTools,
    AgentsConfig, DESKTOP_AGENT_NAME, FORK_AGENT_NAME, MAX_TOOL_STEPS,
};
pub use chat::ChatConfig;
pub use compositor::{Compositor, CompositorConfig, CompositorType};
pub use custom_args::{CustomArgs, EmbeddingServer, ModelServer, ServerKind};
pub use document::ConfigDocument;
pub use documents::{DocumentsConfig, DocumentsOcrConfig};
pub use embedding::{EmbeddingConfig, EmbeddingModel};
pub use errors::{
    AbsoluteDirError, AgentFileError, AgentFileIssue, BlankStringError, ConfigError, ConfigIssue,
    CustomArgsError, DecimalRangeError, EmbeddingModelError, EmptyListError, HfFileError,
    IntegerRangeError, McpServerNameError, NoDefaultDirError, SearchCommandError, SttEncoderError,
    ThemeColorError, ThemeNameError, WakePhraseError, WritablePathError,
};
pub use mcp::{
    McpAuth, McpConfig, McpHeaders, McpHttpTransport, McpOAuthClient, McpServerConfig,
    McpServerName, McpServerUrl, McpStdioTransport, McpTransport,
};
pub use memory::MemoryConfig;
pub use model::ModelConfig;
pub use notifications::NotificationsConfig;
pub use search::{SearchCommand, SearchConfig, SearchEngine};
pub use settings::{
    Consumer, DescribeSettings, ListItem, SettingInfo, SettingKind, SettingValue, setting_info,
};
pub use sleep::SleepConfig;
pub use tasks::{TaskInterruption, TasksConfig};
pub use theme::{ThemeColor, ThemeConfig, ThemeName};
pub use timeouts::TimeoutsConfig;
pub use tools::{
    BashSandboxMode, DefaultPermissionMode, ToolsBashConfig, ToolsConfig, ToolsOutputConfig,
    ToolsScratchConfig, ToolsUiConfig, ToolsWriteConfig, WritablePath,
};
pub use top::Config;
pub use values::{
    AbsoluteDir, Bounded, HfFile, LengthScale, NonBlankString, NonEmpty, PresencePenalty,
    Temperature,
};
pub use voice::{
    SttEncoder, SynthesisConfig, TranscriptionConfig, UnitInterval, VoiceConfig, VoiceFamily,
    WakePhrase, WakeWordConfig,
};
