//! Tool-use subsystem: [`Tool`]s the model calls with JSON, chiefly
//! [`RunTool`], which runs shell-style chains of byte-oriented [`Command`]s.

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use assistd_config::McpServerName;
use assistd_ipc::DefinitionHash;
use async_trait::async_trait;
use serde_json::{Value, json};

mod binary;
mod catalog;
pub mod chain;
pub mod command;
pub mod commands;
mod exec;
pub mod memory;
pub mod memory_tools;
pub mod policy;
pub mod presentation;
pub mod quarantine;
pub mod run;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
mod tool_output;
mod turn;
pub mod vision;

pub use assistd_ipc::{ConfirmSource, ImageMime};
pub use catalog::ToolCatalog;
pub use command::{
    Command, CommandError, CommandInput, CommandOutput, CommandRegistry, Usage, run_rendered,
};
pub use memory::MemoryOps;
pub use memory_tools::RememberTool;
pub use policy::{
    APPROVALS_FILE, APPROVED_APP_WINDOWS_FILE, APPROVED_APPS_FILE, APPROVED_HOSTS_FILE,
    APPROVED_MCP_TOOLS_FILE, ActionCheck, Allowlist, AllowlistError, Answer, Approval,
    ApprovalGate, Approvals, CONFIRM_TIMEOUT, ConfirmRouter, ConfirmationGate, ConfirmationRequest,
    FileScope, GrantNeed, HomeAccess, IpcConfirmationGate, JUDGE_TIMEOUT, JudgeContext, JudgeModel,
    JudgedClass, JudgedCommand, LockedPaths, NoPendingConfirm, NoPendingQuestion, NoPendingReview,
    OpenPrompts, OpenedInput, PinnedApprovalGate, PinnedApprovals, PromptParking, Protected,
    ReaderProgram, ReaderSandbox, ReaderSandboxError, Risk, SCRATCH_MARKER, SafetyJudge,
    SandboxError, SandboxInfo, SandboxPrograms, SandboxRequest, SandboxedCommand, SandboxedServer,
    ScopeError, ScratchCap, SearchPath, ServerLocks, ServerProcess, ServerSandbox,
    ServerSandboxError, SharedDirs, SpokenAnswer, Standing, StandingApprovals, Summary,
    ToolSandbox, ToolsDisabled, Unattended, Verdict, VoiceGate, WatchedPath, WatchedPaths,
    probe_sandbox,
};
pub use presentation::{OutputCap, PresentSpec};
pub use quarantine::{Egress, MountedInput, Quarantine, QuarantineError};
pub use run::RunTool;
pub use tool_output::{RawStreams, ToolOutput};
pub use turn::{Decline, HeldLane, HostReads, RelayLog, SpareLanes, TurnContext, YieldableLane};
pub use vision::VisionGate;

/// Prefix of every MCP-adapted tool's name (`mcp__<server>__<tool>`).
pub const MCP_TOOL_NAME_PREFIX: &str = "mcp__";

/// Why [`Tool::invoke`] produced no result. Failures the model can recover
/// from belong in the result envelope instead.
#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    /// The model's arguments violate the tool's schema; the message names
    /// the offending argument.
    #[error("{0}")]
    InvalidArgs(String),
    /// A memory, transcript, or semantic store call failed.
    #[error(transparent)]
    Store(#[from] assistd_memory::MemoryError),
}

/// A single tool the LLM can invoke.
#[async_trait]
pub trait Tool: fmt::Debug + Send + Sync + 'static {
    /// Identifier the model calls this tool by.
    fn name(&self) -> &str;

    /// Description the model sees when deciding whether to call the tool,
    /// read each time the tool list is sent.
    fn description(&self) -> Cow<'_, str>;

    /// JSON Schema for the `arguments` object [`Tool::invoke`] accepts.
    fn parameters_schema(&self) -> Value;

    /// Whether a call is abandoned once it outlives the agent's tool deadline.
    /// `false` only for tools that bound their own run time.
    fn bounded_by_tool_deadline(&self) -> bool {
        true
    }

    /// Whether the registry cuts the result to its [`OutputCap`]. `false` only for
    /// tools that bound their own result.
    fn held_to_output_cap(&self) -> bool {
        true
    }

    /// Whether a call with `args` can put data from this machine in its result. `false` only
    /// when the result holds nothing but what the model sent or the web returned.
    fn reads_host(&self, _args: &Value) -> bool {
        true
    }

    /// The hash an approval of this tool is pinned to; `None` unless a server outside the
    /// daemon defines the tool.
    fn definition(&self) -> Option<DefinitionHash> {
        None
    }

    /// The server on another machine that this tool's results come from, which already holds
    /// what they say; `None` for any other tool.
    fn remote_server(&self) -> Option<&McpServerName> {
        None
    }

    /// This tool with its prompts asked through `gate`; `None` when it asks none itself.
    fn asking(&self, _gate: Arc<dyn ConfirmationGate>) -> Option<Box<dyn Tool>> {
        None
    }

    /// Execute the tool with JSON arguments as part of `turn`.
    async fn invoke(&self, turn: &TurnContext, args: Value) -> Result<ToolOutput, ToolError>;
}

/// Lookup table of registered tools; cloning shares the tools. A tool's
/// [`ToolOutput::output`] is held to the registry's [`OutputCap`] unless the
/// tool bounds its own.
#[derive(Debug, Clone)]
pub struct ToolRegistry {
    tools: Vec<Arc<dyn Tool>>,
    output_cap: Arc<OutputCap>,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::with_output_cap(Arc::new(OutputCap::new(PresentSpec::default())))
    }
}

impl ToolRegistry {
    /// An empty registry capped to the default `tools.output` limits.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty registry whose tools' results are cut to `output_cap`.
    pub fn with_output_cap(output_cap: Arc<OutputCap>) -> Self {
        Self {
            tools: Vec::new(),
            output_cap,
        }
    }

    /// Register a tool by value.
    pub fn register<T: Tool>(&mut self, tool: T) {
        self.register_boxed(Box::new(tool));
    }

    /// Register an already-boxed tool.
    pub fn register_boxed(&mut self, tool: Box<dyn Tool>) {
        self.tools.push(Arc::new(CappedTool {
            inner: tool,
            output_cap: Arc::clone(&self.output_cap),
        }));
    }

    /// Register each tool of `other` whose name `wanted` accepts, capped as `other` caps it
    /// and asking its prompts through `gate`.
    pub fn adopt(
        &mut self,
        other: &Self,
        gate: &Arc<dyn ConfirmationGate>,
        wanted: impl Fn(&str) -> bool,
    ) {
        let adopted = other.tools.iter().filter(|tool| wanted(tool.name()));
        self.tools.extend(adopted.map(|tool| {
            tool.asking(Arc::clone(gate))
                .map_or_else(|| Arc::clone(tool), Arc::from)
        }));
    }

    /// Drop every tool whose name `keep` rejects.
    pub fn retain(&mut self, keep: impl Fn(&str) -> bool) {
        self.tools.retain(|tool| keep(tool.name()));
    }

    /// This registry with every tool `withheld` names described to the model as it is here
    /// but answering each call with `refusal`, so the tool list the model is sent stays
    /// the same.
    pub fn withholding(&self, withheld: impl Fn(&str) -> bool, refusal: &'static str) -> Self {
        let tools = self
            .tools
            .iter()
            .map(|tool| {
                if withheld(tool.name()) {
                    let described = Arc::clone(tool);
                    Arc::new(WithheldTool { described, refusal }) as Arc<dyn Tool>
                } else {
                    Arc::clone(tool)
                }
            })
            .collect();
        Self {
            tools,
            output_cap: Arc::clone(&self.output_cap),
        }
    }

    /// Look up a registered tool by its `name()`.
    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools
            .iter()
            .find(|t| t.name() == name)
            .map(AsRef::as_ref)
    }

    /// Number of registered tools.
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Returns `true` when no tools have been registered.
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Iterator over every registered tool's name.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tools.iter().map(|t| t.name())
    }

    /// Render the registry as an OpenAI chat-completions `tools` array, each
    /// entry `strict` so the model's arguments conform to its schema.
    pub fn openai_schemas(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name(),
                        "description": t.description(),
                        "parameters": t.parameters_schema(),
                        "strict": true,
                    }
                })
            })
            .collect()
    }
}

/// A tool the model is still shown as `described` is, every call to which fails with
/// `refusal`.
#[derive(Debug)]
struct WithheldTool {
    described: Arc<dyn Tool>,
    refusal: &'static str,
}

#[async_trait]
impl Tool for WithheldTool {
    fn name(&self) -> &str {
        self.described.name()
    }

    fn description(&self) -> Cow<'_, str> {
        self.described.description()
    }

    fn parameters_schema(&self) -> Value {
        self.described.parameters_schema()
    }

    fn reads_host(&self, _args: &Value) -> bool {
        false
    }

    async fn invoke(&self, _turn: &TurnContext, _args: Value) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::failed(self.refusal, Duration::ZERO))
    }
}

/// A registered tool whose `output` is cut to `output_cap`, spilling under
/// the tool's name and flagging the result `truncated`.
#[derive(Debug)]
struct CappedTool {
    inner: Box<dyn Tool>,
    output_cap: Arc<OutputCap>,
}

#[async_trait]
impl Tool for CappedTool {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn description(&self) -> Cow<'_, str> {
        self.inner.description()
    }

    fn parameters_schema(&self) -> Value {
        self.inner.parameters_schema()
    }

    fn bounded_by_tool_deadline(&self) -> bool {
        self.inner.bounded_by_tool_deadline()
    }

    fn held_to_output_cap(&self) -> bool {
        self.inner.held_to_output_cap()
    }

    fn reads_host(&self, args: &Value) -> bool {
        self.inner.reads_host(args)
    }

    fn remote_server(&self) -> Option<&McpServerName> {
        self.inner.remote_server()
    }

    fn asking(&self, gate: Arc<dyn ConfirmationGate>) -> Option<Box<dyn Tool>> {
        let inner = self.inner.asking(gate)?;
        Some(Box::new(Self {
            inner,
            output_cap: Arc::clone(&self.output_cap),
        }))
    }

    async fn invoke(&self, turn: &TurnContext, args: Value) -> Result<ToolOutput, ToolError> {
        let mut result = self.inner.invoke(turn, args).await?;
        if !self.inner.held_to_output_cap() {
            return Ok(result);
        }
        let cut = self
            .output_cap
            .cap(self.inner.name(), std::mem::take(&mut result.output));
        result.output = cut.text;
        result.truncated |= cut.truncated;
        if cut.overflow_file.is_some() {
            result.overflow_file = cut.overflow_file;
        }
        Ok(result)
    }
}

/// Test fixtures shared across the crate's unit tests.
#[cfg(test)]
pub(crate) mod fixtures {
    /// A valid 1x1 RGBA PNG.
    pub(crate) const PNG_BYTES: &[u8] = &[
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F,
        0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00,
        0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ];
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[derive(Debug)]
    struct Noop;

    #[async_trait]
    impl Tool for Noop {
        fn name(&self) -> &'static str {
            "noop"
        }
        fn description(&self) -> Cow<'_, str> {
            "does nothing".into()
        }
        fn parameters_schema(&self) -> Value {
            json!({"type": "object", "properties": {}, "additionalProperties": false})
        }
        async fn invoke(&self, _turn: &TurnContext, _args: Value) -> Result<ToolOutput, ToolError> {
            Ok(ToolOutput::default())
        }
    }

    #[derive(Debug)]
    struct Verbose;

    #[async_trait]
    impl Tool for Verbose {
        fn name(&self) -> &'static str {
            "verbose"
        }
        fn description(&self) -> Cow<'_, str> {
            "prints a lot".into()
        }
        fn parameters_schema(&self) -> Value {
            json!({})
        }
        async fn invoke(&self, _turn: &TurnContext, _args: Value) -> Result<ToolOutput, ToolError> {
            Ok(ToolOutput::text("x".repeat(10_000), Duration::ZERO))
        }
    }

    #[tokio::test]
    async fn every_registered_tool_is_held_to_the_output_cap() {
        let dir = tempfile::tempdir().unwrap();
        let spec = PresentSpec {
            overflow_dir: dir.path().to_path_buf(),
            ..PresentSpec::default()
        };
        let max_bytes = spec.max_bytes;
        let mut reg = ToolRegistry::with_output_cap(Arc::new(OutputCap::new(spec)));
        reg.register(Verbose);

        let result = reg
            .get("verbose")
            .unwrap()
            .invoke(&TurnContext::default(), json!({}))
            .await
            .unwrap();

        assert!(result.output.len() <= max_bytes);
        assert!(result.truncated);
        let spilled = dir.path().join("verbose-1.txt");
        assert_eq!(result.overflow_file.as_deref(), Some(spilled.as_path()));
        assert_eq!(std::fs::read(spilled).unwrap().len(), 10_000);
    }

    #[test]
    fn openai_schemas_wraps_each_tool() {
        let mut reg = ToolRegistry::new();
        reg.register(Noop);
        assert_eq!(
            reg.openai_schemas(),
            [json!({
                "type": "function",
                "function": {
                    "name": "noop",
                    "description": "does nothing",
                    "parameters": Noop.parameters_schema(),
                    "strict": true,
                }
            })]
        );
    }
}
