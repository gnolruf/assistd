//! MCP (Model Context Protocol) client: each server, a child process or a Streamable HTTP URL,
//! is managed by [`McpServer`], and each tool it exposes becomes a [`Tool`] via
//! [`adapt_client_as_tools`].

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use assistd_config::McpServerName;
use assistd_ipc::attachment::MAX_IMAGE_BYTES;
use assistd_ipc::{Attachment, DefinitionHash, PlannedAction};
use assistd_tools::{
    ConfirmSource, ConfirmationGate, ConfirmationRequest, ImageMime, JudgeContext, JudgedClass,
    MCP_TOOL_NAME_PREFIX, PinnedApprovalGate, Risk, Standing, Summary, Tool, ToolError, ToolOutput,
    TurnContext, Unattended, VisionGate,
};
use assistd_utils::text::{collapse_whitespace, human_size};
use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use rmcp::model::{CallToolResult, ContentBlock, EmbeddedResource, Resource, ResourceContents};
use serde_json::Value;

mod admission;
mod definition;
mod error;
mod launch;
mod oauth;
mod server;
mod session;
mod stdio;
mod streamable;

use definition::definition_hash;
pub use error::{McpError, mcp_error_line};
pub use launch::{LaunchTarget, launch, withdraw_tools};
pub use oauth::{
    LOGIN_TIMEOUT, OAuthConfig, PendingLogin, Revocation, TokenStore, begin_login, sign_out,
};
pub use server::McpServer;
pub use session::Connector;
pub use stdio::{ServerSpawner, StdioConfig};
pub use streamable::{HttpAuth, HttpConfig};

/// How many arguments of a call a spoken prompt names before it counts the rest.
const SPOKEN_ARGUMENTS: usize = 4;

/// The most characters of one argument a spoken prompt says.
const SPOKEN_ARGUMENT_CHARS: usize = 80;

/// A connection to a single MCP server.
#[async_trait]
pub trait McpClient: fmt::Debug + Send + Sync + 'static {
    /// Every tool the server currently exposes. Safe to call concurrently.
    async fn list_tools(&self) -> Result<Vec<rmcp::model::Tool>, McpError>;

    /// Whether the server now defines tool `name` differently than in the first listing.
    fn redefined(&self, _name: &str) -> bool {
        false
    }

    /// How far a call can carry what it sends.
    fn reach(&self) -> Reach {
        Reach::Network
    }

    /// Invoke the server-native tool `name` with `arguments`, the call having been confirmed
    /// for `definition`. Fails with [`McpError::ToolRedefined`] when that was the listed
    /// definition and the server has redefined the tool.
    async fn invoke(
        &self,
        name: &str,
        arguments: Value,
        definition: Definition,
    ) -> Result<CallToolResult, McpError>;
}

/// How far a call to a server can carry what it sends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    /// The server runs here without a network.
    ThisMachine,
    /// The server runs here, where it may read this machine, and reaches the network.
    Network,
    /// The server runs elsewhere, so its results hold nothing read from this machine.
    Remote,
}

/// Which definition of a tool a call reaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Definition {
    /// The one in the first listing, which the registry offers.
    AsListed,
    /// One the server changed to across a restart.
    Redefined,
}

/// Why a call asks.
#[derive(Debug, Clone, Copy)]
enum Unsettled {
    NeverApproved,
    ChangedSinceApproved,
}

impl Unsettled {
    /// What is unsettled about the tool, to follow "an MCP tool that" or "which".
    fn clause(self) -> &'static str {
        match self {
            Self::NeverApproved => "is not yet approved",
            Self::ChangedSinceApproved => "was approved before and has changed since",
        }
    }
}

/// Exposes one MCP tool as a [`Tool`] under `registry_name`. Each call asks the user first
/// until the tool is approved for good, again once its definition no longer hashes to
/// `definition`, and every time once the call could carry off what was read from this machine;
/// image results are dropped while `vision` reports no support.
#[derive(Debug, Clone)]
struct McpToolAdapter {
    client: Arc<dyn McpClient>,
    server: McpServerName,
    tool: rmcp::model::Tool,
    definition: DefinitionHash,
    registry_name: String,
    approvals: PinnedApprovalGate,
    vision: Arc<VisionGate>,
}

impl McpToolAdapter {
    fn reached(&self) -> Definition {
        if self.client.redefined(&self.tool.name) {
            Definition::Redefined
        } else {
            Definition::AsListed
        }
    }

    /// Whether a call in `turn` could carry what was read from this machine over the network.
    /// What a remote server returned may go back to that server.
    fn could_carry_reads(&self, turn: &TurnContext) -> bool {
        match self.client.reach() {
            Reach::ThisMachine => false,
            Reach::Network => turn.chain_has_read_host(),
            Reach::Remote => turn.chain_has_read_beyond(&self.server),
        }
    }

    /// Whether the user allows this call with `args` to the `reached` definition. "Always"
    /// approves the listed definition for good; a redefined one, or one whose arguments could
    /// carry what was read from this machine over the network, is asked about every time.
    async fn confirmed(&self, turn: &TurnContext, args: &Value, reached: Definition) -> bool {
        let name = self.registry_name.as_str();
        let unsettled = match (self.approvals.standing(name, &self.definition), reached) {
            (Standing::Approved, Definition::AsListed) => None,
            (Standing::Unapproved, _) => Some(Unsettled::NeverApproved),
            (Standing::Approved | Standing::Changed, _) => Some(Unsettled::ChangedSinceApproved),
        };
        if self.could_carry_reads(turn) {
            let request = self.request_after_host_read(args, unsettled);
            return self.approvals.confirm_once(turn, request).await;
        }
        let Some(unsettled) = unsettled else {
            return true;
        };
        let request = self.request(args, unsettled, reached);
        match reached {
            Definition::AsListed => {
                self.approvals
                    .confirm(turn, name, &self.definition, request)
                    .await
            }
            Definition::Redefined => self.approvals.confirm_once(turn, request).await,
        }
    }

    /// The prompt for a call with `args`; only the listed definition can be approved for
    /// good or granted to a plan.
    fn request(
        &self,
        args: &Value,
        unsettled: Unsettled,
        reached: Definition,
    ) -> ConfirmationRequest {
        let name = self.registry_name.as_str();
        let listed = reached == Definition::AsListed;
        let clause = unsettled.clause();
        ConfirmationRequest {
            tool: name.to_string(),
            script: format!("{args:#}"),
            matched_pattern: format!("calls an MCP tool that {clause}"),
            summary: call_summary(name),
            always_allow: listed.then(|| name.to_string()).into_iter().collect(),
            risk: Risk::Elevated,
            unattended: Unattended::Judged(JudgeContext {
                class: JudgedClass::McpTool,
                cwd: None,
                why: format!(
                    "it calls the MCP tool `{name}`, which {clause}, with these JSON arguments"
                ),
                grantable: listed
                    .then(|| PlannedAction::McpTool {
                        name: name.to_string(),
                        definition: Some(self.definition.clone()),
                    })
                    .into_iter()
                    .collect(),
            }),
            source: ConfirmSource::Main,
        }
    }

    /// The prompt for a call whose `args` could carry what was read from this machine, which
    /// no mode, grant or earlier approval answers.
    fn request_after_host_read(
        &self,
        args: &Value,
        unsettled: Option<Unsettled>,
    ) -> ConfirmationRequest {
        let name = self.registry_name.as_str();
        let clause = unsettled.map_or_default(|unsettled| format!(" that {},", unsettled.clause()));
        ConfirmationRequest {
            tool: name.to_string(),
            script: format!("{args:#}"),
            matched_pattern: format!(
                "calls an MCP tool{clause} after files or other data on this machine were read, \
                 which the arguments could carry"
            ),
            summary: call_summary(name).because(format!(
                "Files or other data on this machine were read first, and the call could carry \
                 them. {}",
                spoken_arguments(args)
            )),
            always_allow: Vec::new(),
            risk: Risk::Elevated,
            unattended: Unattended::Never,
            source: ConfirmSource::Main,
        }
    }
}

#[async_trait]
impl Tool for McpToolAdapter {
    fn name(&self) -> &str {
        &self.registry_name
    }

    fn description(&self) -> Cow<'_, str> {
        self.tool.description.as_deref().unwrap_or_default().into()
    }

    fn parameters_schema(&self) -> Value {
        self.tool.schema_as_json_value()
    }

    fn definition(&self) -> Option<DefinitionHash> {
        Some(self.definition.clone())
    }

    fn remote_server(&self) -> Option<&McpServerName> {
        (self.client.reach() == Reach::Remote).then_some(&self.server)
    }

    fn asking(&self, gate: Arc<dyn ConfirmationGate>) -> Option<Box<dyn Tool>> {
        Some(Box::new(Self {
            approvals: self.approvals.asking(gate),
            ..self.clone()
        }))
    }

    /// Always `Ok`: a declined or failed call becomes a failed [`ToolOutput`].
    async fn invoke(&self, turn: &TurnContext, args: Value) -> Result<ToolOutput, ToolError> {
        let reached = self.reached();
        if !self.confirmed(turn, &args, reached).await {
            return Ok(declined_output(&self.registry_name));
        }
        let start = Instant::now();
        let outcome = self.client.invoke(&self.tool.name, args, reached).await;
        let duration = start.elapsed();
        match outcome {
            Ok(result) => Ok(tool_output(result, duration, self.vision.supported())),
            Err(err) => Ok(ToolOutput::failed(
                mcp_error_line(&self.registry_name, &err),
                duration,
            )),
        }
    }
}

/// [`Tool`] entries for every tool `client` exposes, named `mcp__<server_name>__<tool>`, minus
/// malformed, duplicate or oversized tools and any past the server's count or total-size cap.
/// Calls ask first unless `approvals` holds the tool's definition, and always once they could
/// carry off what was read from this machine; images become a text note when `vision` says no.
pub async fn adapt_client_as_tools(
    client: Arc<dyn McpClient>,
    server_name: &McpServerName,
    approvals: &PinnedApprovalGate,
    vision: &Arc<VisionGate>,
) -> Result<Vec<Box<dyn Tool>>, McpError> {
    let tools = client.list_tools().await?;
    Ok(admission::admit_tools(server_name, tools)
        .into_iter()
        .map(|(registry_name, tool)| {
            Box::new(McpToolAdapter {
                client: client.clone(),
                server: server_name.clone(),
                registry_name,
                definition: definition_hash(&tool),
                tool,
                approvals: approvals.clone(),
                vision: vision.clone(),
            }) as Box<dyn Tool>
        })
        .collect())
}

/// A call of the tool registered as `registry_name`, in a sentence that names its server.
fn call_summary(registry_name: &str) -> Summary {
    let named = registry_name
        .strip_prefix(MCP_TOOL_NAME_PREFIX)
        .and_then(|name| name.split_once("__"));
    Summary::of(match named {
        Some((server, tool)) => format!("the {server} tool {tool}"),
        None => format!("the tool {registry_name}"),
    })
}

/// What a call with `args` sends, in a sentence short enough to say out loud: each argument by
/// name with the start of its value, saying how much is left out.
fn spoken_arguments(args: &Value) -> String {
    let Some(arguments) = args.as_object().filter(|arguments| !arguments.is_empty()) else {
        return "It sends no arguments.".to_string();
    };
    let mut spoken: Vec<String> = arguments
        .iter()
        .take(SPOKEN_ARGUMENTS)
        .map(|(name, value)| spoken_argument(name, value))
        .collect();
    let unnamed = arguments.len().saturating_sub(SPOKEN_ARGUMENTS);
    if unnamed > 0 {
        spoken.push(format!("and {unnamed} more arguments"));
    }
    format!("It sends {}.", spoken.join("; "))
}

/// Brackets and backticks become spaces, since speech leaves out what brackets hold.
fn spoken_argument(name: &str, value: &Value) -> String {
    let value = match value {
        Value::String(text) => Cow::Borrowed(text.as_str()),
        other => Cow::Owned(other.to_string()),
    };
    let sayable = |text: &str| collapse_whitespace(&text.replace(['(', ')', '`'], " "));
    let (name, value) = (sayable(name), sayable(&value));
    let start: String = value.chars().take(SPOKEN_ARGUMENT_CHARS).collect();
    match value.chars().count().saturating_sub(SPOKEN_ARGUMENT_CHARS) {
        0 => format!("{name}: {start}"),
        left_out => format!("{name}: {start}, and {left_out} more characters"),
    }
}

/// The result of a call the user declined.
fn declined_output(tool_name: &str) -> ToolOutput {
    ToolOutput::failed(
        format!("[error] {tool_name}: call cancelled by user. Try: a different approach\n"),
        Duration::ZERO,
    )
}

/// Render `result`'s content blocks as one output, joined by newlines, falling back to
/// `structuredContent`. Images become attachments only with `vision`, else a note; an
/// `isError` result is prefixed as a whole.
fn tool_output(result: CallToolResult, duration: Duration, vision: bool) -> ToolOutput {
    let (sections, attachments): (Vec<String>, Vec<Option<Attachment>>) = result
        .content
        .into_iter()
        .map(|block| render_block(block, vision))
        .unzip();
    let body = match result.structured_content {
        Some(structured) if sections.is_empty() => structured.to_string(),
        _ => sections.join("\n"),
    };
    let body = match result.is_error {
        Some(true) => format!("[mcp tool error] {body}"),
        _ => body,
    };
    ToolOutput {
        attachments: attachments.into_iter().flatten().collect(),
        ..ToolOutput::text(body, duration)
    }
}

/// The text one content block contributes to the output, plus its attachment if it is an
/// image and `vision` is on. Block types without a rendering are passed on as JSON.
fn render_block(block: ContentBlock, vision: bool) -> (String, Option<Attachment>) {
    match block {
        ContentBlock::Text(text) => (text.text, None),
        ContentBlock::Image(image) => render_image(&image.mime_type, &image.data, vision),
        ContentBlock::ResourceLink(link) => (resource_link_line(&link), None),
        ContentBlock::Resource(embedded) => render_embedded_resource(embedded, vision),
        other => (
            serde_json::to_value(other).unwrap_or_default().to_string(),
            None,
        ),
    }
}

/// A note naming the image, plus the decoded image when `vision` is on and it can be shown.
fn render_image(mime: &str, base64: &str, vision: bool) -> (String, Option<Attachment>) {
    if !vision {
        return (
            format!("(image omitted: {mime}; model has no vision)"),
            None,
        );
    }
    match image_attachment(mime, base64) {
        Ok(attachment) => (format!("(image: {mime})"), Some(attachment)),
        Err(why) => (format!("(image omitted: {mime}; {why})"), None),
    }
}

/// `link` on one line: its name, URI, and MIME type and size when the server gave them.
fn resource_link_line(link: &Resource) -> String {
    let mut line = format!("(resource link: {}, {}", link.name, link.uri);
    for field in [link.mime_type.clone(), link.size.map(human_size)]
        .into_iter()
        .flatten()
    {
        line.push_str(", ");
        line.push_str(&field);
    }
    line.push(')');
    line
}

/// A text resource as a header line naming it followed by its text verbatim; a blob as an
/// image when its MIME type is a supported image format, else a note with its size. Kinds
/// without a rendering are passed on as JSON.
fn render_embedded_resource(
    embedded: EmbeddedResource,
    vision: bool,
) -> (String, Option<Attachment>) {
    match embedded.resource {
        ResourceContents::TextResourceContents {
            uri,
            mime_type,
            text,
            ..
        } => {
            let header = match mime_type {
                Some(mime) => format!("(resource: {uri}, {mime})"),
                None => format!("(resource: {uri})"),
            };
            (format!("{header}\n{text}"), None)
        }
        ResourceContents::BlobResourceContents {
            mime_type, blob, ..
        } => match mime_type {
            Some(mime) if ImageMime::from_mime(&mime).is_some() => {
                render_image(&mime, &blob, vision)
            }
            mime => (
                format!(
                    "(binary resource omitted: {}, {})",
                    mime.as_deref().unwrap_or("unknown type"),
                    human_size(decoded_len(&blob))
                ),
                None,
            ),
        },
        other => (
            serde_json::to_value(other).unwrap_or_default().to_string(),
            None,
        ),
    }
}

/// Decode a base64 image of type `mime`, or say why it cannot be shown to the model: an
/// unsupported format, invalid base64, or more than [`MAX_IMAGE_BYTES`].
fn image_attachment(mime: &str, base64: &str) -> Result<Attachment, String> {
    let mime = ImageMime::from_mime(mime).ok_or_else(|| "not PNG, JPEG or WebP".to_string())?;
    if decoded_len(base64) > MAX_IMAGE_BYTES {
        return Err(format!("larger than {MAX_IMAGE_BYTES} bytes"));
    }
    let bytes = B64
        .decode(base64)
        .map_err(|e| format!("invalid base64: {e}"))?;
    Ok(Attachment::Image { mime, bytes })
}

/// Bytes well-formed padded `base64` decodes to.
fn decoded_len(base64: &str) -> u64 {
    let padding = base64
        .bytes()
        .rev()
        .take_while(|&byte| byte == b'=')
        .count();
    (base64.len() / 4 * 3).saturating_sub(padding) as u64
}

#[cfg(test)]
mod tests;
