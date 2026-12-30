//! Which of a server's advertised tools may enter the registry, and under
//! what name.

use std::collections::{BTreeMap, HashSet};
use std::ops::ControlFlow;
use std::sync::Arc;

use assistd_config::McpServerName;
use assistd_ipc::DefinitionHash;
use assistd_tools::MCP_TOOL_NAME_PREFIX;
use assistd_utils::text::{neutralise_template_tokens, neutralise_template_tokens_in_json};
use rmcp::model::{JsonObject, Tool};
use serde_json::Value;
use thiserror::Error;
use tracing::warn;

use crate::definition::definition_hash;

/// Longest registry name a tool may have, prefix included.
const MAX_TOOL_NAME_LEN: usize = 64;

/// Largest description, in bytes, sent to the model with every request.
const MAX_DESCRIPTION_BYTES: usize = 4 * 1024;

/// Largest input schema, in bytes of compact JSON.
const MAX_SCHEMA_BYTES: usize = 16 * 1024;

/// Most tools admitted from one server.
pub(crate) const MAX_TOOLS_PER_SERVER: usize = 128;

/// Largest combined description-plus-schema size, in bytes, admitted from one server.
const MAX_SERVER_CATALOG_BYTES: usize = 128 * 1024;

/// Most skipped tools of one listing that get a log line each; the rest are only counted.
const MAX_LOGGED_SKIPS: usize = 16;

/// Why an advertised tool was left out of the registry.
#[derive(Debug, Error)]
enum Rejection {
    #[error("name is empty or not up to {MAX_TOOL_NAME_LEN} characters of [A-Za-z0-9_-]")]
    InvalidName,
    #[error("description is {0} bytes, over the {MAX_DESCRIPTION_BYTES}-byte cap")]
    DescriptionTooLong(usize),
    #[error("input schema is {0} bytes, over the {MAX_SCHEMA_BYTES}-byte cap")]
    SchemaTooLarge(usize),
    #[error("another tool from this server already has the name")]
    Duplicate,
}

/// A listed tool the registry may offer, without the parts of its declaration no call needs.
#[derive(Debug, Clone)]
pub struct AdmittedTool {
    pub server: McpServerName,
    /// What the server calls the tool.
    pub native_name: String,
    /// `mcp__<server>__<native_name>`.
    pub registry_name: String,
    pub description: String,
    pub input_schema: Arc<JsonObject>,
    /// Hash of everything the server declared, dropped parts included.
    pub definition: DefinitionHash,
}

/// What was kept of a server's listing.
#[derive(Debug)]
pub(crate) struct Listing {
    pub(crate) tools: Vec<AdmittedTool>,
    /// The already advertised tools listed at least once under another definition, admitted
    /// or not.
    pub(crate) redefined: HashSet<String>,
}

/// The tools admitted so far from one server's listing, which arrives in pages.
#[derive(Debug)]
pub(crate) struct Admission<'a> {
    server: &'a McpServerName,
    admitted: Vec<AdmittedTool>,
    catalog_bytes: usize,
    skipped: usize,
    advertised: Option<&'a BTreeMap<String, DefinitionHash>>,
    redefined: HashSet<String>,
}

impl<'a> Admission<'a> {
    pub(crate) fn new(server: &'a McpServerName) -> Self {
        Self {
            server,
            admitted: Vec::new(),
            catalog_bytes: 0,
            skipped: 0,
            advertised: None,
            redefined: HashSet::new(),
        }
    }

    /// An admission that also notes which of the `advertised` tools are listed differently.
    pub(crate) fn relisting(
        server: &'a McpServerName,
        advertised: &'a BTreeMap<String, DefinitionHash>,
    ) -> Self {
        Self {
            advertised: Some(advertised),
            ..Self::new(server)
        }
    }

    pub(crate) fn server(&self) -> &'a McpServerName {
        self.server
    }

    /// Admit the tools of `page` in listed order, each with the chat-template tokens in its
    /// description and schema made inert, skipping with a warning any whose name is invalid
    /// or taken, or whose description or schema is over its cap. Breaks once a tool does not
    /// fit the server's count or byte budget: no later one is to be admitted.
    pub(crate) fn admit_page(&mut self, page: Vec<Tool>) -> ControlFlow<()> {
        let page: Vec<Tool> = page.into_iter().map(without_template_tokens).collect();
        self.note_redefined(&page);
        for tool in page {
            let registry_name = format!("{MCP_TOOL_NAME_PREFIX}{}__{}", self.server, tool.name);
            let size = match self.check_tool(&registry_name, &tool) {
                Ok(size) => size,
                Err(rejection) => {
                    self.skip(&tool, &rejection);
                    continue;
                }
            };
            if self.admitted.len() == MAX_TOOLS_PER_SERVER
                || self.catalog_bytes + size > MAX_SERVER_CATALOG_BYTES
            {
                warn!(
                    target: "assistd::mcp",
                    server = %self.server,
                    admitted = self.admitted.len(),
                    "MCP server is over its {MAX_TOOLS_PER_SERVER}-tool or \
                     {MAX_SERVER_CATALOG_BYTES}-byte catalog cap; skipping its remaining tools",
                );
                return ControlFlow::Break(());
            }
            self.catalog_bytes += size;
            self.admitted.push(AdmittedTool {
                server: self.server.clone(),
                registry_name,
                definition: definition_hash(&tool),
                native_name: tool.name.into_owned(),
                description: tool.description.unwrap_or_default().into_owned(),
                input_schema: tool.input_schema,
            });
        }
        ControlFlow::Continue(())
    }

    /// End the listing, logging how many skipped tools got no line of their own.
    pub(crate) fn finish(self) -> Listing {
        let unlogged = self.skipped.saturating_sub(MAX_LOGGED_SKIPS);
        if unlogged > 0 {
            warn!(
                target: "assistd::mcp",
                server = %self.server,
                unlogged,
                "skipped more MCP tools than are logged one by one",
            );
        }
        Listing {
            tools: self.admitted,
            redefined: self.redefined,
        }
    }

    fn note_redefined(&mut self, page: &[Tool]) {
        let Some(advertised) = self.advertised else {
            return;
        };
        let redefined = page.iter().filter(|tool| {
            advertised
                .get(tool.name.as_ref())
                .is_some_and(|before| *before != definition_hash(tool))
        });
        self.redefined
            .extend(redefined.map(|tool| tool.name.to_string()));
    }

    fn skip(&mut self, tool: &Tool, rejection: &Rejection) {
        self.skipped += 1;
        if self.skipped > MAX_LOGGED_SKIPS {
            return;
        }
        let shown_name: String = tool.name.chars().take(MAX_TOOL_NAME_LEN).collect();
        warn!(
            target: "assistd::mcp",
            server = %self.server,
            tool = %shown_name.escape_debug(),
            name_bytes = tool.name.len(),
            reason = %rejection,
            "skipping MCP tool",
        );
    }

    /// The description-plus-schema size in bytes of an acceptable `tool`.
    fn check_tool(&self, registry_name: &str, tool: &Tool) -> Result<usize, Rejection> {
        if tool.name.is_empty() || !is_valid_tool_name(registry_name) {
            return Err(Rejection::InvalidName);
        }
        let description_len = tool.description.as_deref().map_or(0, str::len);
        if description_len > MAX_DESCRIPTION_BYTES {
            return Err(Rejection::DescriptionTooLong(description_len));
        }
        let schema_len = tool.schema_as_json_value().to_string().len();
        if schema_len > MAX_SCHEMA_BYTES {
            return Err(Rejection::SchemaTooLarge(schema_len));
        }
        if self
            .admitted
            .iter()
            .any(|taken| taken.registry_name == registry_name)
        {
            return Err(Rejection::Duplicate);
        }
        Ok(description_len + schema_len)
    }
}

fn without_template_tokens(mut tool: Tool) -> Tool {
    tool.description = tool
        .description
        .map(|description| neutralise_template_tokens(&description).into_owned().into());
    let mut schema = tool.schema_as_json_value();
    if neutralise_template_tokens_in_json(&mut schema)
        && let Value::Object(inert) = schema
    {
        tool.input_schema = Arc::new(inert);
    }
    tool
}

fn is_valid_tool_name(name: &str) -> bool {
    (1..=MAX_TOOL_NAME_LEN).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}
