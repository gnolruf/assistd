//! `Subsystems`: LLM, voice, presence, tools, and WM handles owned by
//! `AppState`.

use std::sync::Arc;

use parking_lot::RwLock;

use assistd_documents::Extractor;
use assistd_ipc::{ComponentReadiness, McpServerState, McpTransportKind};
use assistd_llm::{LlmBackend, SlotStash};
use assistd_tools::{OpenPrompts, ToolCatalog, ToolRegistry, ToolsDisabled, WatchedPaths};
use assistd_utils::child_server::ChildServerStatus;
use assistd_utils::readiness::{Readiness, ReadinessCell};
use assistd_voice::VoiceManager;
use assistd_wm::Abilities;

use super::mcp_handlers::McpAccounts;
use crate::agent::OfferedAgents;
use crate::documents::DocumentIndex;
use crate::planner::PlanningTools;
use crate::{PresenceManager, VisionRevalidator};

/// A configured MCP server and where it stands.
#[derive(Debug)]
pub struct McpServerStatus {
    name: String,
    transport: McpTransportKind,
    state: RwLock<McpServerState>,
}

impl McpServerStatus {
    pub fn starting(name: String, transport: McpTransportKind) -> Self {
        Self {
            name,
            transport,
            state: RwLock::new(McpServerState::Starting),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn transport(&self) -> McpTransportKind {
        self.transport
    }

    pub fn state(&self) -> McpServerState {
        self.state.read().clone()
    }

    pub fn set(&self, state: McpServerState) {
        *self.state.write() = state;
    }

    /// The state as background-subsystem readiness.
    pub fn readiness(&self) -> ComponentReadiness {
        let state = self.state.read();
        match state.unavailable_reason(&self.name) {
            Some(reason) => ComponentReadiness::Unavailable { reason },
            None if *state == McpServerState::Ready => ComponentReadiness::Ready,
            None => ComponentReadiness::Starting,
        }
    }
}

/// Handles to the long-lived daemon subsystems.
#[derive(Debug)]
pub struct Subsystems {
    pub llm: Arc<dyn LlmBackend>,
    pub presence: Arc<PresenceManager>,
    pub tools: Arc<ToolCatalog>,
    /// The sub-agents the `relay` among `tools` runs.
    pub sub_agents: OfferedAgents,
    /// What planning turns may use.
    pub planning: PlanningTools,
    pub voice: Arc<VoiceManager>,
    pub compositor: Abilities,
    pub vision_revalidator: Option<Arc<VisionRevalidator>>,
    pub mcp_servers: Arc<[McpServerStatus]>,
    /// Signs OAuth MCP servers in and out; `None` while MCP is off.
    pub mcp_accounts: Option<Arc<dyn McpAccounts>>,
    /// Readiness of the SearXNG instance web search goes through.
    pub web_search: Arc<ReadinessCell<ChildServerStatus>>,
    /// Extracts the text of files under the index roots.
    pub documents: Arc<Extractor>,
    /// Where an index pass is asked for, and what the last ones did.
    pub document_index: Arc<DocumentIndex>,
    pub tools_disabled: Option<ToolsDisabled>,
    /// The paths saved tasks watch, as the tool sandbox reads them.
    pub watched_paths: Arc<WatchedPaths>,
    /// Counts the prompts the user has yet to answer, as the tools read it.
    pub open_prompts: OpenPrompts,
    /// Keeps each holder's slot state while another uses the slot.
    pub slot_stash: Option<Arc<SlotStash>>,
}

impl Subsystems {
    /// Bundle the required subsystems, with no sub-agents, no planning tools, no compositor
    /// abilities, no vision revalidator, no MCP servers, no web search, and no document
    /// extraction.
    pub fn new(
        llm: Arc<dyn LlmBackend>,
        presence: Arc<PresenceManager>,
        tools: Arc<ToolRegistry>,
        voice: Arc<VoiceManager>,
    ) -> Self {
        Self {
            llm,
            presence,
            tools: Arc::new(ToolCatalog::new(tools)),
            sub_agents: OfferedAgents::default(),
            planning: PlanningTools::default(),
            voice,
            compositor: Abilities::none(),
            vision_revalidator: None,
            mcp_servers: Arc::default(),
            mcp_accounts: None,
            web_search: Arc::new(ReadinessCell::new(Readiness::Unavailable(
                "not configured".into(),
            ))),
            documents: Arc::new(Extractor::unavailable("not configured")),
            document_index: Arc::default(),
            tools_disabled: None,
            watched_paths: Arc::default(),
            open_prompts: OpenPrompts::default(),
            slot_stash: None,
        }
    }

    /// Report the paths saved tasks watch to `watched_paths`, which the tool sandbox reads.
    pub fn with_watched_paths(mut self, watched_paths: Arc<WatchedPaths>) -> Self {
        self.watched_paths = watched_paths;
        self
    }

    /// Count the prompts the user has yet to answer in `open_prompts`, which the tools read.
    pub fn with_open_prompts(mut self, open_prompts: OpenPrompts) -> Self {
        self.open_prompts = open_prompts;
        self
    }

    /// Let a turn or a task be handed to one of `sub_agents`, which the tools' `relay` runs.
    pub fn with_sub_agents(mut self, sub_agents: OfferedAgents) -> Self {
        self.sub_agents = sub_agents;
        self
    }

    /// Give planning turns `planning`.
    pub fn with_planning_tools(mut self, planning: PlanningTools) -> Self {
        self.planning = planning;
        self
    }

    /// Use the abilities of the session's compositor.
    pub fn with_compositor(mut self, compositor: Abilities) -> Self {
        self.compositor = compositor;
        self
    }

    /// Attach a vision revalidator.
    pub fn with_vision_revalidator(mut self, revalidator: Arc<VisionRevalidator>) -> Self {
        self.vision_revalidator = Some(revalidator);
        self
    }

    /// Track the configured MCP servers, signing them in and out through `accounts`; `None`
    /// while MCP is off.
    pub fn with_mcp_servers(
        mut self,
        servers: Vec<McpServerStatus>,
        accounts: Option<Arc<impl McpAccounts + 'static>>,
    ) -> Self {
        self.mcp_servers = servers.into();
        self.mcp_accounts = accounts.map(|accounts| accounts as Arc<dyn McpAccounts>);
        self
    }

    /// Track the web search instance's startup.
    pub fn with_web_search(mut self, web_search: Arc<ReadinessCell<ChildServerStatus>>) -> Self {
        self.web_search = web_search;
        self
    }

    /// Extract document text through `documents`.
    pub fn with_documents(mut self, documents: Arc<Extractor>) -> Self {
        self.documents = documents;
        self
    }

    /// Keep each holder's slot state in `slot_stash` while another uses the slot.
    pub fn with_slot_stash(mut self, slot_stash: Arc<SlotStash>) -> Self {
        self.slot_stash = Some(slot_stash);
        self
    }

    /// Record why the model is offered no tools, if it is not.
    pub fn with_tools_disabled(mut self, disabled: Option<ToolsDisabled>) -> Self {
        self.tools_disabled = disabled;
        self
    }
}
