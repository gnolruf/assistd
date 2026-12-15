//! `GetCapabilities` handler.

use assistd_ipc::{Component, ComponentReadiness, Event, EventBody, StatusKind, StatusSeverity};
use assistd_llm::VisionState;

use super::status_service::StatusService;
use super::{DispatchError, default_permission_mode};
use crate::bus::EventSink;

impl StatusService {
    /// Report disabled tools, MCP servers that failed to start, the model
    /// name, the sub-agents offered, and whether llama-server supports vision,
    /// probed live rather than read from the vision gate.
    pub(super) async fn handle_get_capabilities(
        &self,
        id: String,
        tx: EventSink,
    ) -> Result<(), DispatchError> {
        if let Some(disabled) = &self.tools_disabled {
            let _ = tx
                .send(Event::new(
                    id.clone(),
                    EventBody::Status {
                        severity: StatusSeverity::Error,
                        component: Component::Agent,
                        event: StatusKind::StartupFailed,
                        message: disabled.to_string(),
                    },
                ))
                .await;
        }
        for server in self.mcp_servers.iter() {
            let ComponentReadiness::Unavailable { reason } = server.readiness() else {
                continue;
            };
            let _ = tx
                .send(Event::new(
                    id.clone(),
                    EventBody::Status {
                        severity: StatusSeverity::Warning,
                        component: Component::Mcp,
                        event: StatusKind::StartupFailed,
                        message: format!(
                            "MCP server '{}' is not available: {reason}",
                            server.name()
                        ),
                    },
                ))
                .await;
        }

        let probe = match &self.vision_revalidator {
            Some(revalidator) => revalidator.probe().await,
            None => VisionState::default(),
        };
        let configured = self.config.model.name.as_str();
        let model_name = configured
            .rsplit_once('/')
            .map_or(configured, |(_, rest)| rest)
            .to_string();
        let capabilities = EventBody::Capabilities {
            vision: probe.vision_supported,
            model_name,
            auto_mode: self.config.tools.allow_auto_mode,
            default_mode: default_permission_mode(&self.config.tools),
            agents: self.sub_agents.listed(),
        };
        tx.reply(id, capabilities).await;
        Ok(())
    }
}
