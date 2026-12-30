//! The transport-independent half of an MCP session: the `rmcp` peer requests go through,
//! the lifeline that ends with the session, and the connector that opens both.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use futures_util::FutureExt;
use futures_util::future::BoxFuture;
use rmcp::model::{
    CallToolRequestParams, CallToolResult, ClientCapabilities, ClientConfig, Implementation,
    PaginatedRequestParams, ProtocolVersion,
};
use rmcp::service::{
    ClientCacheConfig, Peer, RoleClient, RunningService, RunningServiceCancellationToken,
    ServiceError,
};
use serde_json::Value;
use tracing::warn;

use assistd_config::mcp::is_loopback_host;

use crate::Reach;
use crate::admission::{Admission, Listing, MAX_TOOLS_PER_SERVER};
use crate::error::McpError;
use crate::stdio::{self, ChildLifeline, StdioConfig};
use crate::streamable::{self, HttpConfig, HttpLifeline};

/// Longest message read from a server, as a stdio line, a JSON body or one SSE event: a
/// largest accepted image base64-encoded, plus envelope.
pub(crate) const MAX_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

/// Most pages of a tool listing read from a server: enough for one tool on each.
const MAX_LISTED_PAGES: usize = MAX_TOOLS_PER_SERVER;

/// The requesting side of an open session; every request is bounded by `request_timeout`.
#[derive(Debug)]
pub(crate) struct McpPeer {
    peer: Peer<RoleClient>,
    request_timeout: Duration,
}

impl McpPeer {
    /// Turns off `peer`'s response cache, which would keep every page of a tool listing for as
    /// long as the server asks.
    pub(crate) async fn new(peer: Peer<RoleClient>, request_timeout: Duration) -> Self {
        peer.set_response_cache_config(ClientCacheConfig::disabled())
            .await;
        Self {
            peer,
            request_timeout,
        }
    }

    async fn within_timeout<T>(
        &self,
        request: impl Future<Output = Result<T, ServiceError>>,
    ) -> Result<T, McpError> {
        tokio::time::timeout(self.request_timeout, request)
            .await
            .map_err(|_| McpError::RequestTimeout(self.request_timeout))?
            .map_err(McpError::from)
    }

    /// The server's tools that pass `admission`, read a page at a time until its budget or
    /// [`MAX_LISTED_PAGES`] runs out.
    pub(crate) async fn list_tools(&self, admission: Admission<'_>) -> Result<Listing, McpError> {
        self.within_timeout(self.admit_pages(admission)).await
    }

    async fn admit_pages(&self, mut admission: Admission<'_>) -> Result<Listing, ServiceError> {
        let mut cursor = None;
        for _ in 0..MAX_LISTED_PAGES {
            let params = PaginatedRequestParams::default().with_cursor(cursor);
            let page = self.peer.list_tools(Some(params)).await?;
            cursor = page.next_cursor;
            if admission.admit_page(page.tools).is_break() || cursor.is_none() {
                return Ok(admission.finish());
            }
        }
        warn!(
            target: "assistd::mcp",
            server = %admission.server(),
            "MCP server lists its tools in more than {MAX_LISTED_PAGES} pages; skipping the rest",
        );
        Ok(admission.finish())
    }

    pub(crate) async fn invoke(
        &self,
        name: &str,
        arguments: Value,
    ) -> Result<CallToolResult, McpError> {
        let mut params = CallToolRequestParams::new(name.to_owned());
        params.arguments = match arguments {
            Value::Object(arguments) => Some(arguments),
            Value::Null => None,
            _ => return Err(McpError::ArgumentsNotObject),
        };
        self.within_timeout(self.peer.call_tool(params)).await
    }
}

/// The running `rmcp` service of an open session. Waiting for its end does not give it up, so
/// a session still running can be closed.
pub(crate) struct OpenService {
    /// `None` once the service has stopped.
    running: Option<BoxFuture<'static, ()>>,
    canceller: RunningServiceCancellationToken,
}

impl OpenService {
    pub(crate) fn new(service: RunningService<RoleClient, ClientConfig>) -> Self {
        let canceller = service.cancellation_token();
        let running = async move {
            let _ = service.waiting().await;
        };
        Self {
            running: Some(running.boxed()),
            canceller,
        }
    }

    /// Resolves once the service has stopped. Dropped before then, it can be awaited again.
    pub(crate) async fn wait_for_end(&mut self) {
        if let Some(running) = &mut self.running {
            running.await;
            self.running = None;
        }
    }

    /// Stop a service still running and wait up to `timeout` for its transport to close.
    pub(crate) async fn close(self, timeout: Duration) {
        let Some(running) = self.running else {
            return;
        };
        self.canceller.cancel();
        let _ = tokio::time::timeout(timeout, running).await;
    }
}

impl fmt::Debug for OpenService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenService")
            .field("stopped", &self.running.is_none())
            .finish_non_exhaustive()
    }
}

/// What keeps a session alive: it resolves once the session ends and can be told to stop.
#[derive(Debug)]
pub(crate) enum Lifeline {
    Stdio(Box<ChildLifeline>),
    Http(HttpLifeline),
}

impl Lifeline {
    /// Resolves when the session can no longer answer.
    pub(crate) async fn wait_for_end(&mut self) {
        match self {
            Self::Stdio(child) => child.wait_for_death().await,
            Self::Http(session) => session.wait_for_end().await,
        }
    }

    /// Close the session, giving it `term_timeout` to wind down before it is forced.
    pub(crate) async fn shutdown(self, term_timeout: Duration) {
        match self {
            Self::Stdio(child) => child.shutdown(term_timeout).await,
            Self::Http(session) => session.shutdown(term_timeout).await,
        }
    }
}

/// How to open a fresh session to one configured server: spawn it, or reach it by URL.
#[derive(Debug, Clone)]
pub enum Connector {
    Stdio(StdioConfig),
    Http(Box<HttpConfig>),
}

impl Connector {
    pub(crate) fn reach(&self) -> Reach {
        match self {
            Self::Stdio(cfg) if !cfg.network => Reach::ThisMachine,
            Self::Stdio(_) => Reach::Network,
            Self::Http(cfg) if cfg.url.host().as_ref().is_some_and(is_loopback_host) => {
                Reach::Network
            }
            Self::Http(_) => Reach::Remote,
        }
    }

    /// Open a session and run the initialize handshake; errors if either fails.
    pub(crate) async fn open(&self) -> Result<(Arc<McpPeer>, Lifeline), McpError> {
        match self {
            Self::Stdio(cfg) => {
                let (peer, child) = stdio::connect(cfg).await?;
                Ok((Arc::new(peer), Lifeline::Stdio(Box::new(child))))
            }
            Self::Http(cfg) => {
                let (peer, session) = streamable::connect(cfg).await?;
                Ok((Arc::new(peer), Lifeline::Http(session)))
            }
        }
    }
}

/// The client identity, capabilities and protocol version sent in every initialize handshake.
pub(crate) fn client_config() -> ClientConfig {
    ClientConfig::new(
        ClientCapabilities::default(),
        Implementation::new("assistd", env!("CARGO_PKG_VERSION")),
    )
    .with_protocol_version(ProtocolVersion::LATEST_WITH_INITIALIZE)
}
