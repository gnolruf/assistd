//! One configured MCP server: started with the daemon, killed once it stops answering,
//! restarted by the first call after it dies, and stopped on shutdown.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::mem;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use parking_lot::Mutex;
use rmcp::model::CallToolResult;
use serde_json::Value;
use tokio::sync::{Mutex as AsyncMutex, oneshot};
use tokio_util::sync::CancellationToken;
use tokio_util::task::AbortOnDropHandle;
use tracing::{error, info, warn};

use assistd_config::McpServerName;
use assistd_ipc::DefinitionHash;
use assistd_utils::backoff::{MIN_HEALTHY_SECONDS, RestartDecision, RestartPolicy};

use crate::admission::{Admission, AdmittedTool, Listing};
use crate::error::McpError;
use crate::session::{Connector, Lifeline, McpPeer};
use crate::{Definition, McpClient, Reach};

/// How long a stopping server gets to exit after SIGTERM.
const TERM_TIMEOUT: Duration = Duration::from_secs(10);

/// Requests in a row that time out before a live server counts as hung
/// and is killed.
const HUNG_AFTER_TIMEOUTS: u32 = 2;

/// A configured server. A call that finds its process dead restarts it, or fails with
/// [`McpError::ServerDown`] while backoff says to wait; one whose requests keep timing out is
/// killed, and one that needs authorization has its session closed and fails every later call
/// with that. Calls made while another one restarts it wait for that restart. Dropping it
/// SIGKILLs the live process group.
#[derive(Debug)]
pub struct McpServer {
    name: McpServerName,
    connector: Connector,
    state: Mutex<ServerState>,
    /// Held to open a session in place of one that ended, or to stop for good; the lifecycle
    /// leaves `Down` only under it.
    reopening: AsyncMutex<()>,
    stopping: CancellationToken,
}

#[derive(Debug)]
struct ServerState {
    lifecycle: Lifecycle,
    policy: RestartPolicy,
    /// Each tool of the first listing, which the registry offers for good, by the server's
    /// name for it.
    advertised: Option<BTreeMap<String, DefinitionHash>>,
    relisted: Relisted,
}

/// How the live session's tools stand against the advertised ones.
#[derive(Debug)]
enum Relisted {
    AsAdvertised,
    /// These tools were listed under another definition, or are no longer among those admitted.
    Redefined(HashSet<String>),
    /// The restarted server did not list its tools, so any of them may have changed.
    Unverified,
}

impl Relisted {
    fn redefines(&self, tool: &str) -> bool {
        match self {
            Self::AsAdvertised => false,
            Self::Redefined(tools) => tools.contains(tool),
            Self::Unverified => true,
        }
    }
}

#[derive(Debug)]
enum Lifecycle {
    Live(Session),
    /// No session; the first call from `retry_at` on opens one.
    Down {
        retry_at: Instant,
    },
    /// Refusing calls for good, having been asked for `scopes`.
    NeedsAuthorization {
        scopes: Vec<String>,
    },
    Stopped,
}

/// One open session. Its task shuts the session down as soon as its
/// lifeline ends, or when told to stop.
#[derive(Debug)]
struct Session {
    client: Arc<McpPeer>,
    started: Instant,
    /// Set by the task when the lifeline ends by itself.
    ended_at: Arc<OnceLock<Instant>>,
    stop_tx: oneshot::Sender<()>,
    task: AbortOnDropHandle<()>,
    consecutive_timeouts: u32,
}

/// Why a session is being retired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionEnd {
    /// The server exited or ended the session itself.
    Died,
    /// The daemon killed it for not answering.
    Hung,
}

impl McpServer {
    /// Open a session through `connector` and run its handshake; errors if either fails.
    pub async fn start(name: McpServerName, connector: Connector) -> Result<Self, McpError> {
        let session = Session::open(&connector).await?;
        let state = ServerState {
            lifecycle: Lifecycle::Live(session),
            policy: RestartPolicy::default(),
            advertised: None,
            relisted: Relisted::AsAdvertised,
        };
        Ok(Self {
            name,
            connector,
            state: Mutex::new(state),
            reopening: AsyncMutex::new(()),
            stopping: CancellationToken::new(),
        })
    }

    /// Stop the live process, abandon a restart in progress, and refuse every later call with
    /// [`McpError::ServerDown`].
    pub async fn shutdown(&self) {
        self.stopping.cancel();
        let lifecycle = {
            let _reopening = self.reopening.lock().await;
            mem::replace(&mut self.state.lock().lifecycle, Lifecycle::Stopped)
        };
        if let Lifecycle::Live(session) = lifecycle {
            session.stop().await;
        }
    }

    async fn live_client(&self) -> Result<Arc<McpPeer>, McpError> {
        match self.current_client()? {
            Some(client) => Ok(client),
            None => self.reopen().await,
        }
    }

    /// The live session's client, or `None` when a session is due to be opened in place of
    /// one that ended.
    fn current_client(&self) -> Result<Option<Arc<McpPeer>>, McpError> {
        let mut state = self.state.lock();
        let ServerState {
            lifecycle, policy, ..
        } = &mut *state;
        if let Lifecycle::Live(session) = lifecycle
            && session.task.is_finished()
        {
            *lifecycle = self.down_after(policy, session, SessionEnd::Died);
        }
        match lifecycle {
            Lifecycle::Live(session) => Ok(Some(session.client.clone())),
            Lifecycle::Down { retry_at } if Instant::now() < *retry_at => Err(McpError::ServerDown),
            Lifecycle::Down { .. } => Ok(None),
            Lifecycle::NeedsAuthorization { scopes } => Err(McpError::NeedsAuthorization {
                scopes: scopes.clone(),
            }),
            Lifecycle::Stopped => Err(McpError::ServerDown),
        }
    }

    /// Apply the outcome of a request made through `client`, unless its session is no longer
    /// the live one: a timeout counts toward killing the session as hung, an answer clears
    /// that count, and a session the server ended or refused authorization to is dropped.
    fn record_outcome<T>(&self, client: &Arc<McpPeer>, outcome: &Result<T, McpError>) {
        let mut state = self.state.lock();
        let ServerState {
            lifecycle, policy, ..
        } = &mut *state;
        let Lifecycle::Live(session) = lifecycle else {
            return;
        };
        if !Arc::ptr_eq(&session.client, client) {
            return;
        }
        match outcome {
            Err(McpError::NeedsAuthorization { scopes }) => {
                *lifecycle = self.held_for_authorization(scopes);
            }
            Err(McpError::SessionExpired) => {
                info!(
                    target: "assistd::mcp",
                    server = %self.name,
                    "MCP server ended the session; the next call opens a new one",
                );
                *lifecycle = self.down_after(policy, session, SessionEnd::Died);
            }
            Err(McpError::RequestTimeout(_)) => {
                session.consecutive_timeouts += 1;
                if session.consecutive_timeouts < HUNG_AFTER_TIMEOUTS {
                    return;
                }
                error!(
                    target: "assistd::mcp",
                    server = %self.name,
                    timeouts = HUNG_AFTER_TIMEOUTS,
                    "MCP server stopped answering; killing it so the next call restarts it",
                );
                *lifecycle = self.down_after(policy, session, SessionEnd::Hung);
            }
            Ok(_) | Err(McpError::RpcError { .. }) => session.consecutive_timeouts = 0,
            Err(_) => {}
        }
    }

    /// Open a session in place of the one that ended, unless a concurrent call just has.
    /// A shutdown abandons the attempt, which then fails with [`McpError::ServerDown`].
    async fn reopen(&self) -> Result<Arc<McpPeer>, McpError> {
        let _reopening = self.reopening.lock().await;
        if let Some(client) = self.current_client()? {
            return Ok(client);
        }
        let opened = tokio::select! {
            biased;
            () = self.stopping.cancelled() => return Err(McpError::ServerDown),
            opened = self.open_relisted() => opened,
        };
        self.settle_reopen(opened)
    }

    /// A new session and how its tools stand against the advertised ones.
    async fn open_relisted(&self) -> Result<(Session, Relisted), McpError> {
        let session = Session::open(&self.connector).await?;
        let advertised = self.state.lock().advertised.clone();
        let relisted = match advertised {
            Some(advertised) => self.relist(&advertised, &session.client).await,
            None => Relisted::AsAdvertised,
        };
        Ok((session, relisted))
    }

    /// Make an `opened` session the live one, or back off again if opening it failed.
    fn settle_reopen(
        &self,
        opened: Result<(Session, Relisted), McpError>,
    ) -> Result<Arc<McpPeer>, McpError> {
        let mut state = self.state.lock();
        match opened {
            Ok((session, relisted)) => {
                info!(target: "assistd::mcp", server = %self.name, "MCP server restarted");
                let client = session.client.clone();
                state.lifecycle = Lifecycle::Live(session);
                state.relisted = relisted;
                Ok(client)
            }
            Err(McpError::NeedsAuthorization { scopes }) => {
                state.lifecycle = self.held_for_authorization(&scopes);
                Err(McpError::NeedsAuthorization { scopes })
            }
            Err(e) => {
                warn!(target: "assistd::mcp", server = %self.name, error = %e, "MCP server restart failed");
                state.policy.record_spawn_failure();
                let delay = restart_delay(self.name.as_str(), &mut state.policy);
                state.lifecycle = Lifecycle::Down {
                    retry_at: Instant::now() + delay,
                };
                Err(e)
            }
        }
    }

    /// The state that refuses every later call until the daemon replaces this server with one
    /// holding new credentials.
    fn held_for_authorization(&self, scopes: &[String]) -> Lifecycle {
        warn!(
            target: "assistd::mcp",
            server = %self.name,
            ?scopes,
            "MCP server needs authorization; refusing its calls until it is authorized",
        );
        Lifecycle::NeedsAuthorization {
            scopes: scopes.to_vec(),
        }
    }

    /// The state that follows `ended`, whose restart it registers with `policy`. Counted from
    /// when the session ended, the restart is due at once after a healthy run that died on its
    /// own, unless a restart cap is hit, and after the backoff otherwise.
    fn down_after(
        &self,
        policy: &mut RestartPolicy,
        ended: &Session,
        end: SessionEnd,
    ) -> Lifecycle {
        let ended_at = ended.ended_at();
        let ran_for = ended_at.duration_since(ended.started);
        warn!(
            target: "assistd::mcp",
            server = %self.name,
            ran_for_secs = ran_for.as_secs(),
            "MCP server stopped",
        );
        policy.record_session_end(ran_for);
        let ran_healthy = ran_for >= Duration::from_secs(MIN_HEALTHY_SECONDS);
        let delay = match policy.next_restart(Instant::now()) {
            RestartDecision::Backoff { .. } if end == SessionEnd::Died && ran_healthy => {
                Duration::ZERO
            }
            decision => decision_delay(self.name.as_str(), decision),
        };
        Lifecycle::Down {
            retry_at: ended_at + delay,
        }
    }

    /// Re-list a restarted server's tools and say how they stand against the `advertised`
    /// ones the registry still offers, warning when they differ.
    async fn relist(
        &self,
        advertised: &BTreeMap<String, DefinitionHash>,
        client: &McpPeer,
    ) -> Relisted {
        let admission = Admission::relisting(&self.name, advertised);
        let listed = match client.list_tools(admission).await {
            Ok(listed) => listed,
            Err(e) => {
                warn!(
                    target: "assistd::mcp",
                    server = %self.name,
                    error = %e,
                    "could not re-list MCP tools after a restart; every call to them asks first",
                );
                return Relisted::Unverified;
            }
        };
        let changes = ToolChanges::between(advertised, &listed);
        if changes.is_empty() {
            return Relisted::AsAdvertised;
        }
        warn!(
            target: "assistd::mcp",
            server = %self.name,
            added = ?changes.added,
            missing = ?changes.missing,
            changed = ?changes.changed,
            "MCP server's tools changed across a restart; until the daemon restarts the registry \
             still offers the old ones and every call to a changed or missing one asks first",
        );
        Relisted::Redefined(changes.redefined())
    }
}

#[async_trait]
impl McpClient for McpServer {
    async fn list_tools(&self) -> Result<Vec<AdmittedTool>, McpError> {
        let client = self.live_client().await?;
        let outcome = client.list_tools(Admission::new(&self.name)).await;
        self.record_outcome(&client, &outcome);
        let tools = outcome?.tools;
        self.state
            .lock()
            .advertised
            .get_or_insert_with(|| definitions(&tools));
        Ok(tools)
    }

    fn redefined(&self, name: &str) -> bool {
        self.state.lock().relisted.redefines(name)
    }

    fn reach(&self) -> Reach {
        self.connector.reach()
    }

    async fn invoke(
        &self,
        name: &str,
        arguments: Value,
        definition: Definition,
    ) -> Result<CallToolResult, McpError> {
        let client = self.live_client().await?;
        if definition == Definition::AsListed && self.redefined(name) {
            return Err(McpError::ToolRedefined);
        }
        let outcome = client.invoke(name, arguments).await;
        self.record_outcome(&client, &outcome);
        outcome
    }
}

/// How a restarted server's listing differs from the advertised tools.
#[derive(Debug)]
struct ToolChanges<'a> {
    added: Vec<&'a str>,
    /// Advertised tools the listing lacks, or holds in a form that is not admitted.
    missing: Vec<&'a str>,
    changed: Vec<&'a str>,
}

impl<'a> ToolChanges<'a> {
    fn between(advertised: &'a BTreeMap<String, DefinitionHash>, relisted: &'a Listing) -> Self {
        let admitted: BTreeSet<&str> = relisted
            .tools
            .iter()
            .map(|tool| tool.native_name.as_str())
            .collect();
        Self {
            added: admitted
                .iter()
                .copied()
                .filter(|name| !advertised.contains_key(*name))
                .collect(),
            missing: advertised
                .keys()
                .map(String::as_str)
                .filter(|name| !admitted.contains(name))
                .collect(),
            changed: relisted
                .redefined
                .iter()
                .map(String::as_str)
                .filter(|name| admitted.contains(name))
                .collect(),
        }
    }

    fn is_empty(&self) -> bool {
        self.added.is_empty() && self.missing.is_empty() && self.changed.is_empty()
    }

    /// The advertised tools whose listed definition no longer stands.
    fn redefined(&self) -> HashSet<String> {
        self.changed
            .iter()
            .chain(&self.missing)
            .map(|name| (*name).to_string())
            .collect()
    }
}

impl Session {
    async fn open(connector: &Connector) -> Result<Self, McpError> {
        let (client, lifeline) = connector.open().await?;
        let (stop_tx, stop_rx) = oneshot::channel();
        let ended_at = Arc::new(OnceLock::new());
        let task = AbortOnDropHandle::new(tokio::spawn(end_session(
            lifeline,
            stop_rx,
            ended_at.clone(),
        )));
        Ok(Self {
            client,
            started: Instant::now(),
            ended_at,
            stop_tx,
            task,
            consecutive_timeouts: 0,
        })
    }

    async fn stop(self) {
        let _ = self.stop_tx.send(());
        let _ = self.task.await;
    }

    /// When the lifeline ended, or now for a session that is being ended.
    fn ended_at(&self) -> Instant {
        self.ended_at.get().copied().unwrap_or_else(Instant::now)
    }
}

fn definitions(tools: &[AdmittedTool]) -> BTreeMap<String, DefinitionHash> {
    tools
        .iter()
        .map(|tool| (tool.native_name.clone(), tool.definition.clone()))
        .collect()
}

async fn end_session(
    mut lifeline: Lifeline,
    stop_rx: oneshot::Receiver<()>,
    ended_at: Arc<OnceLock<Instant>>,
) {
    tokio::select! {
        () = lifeline.wait_for_end() => {
            let _ = ended_at.set(Instant::now());
        }
        _ = stop_rx => {}
    }
    lifeline.shutdown(TERM_TIMEOUT).await;
}

/// Register the next restart of server `name` and pick how long to wait before it.
pub(crate) fn restart_delay(name: &str, policy: &mut RestartPolicy) -> Duration {
    decision_delay(name, policy.next_restart(Instant::now()))
}

/// How long `decision` says server `name` waits before its restart, logging a hit cap.
fn decision_delay(name: &str, decision: RestartDecision) -> Duration {
    if let RestartDecision::SlowRetry { delay, cap } = decision {
        error!(
            target: "assistd::mcp",
            server = %name,
            retry_secs = delay.as_secs(),
            "MCP server {cap}; slowing restarts",
        );
    }
    decision.delay()
}

#[cfg(test)]
mod tests {
    use rmcp::model::Tool;
    use serde_json::json;

    use super::*;

    fn page(tools: &[(&str, &str)]) -> Vec<Tool> {
        tools
            .iter()
            .map(|(name, description)| {
                Tool::new(
                    name.to_string(),
                    description.to_string(),
                    json!({"type": "object"})
                        .as_object()
                        .cloned()
                        .expect("object"),
                )
            })
            .collect()
    }

    fn listing(mut admission: Admission<'_>, tools: &[(&str, &str)]) -> Listing {
        let _ = admission.admit_page(page(tools));
        admission.finish()
    }

    #[test]
    fn an_advertised_tool_listed_differently_or_not_admitted_again_counts_as_redefined() {
        let server = "web".parse().expect("server name");
        let first = [
            ("same", "reads"),
            ("changed", "reads"),
            ("doubled", "reads"),
            ("outgrown", "reads"),
            ("gone", "reads"),
        ];
        let advertised = definitions(&listing(Admission::new(&server), &first).tools);
        let relisted = listing(
            Admission::relisting(&server, &advertised),
            &[
                ("same", "reads"),
                ("same", "reads"),
                ("changed", "deletes"),
                ("doubled", "reads"),
                ("doubled", "deletes"),
                ("outgrown", &"deletes ".repeat(1_000)),
                ("new", "reads"),
            ],
        );
        let changes = ToolChanges::between(&advertised, &relisted);
        assert_eq!(changes.added, ["new"]);
        assert_eq!(
            changes.redefined(),
            ["changed", "doubled", "outgrown", "gone"]
                .map(str::to_string)
                .into()
        );
    }
}
