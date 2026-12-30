//! MCP servers run as child processes and spoken to over their
//! stdin/stdout by `rmcp`; stderr is forwarded to tracing.

use std::fmt;
use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use futures_util::future::BoxFuture;
use rmcp::ServiceExt;
use tokio::io::{AsyncRead, ReadBuf};
use tokio::process::{Child, ChildStderr};
use tokio_util::task::AbortOnDropHandle;
use tracing::{debug, info, warn};

use assistd_tools::{
    SandboxedServer, ServerLocks, ServerProcess, ServerSandbox, ServerSandboxError,
};
use assistd_utils::log_lines::forward_lines;
use assistd_utils::process_group::ProcessGroup;

use crate::error::McpError;
use crate::session::{MAX_MESSAGE_BYTES, McpPeer, OpenService, client_config};

/// How long a shutdown waits for the MCP session to close the child's
/// stdin before signalling the process group.
const SESSION_CLOSE_TIMEOUT: Duration = Duration::from_millis(500);

/// Starts a server's process with its stdin, stdout and stderr piped, leading
/// its own process group.
pub type ServerSpawner =
    Arc<dyn Fn() -> BoxFuture<'static, Result<ServerProcess, ServerSandboxError>> + Send + Sync>;

/// Per-server stdio transport configuration.
#[derive(Clone)]
pub struct StdioConfig {
    pub spawner: ServerSpawner,
    /// Bounds the initialize handshake and every request.
    pub request_timeout: Duration,
    /// Server name used in tracing logs.
    pub label: String,
    /// Whether the server can reach beyond this machine.
    pub network: bool,
}

impl StdioConfig {
    /// Config that starts its server, taken to reach the network, with `spawner` and a 30s
    /// request timeout.
    pub fn new(label: impl Into<String>, spawner: ServerSpawner) -> Self {
        Self {
            spawner,
            request_timeout: Duration::from_secs(30),
            label: label.into(),
            network: true,
        }
    }

    /// Config that starts `server` in `sandbox` with a 30s request timeout.
    pub fn sandboxed(
        label: impl Into<String>,
        sandbox: Arc<ServerSandbox>,
        server: SandboxedServer,
    ) -> Self {
        let network = server.network;
        let server = Arc::new(server);
        let spawner: ServerSpawner = Arc::new(move || {
            let (sandbox, server) = (Arc::clone(&sandbox), Arc::clone(&server));
            Box::pin(async move { sandbox.spawn(&server).await })
        });
        Self {
            network,
            ..Self::new(label, spawner)
        }
    }
}

impl fmt::Debug for StdioConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StdioConfig")
            .field("request_timeout", &self.request_timeout)
            .field("label", &self.label)
            .field("network", &self.network)
            .finish_non_exhaustive()
    }
}

/// Spawn the server in its own process group and run the initialize handshake.
/// Errors if either fails; a failed handshake kills the child.
pub(crate) async fn connect(cfg: &StdioConfig) -> Result<(McpPeer, ChildLifeline), McpError> {
    let (ServerProcess { mut child, locks }, group) = spawn_child(cfg).await?;
    let stdout = LineCappedReader::new(child.stdout.take().expect("stdout piped"));
    let stdin = child.stdin.take().expect("stdin piped");
    let stderr = child.stderr.take().expect("stderr piped");
    let stderr_task =
        AbortOnDropHandle::new(tokio::spawn(forward_stderr(stderr, cfg.label.clone())));

    let handshake =
        tokio::time::timeout(cfg.request_timeout, client_config().serve((stdout, stdin))).await;
    let service = match handshake {
        Ok(Ok(service)) => service,
        Ok(Err(e)) => {
            return Err(abandon(child, group, McpError::Initialize(Box::new(e))).await);
        }
        Err(_) => {
            let timeout = McpError::RequestTimeout(cfg.request_timeout);
            return Err(abandon(child, group, timeout).await);
        }
    };

    info!(
        target: "assistd::mcp",
        server = %cfg.label,
        pid = group.id().as_raw_nonzero(),
        "MCP stdio server initialized",
    );
    let peer = McpPeer::new(service.peer().clone(), cfg.request_timeout).await;
    let lifeline = ChildLifeline {
        label: cfg.label.clone(),
        child,
        group,
        locks,
        service: OpenService::new(service),
        stderr_task,
    };
    Ok((peer, lifeline))
}

/// The spawned child plus its MCP session. Dropping it SIGKILLs the
/// child's whole process group.
#[derive(Debug)]
pub(crate) struct ChildLifeline {
    label: String,
    child: Child,
    group: ProcessGroup,
    locks: ServerLocks,
    service: OpenService,
    stderr_task: AbortOnDropHandle<()>,
}

impl ChildLifeline {
    /// Resolves when the child exits, its MCP session ends, or its sandbox no longer
    /// locks the paths tasks watch; a child that can no longer answer or could
    /// start a task counts as dead.
    pub(crate) async fn wait_for_death(&mut self) {
        tokio::select! {
            status = self.group.reap_leader(&mut self.child) => debug!(
                target: "assistd::mcp",
                server = %self.label,
                "MCP child exited: {status:?}",
            ),
            () = self.service.wait_for_end() => debug!(
                target: "assistd::mcp",
                server = %self.label,
                "MCP session ended while the child was still alive",
            ),
            () = self.locks.outdated() => info!(
                target: "assistd::mcp",
                server = %self.label,
                "the paths tasks watch changed where the MCP server can write; stopping it \
                 so the next call starts it with them read-only",
            ),
        }
    }

    /// Close the session, SIGTERM the process group, wait `term_timeout`
    /// for the child, then SIGKILL whatever is left of the group.
    pub(crate) async fn shutdown(self, term_timeout: Duration) {
        let Self {
            label,
            child,
            group,
            service,
            stderr_task,
            ..
        } = self;
        service.close(SESSION_CLOSE_TIMEOUT).await;
        let name = format!("MCP server {label}");
        if let Err(e) = group.terminate(child, term_timeout, &name).await {
            warn!(target: "assistd::mcp", server = %label, "MCP server wait error: {e}");
        }
        let _ = tokio::time::timeout(Duration::from_millis(500), stderr_task).await;
    }
}

/// A server's stdout that fails with `InvalidData` once a line runs past
/// [`MAX_MESSAGE_BYTES`], ending the session instead of buffering an
/// unterminated line without bound.
struct LineCappedReader<R> {
    inner: R,
    line_len: usize,
}

impl<R> LineCappedReader<R> {
    fn new(inner: R) -> Self {
        Self { inner, line_len: 0 }
    }
}

impl<R: AsyncRead + Unpin> AsyncRead for LineCappedReader<R> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        let filled_before = buf.filled().len();
        ready!(Pin::new(&mut this.inner).poll_read(cx, buf))?;
        let read = &buf.filled()[filled_before..];
        this.line_len = match read.iter().rposition(|byte| *byte == b'\n') {
            Some(newline_at) => read.len() - newline_at - 1,
            None => this.line_len + read.len(),
        };
        if this.line_len > MAX_MESSAGE_BYTES {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("MCP server sent a line longer than {MAX_MESSAGE_BYTES} bytes"),
            )));
        }
        Poll::Ready(Ok(()))
    }
}

async fn spawn_child(cfg: &StdioConfig) -> Result<(ServerProcess, ProcessGroup), McpError> {
    let process = (cfg.spawner)().await?;
    let group = ProcessGroup::led_by(&process.child).ok_or_else(|| {
        ServerSandboxError::Spawn(io::Error::other("spawned child reported no pid"))
    })?;
    Ok((process, group))
}

/// SIGKILL the group of a child whose handshake failed, reap it, and
/// hand back `error`.
async fn abandon(mut child: Child, group: ProcessGroup, error: McpError) -> McpError {
    warn!(target: "assistd::mcp", error = %error, "MCP initialize failed; killing the server");
    drop(group);
    let _ = child.wait().await;
    error
}

async fn forward_stderr(stream: ChildStderr, label: String) {
    let forwarded = forward_lines(
        stream,
        |line| warn!(target: "assistd::mcp", server = %label, "{line}"),
    )
    .await;
    if let Err(e) = forwarded {
        warn!(target: "assistd::mcp", server = %label, "stderr read error: {e}");
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncBufReadExt, BufReader};

    use super::*;

    #[tokio::test]
    async fn an_unterminated_line_past_the_cap_fails_the_read() {
        let mut input = b"{\"jsonrpc\":\"2.0\"}\n".to_vec();
        input.resize(input.len() + MAX_MESSAGE_BYTES + 1, b'x');
        let mut reader = BufReader::new(LineCappedReader::new(input.as_slice()));
        let mut line = Vec::new();
        reader.read_until(b'\n', &mut line).await.unwrap();
        assert_eq!(line, b"{\"jsonrpc\":\"2.0\"}\n");
        line.clear();
        let err = reader.read_until(b'\n', &mut line).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(line.len() <= MAX_MESSAGE_BYTES + 8 * 1024);
    }
}
