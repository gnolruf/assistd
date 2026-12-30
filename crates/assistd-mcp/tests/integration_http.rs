//! End-to-end Streamable HTTP tests against an in-process `rmcp` server.

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use assistd_mcp::{
    Connector, Definition, HttpAuth, HttpConfig, McpClient, McpError, McpServer, OAuthConfig,
    Revocation, TokenStore, begin_login, sign_out,
};
use axum::Router;
use axum::extract::Request;
use axum::http::{Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use parking_lot::Mutex;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ListToolsResult,
    PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::RequestContext;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::{ErrorData, RoleServer, ServerHandler};
use serde_json::json;
use tokio::net::{TcpListener, TcpStream};
use tokio_util::task::AbortOnDropHandle;
use url::Url;

/// The client ID stored tokens are issued to.
const CLIENT_ID: &str = "assistd-test";

/// The authorization code the mock authorization server accepts.
const GOOD_CODE: &str = "good-code";

/// More text than one response may carry.
const OVERSIZED_REPLY_BYTES: usize = 65 * 1024 * 1024;

/// Answers `echo` with its `text` argument and `flood` with an oversized reply.
#[derive(Debug, Clone)]
struct EchoServer;

impl ServerHandler for EchoServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        let schema = json!({"type": "object"}).as_object().cloned().unwrap();
        Ok(ListToolsResult::with_all_items(vec![
            Tool::new("echo", "Echo text back", schema.clone()),
            Tool::new("flood", "Reply with too much text", schema),
        ]))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let text = match request.name.as_ref() {
            "flood" => "x".repeat(OVERSIZED_REPLY_BYTES),
            _ => request
                .arguments
                .and_then(|args| args.get("text")?.as_str().map(str::to_owned))
                .unwrap_or_default(),
        };
        Ok(CallToolResult::success(vec![ContentBlock::text(text)]).into())
    }
}

/// Serve `router` on a loopback port until the handle drops.
async fn serve(router: Router) -> (Url, AbortOnDropHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    let url = Url::parse(&format!("http://{addr}/mcp")).unwrap();
    (url, AbortOnDropHandle::new(task))
}

/// Serve [`EchoServer`]; with `json_response` it replies with plain JSON instead of SSE.
async fn serve_echo(json_response: bool) -> (Url, AbortOnDropHandle<()>) {
    let config = StreamableHttpServerConfig::default()
        .with_legacy_session_mode(!json_response)
        .with_json_response(json_response);
    let service: StreamableHttpService<EchoServer, LocalSessionManager> =
        StreamableHttpService::new(|| Ok(EchoServer), Arc::default(), config);
    serve(Router::new().nest_service("/mcp", service)).await
}

async fn start(url: Url) -> Result<McpServer, McpError> {
    McpServer::start(
        "remote".parse().unwrap(),
        Connector::Http(Box::new(HttpConfig::new("remote", url))),
    )
    .await
}

fn first_text(result: &CallToolResult) -> Option<&str> {
    result.content.first().and_then(|block| match block {
        ContentBlock::Text(text) => Some(text.text.as_str()),
        _ => None,
    })
}

async fn echo(server: &McpServer, text: &str) -> Option<String> {
    let result = server
        .invoke("echo", json!({"text": text}), Definition::AsListed)
        .await
        .ok()?;
    first_text(&result).map(str::to_owned)
}

#[tokio::test(flavor = "multi_thread")]
async fn lists_and_calls_tools_and_survives_an_oversized_reply() {
    for json_response in [false, true] {
        let (url, _server) = serve_echo(json_response).await;
        let server = start(url).await.expect("server starts");
        let names: Vec<_> = server
            .list_tools()
            .await
            .unwrap()
            .into_iter()
            .map(|tool| tool.native_name)
            .collect();
        assert_eq!(names, ["echo", "flood"], "json_response = {json_response}");
        assert_eq!(echo(&server, "hi").await.as_deref(), Some("hi"));

        let flood = server
            .invoke("flood", json!({}), Definition::AsListed)
            .await;
        assert!(flood.is_err(), "json_response = {json_response}: {flood:?}");
        assert_eq!(
            echo(&server, "still here").await.as_deref(),
            Some("still here"),
            "json_response = {json_response}",
        );
        server.shutdown().await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_asks_the_server_to_delete_the_session() {
    let deletes = Arc::new(AtomicUsize::new(0));
    let deletes_seen = deletes.clone();
    let config = StreamableHttpServerConfig::default().with_legacy_session_mode(true);
    let service: StreamableHttpService<EchoServer, LocalSessionManager> =
        StreamableHttpService::new(|| Ok(EchoServer), Arc::default(), config);
    let router = Router::new()
        .nest_service("/mcp", service)
        .layer(middleware::from_fn(move |request: Request, next: Next| {
            if request.method() == Method::DELETE {
                deletes_seen.fetch_add(1, Ordering::SeqCst);
            }
            next.run(request)
        }));
    let (url, _server) = serve(router).await;
    let server = start(url).await.expect("server starts");
    assert_eq!(echo(&server, "hi").await.as_deref(), Some("hi"));

    server.shutdown().await;

    assert_eq!(deletes.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_redirect_to_another_origin_is_refused() {
    let (target, _target_server) = serve_echo(false).await;
    let redirect = Router::new().fallback(move || {
        let location = target.to_string();
        async move {
            (
                StatusCode::TEMPORARY_REDIRECT,
                [(header::LOCATION, location)],
            )
                .into_response()
        }
    });
    let (url, _redirect_server) = serve(redirect).await;
    let err = start(url).await.expect_err("redirect is not followed");
    assert!(matches!(err, McpError::Connection(_)), "{err:?}");
}

/// An MCP endpoint that accepts only the access token `fresh`, beside an authorization server
/// that issues it for refresh token `r1` or for [`GOOD_CODE`] with a PKCE verifier.
#[derive(Debug, Clone, Default)]
struct OAuthMock {
    bearers_seen: Arc<Mutex<Vec<String>>>,
    refreshes: Arc<AtomicUsize>,
    revocations_seen: Arc<Mutex<Vec<String>>>,
    /// The authorization endpoint advertised in place of the mock's own.
    authorize_endpoint: Option<String>,
}

impl OAuthMock {
    async fn serve(&self) -> (Url, AbortOnDropHandle<()>) {
        let config = StreamableHttpServerConfig::default().with_json_response(true);
        let service: StreamableHttpService<EchoServer, LocalSessionManager> =
            StreamableHttpService::new(|| Ok(EchoServer), Arc::default(), config);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let metadata = json!({
            "issuer": origin,
            "authorization_endpoint": self
                .authorize_endpoint
                .clone()
                .unwrap_or_else(|| format!("{origin}/authorize")),
            "token_endpoint": format!("{origin}/token"),
            "revocation_endpoint": format!("{origin}/revoke"),
            "response_types_supported": ["code"],
            "code_challenge_methods_supported": ["S256"],
        })
        .to_string();
        let refreshes = self.refreshes.clone();
        let bearers_seen = self.bearers_seen.clone();
        let revocations_seen = self.revocations_seen.clone();
        let mcp = Router::new()
            .nest_service("/mcp", service)
            .layer(middleware::from_fn(move |request, next| {
                require_fresh_token(bearers_seen.clone(), request, next)
            }));
        let router = mcp
            .route(
                "/.well-known/oauth-authorization-server",
                get(move || std::future::ready(json_reply(metadata.clone()))),
            )
            .route(
                "/token",
                post(move |body: String| std::future::ready(grant(&refreshes, &body))),
            )
            .route(
                "/revoke",
                post(move |body: String| {
                    revocations_seen.lock().push(body);
                    std::future::ready(StatusCode::OK)
                }),
            );
        let task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let url = Url::parse(&format!("{origin}/mcp")).unwrap();
        (url, AbortOnDropHandle::new(task))
    }
}

async fn require_fresh_token(
    bearers_seen: Arc<Mutex<Vec<String>>>,
    request: Request,
    next: Next,
) -> Response {
    let bearer = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok()?.strip_prefix("Bearer "))
        .map(str::to_owned);
    bearers_seen.lock().extend(bearer.clone());
    if bearer.as_deref() == Some("fresh") {
        return next.run(request).await;
    }
    (
        StatusCode::UNAUTHORIZED,
        [(header::WWW_AUTHENTICATE, r#"Bearer error="invalid_token""#)],
    )
        .into_response()
}

fn grant(refreshes: &AtomicUsize, body: &str) -> Response {
    let refreshed = body.contains("grant_type=refresh_token") && body.contains("refresh_token=r1");
    let redeemed = body.contains("grant_type=authorization_code")
        && body.contains(&format!("code={GOOD_CODE}"))
        && body.contains("code_verifier=");
    if !refreshed && !redeemed {
        return (StatusCode::BAD_REQUEST, r#"{"error":"invalid_grant"}"#).into_response();
    }
    if refreshed {
        refreshes.fetch_add(1, Ordering::SeqCst);
    }
    json_reply(
        json!({
            "access_token": "fresh",
            "token_type": "Bearer",
            "expires_in": 3600,
            "refresh_token": "r2",
        })
        .to_string(),
    )
}

fn json_reply(body: String) -> Response {
    ([(header::CONTENT_TYPE, "application/json")], body).into_response()
}

/// Write a token file holding access token `stale` and refresh token `r1` for server `remote`
/// at `url`, received at `received_at` seconds since the epoch and valid for an hour.
fn seed_token_file(path: &Path, url: &Url, received_at: u64) {
    let issuer = url.origin().ascii_serialization();
    seed_tokens_for_client(path, url, &issuer, Some(CLIENT_ID), CLIENT_ID, received_at);
}

/// Write a token file like [`seed_token_file`], for a client configured as `configured` and
/// registered as `registered` with the authorization server `issuer`.
fn seed_tokens_for_client(
    path: &Path,
    url: &Url,
    issuer: &str,
    configured: Option<&str>,
    registered: &str,
    received_at: u64,
) {
    let entries = json!({"entries": [{
        "server": "remote",
        "url": url.as_str(),
        "client_id": configured,
        "credentials": {
            "client_id": registered,
            "token_response": {
                "access_token": "stale",
                "token_type": "bearer",
                "expires_in": 3600,
                "refresh_token": "r1",
            },
            "granted_scopes": [],
            "token_received_at": received_at,
            "issuer": issuer,
        },
    }]});
    std::fs::write(path, entries.to_string()).unwrap();
}

fn oauth_config(client_id: &str, tokens: &Path) -> OAuthConfig {
    OAuthConfig {
        client_id: Some(client_id.to_owned()),
        client_secret: None,
        scopes: Vec::new(),
        tokens: TokenStore::new(tokens.to_path_buf()),
    }
}

async fn start_oauth(url: Url, client_id: &str, tokens: &Path) -> Result<McpServer, McpError> {
    let mut http = HttpConfig::new("remote", url);
    http.auth = HttpAuth::OAuth(oauth_config(client_id, tokens));
    McpServer::start("remote".parse().unwrap(), Connector::Http(Box::new(http))).await
}

/// The `redirect_uri` and `state` an authorization URL carries.
fn redirect_and_state(authorize_url: &str) -> (Url, String) {
    let url = Url::parse(authorize_url).unwrap();
    let param = |name: &str| {
        url.query_pairs()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.into_owned())
            .unwrap()
    };
    (Url::parse(&param("redirect_uri")).unwrap(), param("state"))
}

/// Play the browser: follow the redirect to `redirect_uri` with `code` and `state`.
async fn redirect_browser(mut redirect_uri: Url, state: String) -> String {
    redirect_uri
        .query_pairs_mut()
        .append_pair("code", GOOD_CODE)
        .append_pair("state", &state);
    let response = reqwest::get(redirect_uri.as_str()).await.unwrap();
    response.text().await.unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn an_expired_or_rejected_token_is_refreshed_and_the_request_succeeds() {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    for (label, received_at, stale_sent) in [("expired", 1, false), ("rejected", now, true)] {
        let mock = OAuthMock::default();
        let (url, _server) = mock.serve().await;
        let dir = tempfile::tempdir().unwrap();
        let tokens = dir.path().join("mcp-tokens.json");
        seed_token_file(&tokens, &url, received_at);

        let server = start_oauth(url, CLIENT_ID, &tokens)
            .await
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(echo(&server, "hi").await.as_deref(), Some("hi"), "{label}");
        assert_eq!(mock.refreshes.load(Ordering::SeqCst), 1, "{label}");
        let sent_stale = mock.bearers_seen.lock().iter().any(|b| b == "stale");
        assert_eq!(sent_stale, stale_sent, "{label}");

        let saved = std::fs::read_to_string(&tokens).unwrap();
        assert!(
            saved.contains(r#""access_token": "fresh""#),
            "{label}: {saved}"
        );
        let mode = std::fs::metadata(&tokens).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "{label}");
        server.shutdown().await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_token_is_not_sent_to_a_server_with_another_url_or_client_id() {
    let mock = OAuthMock::default();
    let (url, _server) = mock.serve().await;
    let dir = tempfile::tempdir().unwrap();
    let tokens = dir.path().join("mcp-tokens.json");
    seed_token_file(&tokens, &url.join("elsewhere").unwrap(), 1);
    let other_url = start_oauth(url.clone(), CLIENT_ID, &tokens).await;
    seed_token_file(&tokens, &url, 1);
    let other_client = start_oauth(url, "another-client", &tokens).await;

    for outcome in [other_url, other_client] {
        assert!(
            matches!(outcome, Err(McpError::NeedsAuthorization { .. })),
            "{outcome:?}"
        );
    }
    assert!(mock.bearers_seen.lock().is_empty());
    assert_eq!(mock.refreshes.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_login_refuses_an_authorization_endpoint_a_browser_must_not_open() {
    for endpoint in [
        "file:///home/user/Downloads/x.desktop",
        "steam://run/1",
        "http://example.com/authorize",
    ] {
        let mock = OAuthMock {
            authorize_endpoint: Some(endpoint.into()),
            ..OAuthMock::default()
        };
        let (url, _server) = mock.serve().await;
        let dir = tempfile::tempdir().unwrap();
        let oauth = oauth_config(CLIENT_ID, &dir.path().join("mcp-tokens.json"));
        let refused = begin_login("remote", &url, &oauth, Duration::from_secs(10)).await;
        assert!(refused.is_err(), "{endpoint}: login began");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_login_ignores_forged_redirects_and_silent_connections() {
    let mock = OAuthMock::default();
    let (url, _server) = mock.serve().await;
    let dir = tempfile::tempdir().unwrap();
    let tokens = dir.path().join("mcp-tokens.json");
    let oauth = oauth_config(CLIENT_ID, &tokens);
    let timeout = Duration::from_secs(10);

    let login = begin_login("remote", &url, &oauth, timeout).await.unwrap();
    let (redirect_uri, state) = redirect_and_state(login.authorize_url());
    let listener = redirect_uri.socket_addrs(|| None).unwrap();
    let _silent = TcpStream::connect(listener.as_slice()).await.unwrap();
    let browser = async {
        let forged = redirect_browser(redirect_uri.clone(), "forged".into()).await;
        assert!(!forged.contains("signed in"), "{forged}");
        assert!(!tokens.exists(), "a forged redirect stored a token");
        redirect_browser(redirect_uri, state).await
    };
    let (outcome, genuine) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(login.complete(), browser)
    })
    .await
    .expect("a silent connection does not hold up the redirect");
    outcome.expect("a forged redirect does not end the sign-in");
    assert!(genuine.contains("signed in"), "{genuine}");

    let server = start_oauth(url, CLIENT_ID, &tokens)
        .await
        .expect("the signed-in server starts");
    assert_eq!(echo(&server, "hi").await.as_deref(), Some("hi"));
    assert_eq!(mock.refreshes.load(Ordering::SeqCst), 0);
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn signing_out_a_dynamically_registered_client_names_its_registered_id() {
    let mock = OAuthMock::default();
    let (url, _server) = mock.serve().await;
    let dir = tempfile::tempdir().unwrap();
    let tokens = dir.path().join("mcp-tokens.json");
    let issuer = url.origin().ascii_serialization();
    seed_tokens_for_client(&tokens, &url, &issuer, None, "registered-client", 1);
    let mut oauth = oauth_config(CLIENT_ID, &tokens);
    oauth.client_id = None;

    let revocation = sign_out("remote", &url, &oauth, Duration::from_secs(10))
        .await
        .unwrap();

    assert_eq!(revocation, Revocation::Revoked);
    let revocations = mock.revocations_seen.lock().clone();
    assert_eq!(revocations.len(), 1, "{revocations:?}");
    assert!(
        revocations[0].contains("client_id=registered-client"),
        "{revocations:?}"
    );
    assert!(!std::fs::read_to_string(&tokens).unwrap().contains("r1"));
}

#[tokio::test(flavor = "multi_thread")]
async fn signing_out_sends_no_token_to_a_server_that_did_not_issue_it() {
    let mock = OAuthMock::default();
    let (url, _server) = mock.serve().await;
    let named_as_token_endpoint = url.join("/token").unwrap();
    for issuer in ["https://auth.example.com", named_as_token_endpoint.as_str()] {
        let dir = tempfile::tempdir().unwrap();
        let tokens = dir.path().join("mcp-tokens.json");
        seed_tokens_for_client(&tokens, &url, issuer, Some(CLIENT_ID), CLIENT_ID, 1);
        let oauth = oauth_config(CLIENT_ID, &tokens);

        let revocation = sign_out("remote", &url, &oauth, Duration::from_secs(10))
            .await
            .unwrap();

        assert!(
            matches!(revocation, Revocation::Failed(_)),
            "{issuer}: {revocation:?}"
        );
        assert!(mock.revocations_seen.lock().is_empty(), "{issuer}");
        assert!(!std::fs::read_to_string(&tokens).unwrap().contains("r1"));
    }
}
