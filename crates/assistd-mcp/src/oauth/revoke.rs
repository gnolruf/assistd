//! Signing a server out: revoking its stored token at the authorization server (RFC 7009)
//! where that is offered, then deleting it.

use std::net::IpAddr;
use std::time::Duration;

use http::header::CONTENT_TYPE;
use oauth2::TokenResponse;
use reqwest::redirect;
use rmcp::transport::auth::{AuthorizationMetadata, CredentialStore, StoredCredentials};
use serde_json::Value;
use url::{Host, Url, form_urlencoded};

use assistd_utils::http::remote_client_builder;
use assistd_utils::net::{FilteredResolver, is_globally_routable, is_non_public, is_public};

use super::{OAuthConfig, auth_failure, discover, is_web_endpoint};
use crate::error::McpError;

/// What signing out did to the token at the authorization server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Revocation {
    Revoked,
    /// The authorization server advertises no revocation endpoint.
    NotOffered,
    /// No token was stored for the server.
    NothingStored,
    /// Revoking failed; the token was still deleted. Never carries the token.
    Failed(String),
}

/// Revoke server `label`'s stored token where its authorization server offers revocation, then
/// delete every token stored for `label`. The token is sent only to the server that issued it, and
/// deleted even when revoking fails. Errs only when the token file cannot be read or rewritten.
pub async fn sign_out(
    label: &str,
    url: &Url,
    oauth: &OAuthConfig,
    request_timeout: Duration,
) -> Result<Revocation, McpError> {
    let tokens = oauth
        .tokens
        .for_server(label, url, oauth.client_id.as_deref());
    let stored = tokens.load().await.map_err(|e| auth_failure(&e))?;
    let revocation = match stored {
        Some(StoredCredentials {
            client_id: registered,
            token_response: Some(token),
            issuer,
            ..
        }) => {
            let (secret, kind) = match token.refresh_token() {
                Some(refresh) => (refresh.secret(), "refresh_token"),
                None => (token.access_token().secret(), "access_token"),
            };
            let client_id = Some(registered.as_str())
                .filter(|id| !id.is_empty())
                .or(oauth.client_id.as_deref());
            let revoking = revoke(url, issuer.as_deref(), oauth, client_id, secret, kind);
            tokio::time::timeout(request_timeout, revoking)
                .await
                .unwrap_or_else(|_| {
                    Revocation::Failed(format!("timed out after {}s", request_timeout.as_secs()))
                })
        }
        _ => Revocation::NothingStored,
    };
    tokens.clear().await.map_err(|e| auth_failure(&e))?;
    Ok(revocation)
}

async fn revoke(
    url: &Url,
    issuer: Option<&str>,
    oauth: &OAuthConfig,
    client_id: Option<&str>,
    token: &str,
    kind: &str,
) -> Revocation {
    let endpoint = match revocation_endpoint(url, issuer).await {
        Ok(Some(endpoint)) => endpoint,
        Ok(None) => return Revocation::NotOffered,
        Err(reason) => return Revocation::Failed(reason),
    };
    let reachable = reachable_from(url, &endpoint);
    if literal_ip(&endpoint).is_some_and(|ip| !reachable(ip)) {
        return Revocation::Failed("the revocation endpoint is not a public address".into());
    }
    match post_revocation(&endpoint, reachable, oauth, client_id, token, kind).await {
        Ok(()) => Revocation::Revoked,
        Err(reason) => Revocation::Failed(reason),
    }
}

async fn revocation_endpoint(url: &Url, issuer: Option<&str>) -> Result<Option<Url>, String> {
    let (_, metadata) = discover(url).await.map_err(|e| e.to_string())?;
    if issuer != Some(recorded_issuer(&metadata)) {
        return Err(
            "the server no longer names the authorization server that issued the token".into(),
        );
    }
    let Some(endpoint) = metadata
        .additional_fields
        .get("revocation_endpoint")
        .and_then(Value::as_str)
    else {
        return Ok(None);
    };
    let endpoint = Url::parse(endpoint).map_err(|e| format!("invalid revocation endpoint: {e}"))?;
    if is_web_endpoint(&endpoint) {
        Ok(Some(endpoint))
    } else {
        Err("the revocation endpoint is not https".into())
    }
}

/// What a token issued under `metadata` is stored with as its issuer. The token endpoint counts
/// only when no issuer is named, since any server can name another's token endpoint.
fn recorded_issuer(metadata: &AuthorizationMetadata) -> &str {
    metadata
        .issuer
        .as_deref()
        .unwrap_or(&metadata.token_endpoint)
}

/// POST the revocation form to `endpoint`, connecting only to addresses `reachable` accepts.
async fn post_revocation(
    endpoint: &Url,
    reachable: fn(IpAddr) -> bool,
    oauth: &OAuthConfig,
    client_id: Option<&str>,
    token: &str,
    kind: &str,
) -> Result<(), String> {
    let http = remote_client_builder()
        .no_proxy()
        .dns_resolver(FilteredResolver { reachable })
        .redirect(redirect::Policy::none())
        .build()
        .map_err(|e| format!("could not build an HTTP client: {}", e.without_url()))?;
    let mut request = http
        .post(endpoint.as_str())
        .header(CONTENT_TYPE, "application/x-www-form-urlencoded")
        .body(revocation_form(
            client_id,
            oauth.client_secret.is_some(),
            token,
            kind,
        ));
    if let (Some(client_id), Some(secret)) = (client_id, &oauth.client_secret) {
        request = request.basic_auth(client_id, Some(secret));
    }
    let response = request.send().await.map_err(|e| {
        if is_non_public(&e) {
            "the revocation endpoint resolves only to non-public addresses".to_string()
        } else {
            format!(
                "could not reach the revocation endpoint: {}",
                e.without_url()
            )
        }
    })?;
    let status = response.status();
    if status.is_success() {
        Ok(())
    } else {
        Err(format!(
            "the revocation endpoint answered HTTP {}",
            status.as_u16()
        ))
    }
}

/// The addresses revocation at `endpoint` may reach: any when `server` is on a private address
/// or `localhost`, any globally routable one on `server`'s own host, otherwise only public ones.
fn reachable_from(server: &Url, endpoint: &Url) -> fn(IpAddr) -> bool {
    let server_host = host_without_root_dot(server);
    let server_is_private = match literal_ip(server) {
        Some(ip) => !is_globally_routable(ip),
        None => server_host.is_some_and(|host| host == "localhost" || host.ends_with(".localhost")),
    };
    if server_is_private {
        |_| true
    } else if server_host == host_without_root_dot(endpoint) {
        is_globally_routable
    } else {
        is_public
    }
}

fn host_without_root_dot(url: &Url) -> Option<&str> {
    url.host_str().map(|host| host.trim_end_matches('.'))
}

fn literal_ip(url: &Url) -> Option<IpAddr> {
    match url.host()? {
        Host::Ipv4(ip) => Some(IpAddr::V4(ip)),
        Host::Ipv6(ip) => Some(IpAddr::V6(ip)),
        Host::Domain(_) => None,
    }
}

/// The form body revoking `token`; a public client names itself in it, a `confidential` one
/// authenticates with HTTP Basic instead.
fn revocation_form(client_id: Option<&str>, confidential: bool, token: &str, kind: &str) -> String {
    let mut form = form_urlencoded::Serializer::new(String::new());
    form.append_pair("token", token)
        .append_pair("token_type_hint", kind);
    if let Some(client_id) = client_id.filter(|_| !confidential) {
        form.append_pair("client_id", client_id);
    }
    form.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_local_server_may_revoke_at_non_public_addresses() {
        const ELSEWHERE: &str = "https://auth.example.net/revoke";
        let cases: [(&str, &str, &str, bool); 9] = [
            (
                "https://mcp.example.com/mcp",
                ELSEWHERE,
                "93.184.216.34",
                true,
            ),
            ("https://mcp.example.com/mcp", ELSEWHERE, "10.0.0.1", false),
            (
                "https://mcp.example.com/mcp",
                ELSEWHERE,
                "169.254.169.254",
                false,
            ),
            (
                "https://mcp.example.com/mcp",
                "https://mcp.example.com/revoke",
                "10.0.0.1",
                false,
            ),
            ("https://93.184.216.34/mcp", ELSEWHERE, "127.0.0.1", false),
            ("https://[2606:4700::1]/mcp", ELSEWHERE, "127.0.0.1", false),
            ("http://127.0.0.1:8080/mcp", ELSEWHERE, "127.0.0.1", true),
            ("http://localhost:8080/mcp", ELSEWHERE, "10.0.0.1", true),
            ("https://192.168.1.5/mcp", ELSEWHERE, "192.168.1.6", true),
        ];
        for (server, endpoint, addr, allowed) in cases {
            let reachable =
                reachable_from(&Url::parse(server).unwrap(), &Url::parse(endpoint).unwrap());
            assert_eq!(
                reachable(addr.parse().unwrap()),
                allowed,
                "{server} → {endpoint} at {addr}"
            );
        }
    }
}
