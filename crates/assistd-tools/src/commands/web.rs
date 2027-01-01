//! `web <search|fetch>`: search the web through the supervised SearXNG
//! instance, or HTTP GET a public URL.

use std::error::Error;
use std::fmt::Display;
use std::net::IpAddr;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::header::{ACCEPT, ACCEPT_LANGUAGE, HeaderMap, HeaderValue};
use reqwest::redirect::{Attempt, Policy};
use reqwest::{Response, Url};
use url::Host;

use assistd_ipc::{Access, ConfirmSource};
use assistd_search::SearxngClient;
use assistd_utils::http::{BodyError, read_capped, remote_client_builder};
use assistd_utils::net::{FilteredResolver, NonPublic, is_non_public, is_public};

use crate::TurnContext;
use crate::chain::Word;
use crate::command::{Command, CommandError, CommandInput, CommandOutput, Hint, Usage};
use crate::exec::POLICY_DENIED_EXIT;
use crate::policy::{
    ApprovalGate, ConfirmationRequest, EgressPolicy, Risk, Summary, Unattended, on_blocking_pool,
};

mod page;
mod search;

use page::{Extent, HtmlPage};

/// Hard cap on response bytes.
pub const BODY_MAX: usize = 10 * 1024 * 1024;

const FETCH_TIMEOUT: Duration = Duration::from_secs(30);

/// Redirects followed before a fetch fails.
const MAX_REDIRECTS: usize = 10;

const NAME: &str = "web";

/// Asks for readable content first; anything else is still returned as sent.
const ACCEPT_READABLE: &str =
    "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5";

/// Locale variables consulted for `Accept-Language`, highest precedence first.
const LOCALE_VARS: [&str; 3] = ["LC_ALL", "LC_MESSAGES", "LANG"];

const UNREACHABLE: &str = "a different URL or check the endpoint is reachable";

const RAW_RECOVERY: &str = "web fetch --raw for its markup, or a different URL";

/// What a headless turn does instead of fetching from a host its user has not been asked about.
const PLAN_FIRST_RECOVERY: &str = "enter_plan_mode, then `web search` for the sites worth \
     reading and list each one in the plan; a sub-agent answers from what it has and reports \
     the sites it still needs";

const FETCH_USAGE: &str = "web fetch [--raw | --full] <URL>";

const RAW_FLAG: &str = "--raw";

const FULL_FLAG: &str = "--full";

const FETCH_HELP: &str = "usage: web fetch [--raw | --full] <URL>\n\
    \n\
    HTTP GET the URL (http or https only) and return the response body \
    as stdout. 30-second timeout; response body capped at 10 MiB. The \
    user is asked before fetching from a host they have not approved, \
    and redirects are followed only to the same or an approved host. \
    Loopback, private, link-local, and other non-public addresses are \
    never fetched.\n\
    \n\
    http:// URLs are fetched over https:// instead. Only when HTTPS cannot \
    connect is the user asked to allow plain HTTP for that one fetch. \
    Redirects from HTTPS to http:// are refused.\n\
    \n\
    HTML pages come back as plain text: the page title first, then the \
    article or main content when the page has one, with navigation, \
    sidebars, footers and other page chrome left out. Headings are marked \
    with #, list items with -, tables come out as aligned columns, and each \
    link as `text (absolute-url)`. --full returns the whole page's text when \
    the main content leaves out something you need; --raw returns the HTML \
    markup instead. A page with too much markup to render is an error without \
    --raw. Other content types always come back as sent.\n\
    \n\
    Non-2xx statuses exit 1 so `||` fallbacks fire; transport errors, \
    including a host resolving only to non-public addresses, also exit 1. \
    Exit 2 on usage errors (wrong arg count, non-http scheme), 126 when \
    the URL names a non-public address or the user declines.\n";

/// How a fetched HTML body is returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rendering {
    Text(Extent),
    Raw,
}

/// `web <search|fetch>`: search through SearXNG, or HTTP GET a URL and return the body as
/// stdout. A host not yet approved for good, or any host once the turn's history has read
/// this machine, is fetched only once the user confirms; only public addresses are connected to.
#[derive(Debug)]
pub struct WebCommand {
    client: reqwest::Client,
    egress: EgressPolicy,
    search: Option<SearxngClient>,
}

impl WebCommand {
    /// A command with a 30-second fetch timeout that asks before fetching
    /// from a host `hosts` has not approved; `search` is `None` when web
    /// search is disabled.
    pub fn new(hosts: ApprovalGate, search: Option<SearxngClient>) -> Self {
        Self::under(EgressPolicy::any_port(hosts, is_public), search)
    }

    /// A command whose fetches are held to `egress`; `search` is `None` when
    /// web search is disabled.
    pub(crate) fn under(egress: EgressPolicy, search: Option<SearxngClient>) -> Self {
        let reachable = egress.reachable;
        let redirect_egress = egress.clone();
        let client = remote_client_builder()
            .gzip(true)
            .brotli(true)
            .default_headers(request_headers())
            .no_proxy()
            .dns_resolver(FilteredResolver { reachable })
            .connect_timeout(Duration::from_secs(10))
            .timeout(FETCH_TIMEOUT)
            .redirect(Policy::custom(move |attempt| {
                follow_redirect(attempt, &redirect_egress)
            }))
            .build()
            .expect("reqwest client builds with valid config");
        Self {
            client,
            egress,
            search,
        }
    }

    async fn host_confirmed(&self, turn: &TurnContext, url: &Url) -> bool {
        let host = url.host_str().unwrap_or_default();
        if turn.has_read_host() {
            return self.url_confirmed(turn, url, host).await;
        }
        self.egress
            .hosts
            .confirm(turn, host, || ConfirmationRequest {
                tool: NAME.to_string(),
                terms: Vec::new(),
                script: format!("web fetch {url}"),
                matched_pattern: format!("fetches from {host}, which is not yet approved"),
                summary: fetch_summary(host),
                always_allow: vec![host.to_string()],
                risk: Risk::Elevated,
                unattended: Unattended::WebHost(host.to_string()),
                source: ConfirmSource::Main,
            })
            .await
    }

    async fn url_confirmed(&self, turn: &TurnContext, url: &Url, host: &str) -> bool {
        self.egress
            .hosts
            .confirm_once(
                turn,
                ConfirmationRequest {
                    tool: NAME.to_string(),
                    terms: Vec::new(),
                    script: format!("web fetch {url}"),
                    matched_pattern: format!(
                        "fetches from {host} after files or other data on this machine were \
                         read, which the URL could carry"
                    ),
                    summary: fetch_summary(host).because(
                        "Files or other data on this machine were read first, and the address \
                         could carry them.",
                    ),
                    always_allow: Vec::new(),
                    risk: Risk::Elevated,
                    unattended: Unattended::Never,
                    source: ConfirmSource::Main,
                },
            )
            .await
    }

    async fn plaintext_confirmed(&self, turn: &TurnContext, url: &Url, https_error: &str) -> bool {
        let host = url.host_str().unwrap_or_default();
        self.egress
            .hosts
            .confirm_once(
                turn,
                ConfirmationRequest {
                    tool: NAME.to_string(),
                    terms: Vec::new(),
                    script: format!("web fetch {url}"),
                    matched_pattern: format!(
                        "fetches from {host} over unencrypted HTTP, which anything on the network \
                     path can read or rewrite, because HTTPS failed: {https_error}"
                    ),
                    summary: fetch_summary(host)
                        .because("It goes over unencrypted HTTP, because HTTPS failed."),
                    always_allow: Vec::new(),
                    risk: Risk::Elevated,
                    unattended: Unattended::Never,
                    source: ConfirmSource::Main,
                },
            )
            .await
    }

    async fn fetch_command(
        &self,
        turn: &TurnContext,
        args: &[Word],
    ) -> Result<CommandOutput, CommandError> {
        let Some((rendering, raw)) = fetch_args(args)? else {
            return Ok(CommandOutput::usage(FETCH_HELP.to_string()));
        };
        let requested = web_url(raw).ok_or_else(|| {
            CommandError::usage(
                format_args!("only http(s):// URLs are allowed: {raw}"),
                "web fetch https://... or web fetch http://...",
            )
        })?;
        let (url, plaintext) = if requested.scheme() == "http" && self.egress.allows_plaintext() {
            (https_form(&requested), Some(requested))
        } else {
            (requested, None)
        };
        if let Some(refusal) = refusal_of(&url, &self.egress) {
            return Err(CommandError::new(
                POLICY_DENIED_EXIT,
                format_args!("fetch denied by policy: {refusal}"),
                Hint::Try,
                refusal.recovery(),
            ));
        }
        let host = url.host_str().unwrap_or_default();
        let must_plan = turn.unplanned_sites_left() == Some(0) && !turn.planning();
        if must_plan && !self.egress.hosts.contains(host) {
            return Err(CommandError::new(
                POLICY_DENIED_EXIT,
                format_args!(
                    "{host} is not approved, and a voice turn asks for more sites only in a plan"
                ),
                Hint::Use,
                PLAN_FIRST_RECOVERY,
            ));
        }
        if !self.host_confirmed(turn, &url).await {
            return Err(declined(format_args!("fetch cancelled by user: {url}")));
        }
        match plaintext {
            Some(plain) => self.fetch_upgraded(turn, url, plain, rendering).await,
            None => self.fetch(url, rendering).await,
        }
    }

    async fn fetch(&self, url: Url, rendering: Rendering) -> Result<CommandOutput, CommandError> {
        match self.client.get(url.clone()).send().await {
            Ok(response) => read_response(response, &url, rendering).await,
            Err(e) => Err(transport_failed(&url, &e)),
        }
    }

    /// Fetches `secure`, the HTTPS form of `plain`, falling back to `plain`
    /// only when HTTPS cannot connect and the user allows it for this fetch.
    async fn fetch_upgraded(
        &self,
        turn: &TurnContext,
        secure: Url,
        plain: Url,
        rendering: Rendering,
    ) -> Result<CommandOutput, CommandError> {
        match self.client.get(secure.clone()).send().await {
            Ok(response) => {
                let fetched = read_response(response, &secure, rendering).await;
                Ok(with_note(
                    format_args!("fetched {secure} instead of {plain}"),
                    fetched,
                ))
            }
            Err(e) if e.is_connect() && !is_non_public(&e) => {
                self.fetch_plaintext(turn, plain, &error_chain(&e), rendering)
                    .await
            }
            Err(e) => Err(transport_failed(&secure, &e)),
        }
    }

    async fn fetch_plaintext(
        &self,
        turn: &TurnContext,
        url: Url,
        https_error: &str,
        rendering: Rendering,
    ) -> Result<CommandOutput, CommandError> {
        if !self.plaintext_confirmed(turn, &url, https_error).await {
            return Err(declined(format_args!(
                "HTTPS failed ({https_error}) and the user declined plain HTTP: {url}"
            )));
        }
        let note = format!("HTTPS failed, so {url} was fetched over unencrypted HTTP");
        Ok(with_note(note, self.fetch(url, rendering).await))
    }
}

#[async_trait]
impl Command for WebCommand {
    fn name(&self) -> &'static str {
        NAME
    }

    fn summary(&self) -> &'static str {
        "search the web, or HTTP GET a URL and return the body (http/https only)"
    }

    fn usage(&self) -> Usage {
        Usage::new(
            "search <query...>, or web fetch <URL>",
            "Subcommands:\n  \
           search [-n N] [--lang <tag>] <query...>\n          \
         search the web; TSV: rank, title, url, snippet\n  \
           fetch [--raw | --full] <URL>\n          \
         HTTP GET a public http(s) URL and return the body as stdout\n\
         \n\
         When you do not have a URL, search first, then `web fetch` the most \
         relevant result. Prefer `-n 5` for simple questions.\n\
         \n\
         Call either subcommand with no arguments to see its parameter help.\n",
        )
    }

    /// URLs and search queries never name files, so `?` and `*` stay literal.
    fn expands_args(&self) -> bool {
        false
    }

    fn reads_host(&self, _args: &[Word]) -> bool {
        false
    }

    async fn run(&self, input: CommandInput) -> Result<CommandOutput, CommandError> {
        let Some((subcommand, rest)) = input.args.split_first() else {
            return Ok(CommandOutput::usage(self.help()));
        };
        match subcommand.as_str() {
            "search" => search::run(self.search.as_ref(), rest).await,
            "fetch" => self.fetch_command(&input.turn, rest).await,
            bare if rest.is_empty() && web_url(bare).is_some() => {
                self.fetch_command(&input.turn, &input.args).await
            }
            other => Err(CommandError::usage(
                format_args!("unknown subcommand '{other}'"),
                "web search <words...> to search, or web fetch <URL> to read a page",
            )),
        }
    }
}

/// A URL was refused before anything was resolved.
#[derive(Debug, thiserror::Error)]
enum Refused {
    #[error("this agent may only fetch https:// URLs")]
    Plaintext,
    #[error("port {0} is not one this agent may connect to")]
    Port(u16),
    #[error(transparent)]
    Address(NonPublic),
}

impl Refused {
    fn recovery(&self) -> &'static str {
        match self {
            Self::Plaintext => "the https:// form of the URL",
            Self::Port(_) => "the URL without its port, on 443",
            Self::Address(_) => "a URL on the public internet",
        }
    }
}

/// A redirect was refused because it leaves for an unapproved host.
#[derive(Debug, thiserror::Error)]
#[error("redirect to unapproved host {0}; fetch it directly to be asked")]
struct UnapprovedRedirect(String);

/// A redirect was refused because it leaves HTTPS, or the host the user
/// allowed plain HTTP for, for an `http://` URL.
#[derive(Debug, thiserror::Error)]
#[error("redirect to unencrypted {0}; fetch it directly to be asked")]
struct PlaintextRedirect(Url);

/// A fetch from `host`, in a sentence.
fn fetch_summary(host: &str) -> Summary {
    Summary::of(format!("a fetch from {host}"))
}

fn follow_redirect(attempt: Attempt<'_>, egress: &EgressPolicy) -> reqwest::redirect::Action {
    if attempt.previous().len() > MAX_REDIRECTS {
        return attempt.error("too many redirects");
    }
    if let Some(refusal) = refusal_of(attempt.url(), egress) {
        return attempt.error(refusal);
    }
    let target = attempt.url().host_str().unwrap_or_default().to_string();
    let original = attempt.previous().first().and_then(Url::host_str);
    if original != Some(target.as_str()) && !egress.hosts.contains(&target) {
        return attempt.error(UnapprovedRedirect(target));
    }
    if is_downgrade(attempt.url(), attempt.previous()) {
        let target = attempt.url().clone();
        return attempt.error(PlaintextRedirect(target));
    }
    attempt.follow()
}

fn request_headers() -> HeaderMap {
    let language = accept_language(system_locale().as_deref());
    HeaderMap::from_iter([
        (ACCEPT, HeaderValue::from_static(ACCEPT_READABLE)),
        (
            ACCEPT_LANGUAGE,
            HeaderValue::try_from(language).unwrap_or(HeaderValue::from_static("en")),
        ),
    ])
}

fn system_locale() -> Option<String> {
    LOCALE_VARS
        .iter()
        .find_map(|var| std::env::var(var).ok().filter(|value| !value.is_empty()))
}

fn accept_language(locale: Option<&str>) -> String {
    match locale.and_then(language_tag) {
        Some(tag) if tag != "en" => format!("{tag},en;q=0.5"),
        _ => "en".to_string(),
    }
}

fn language_tag(locale: &str) -> Option<String> {
    let name = locale.split(['.', '@']).next()?;
    let (language, region) = name
        .split_once('_')
        .map_or((name, None), |(language, region)| (language, Some(region)));
    if !is_subtag(language, u8::is_ascii_alphabetic) {
        return None;
    }
    let language = language.to_ascii_lowercase();
    Some(
        match region.filter(|region| is_subtag(region, u8::is_ascii_alphanumeric)) {
            Some(region) => format!("{language}-{}", region.to_ascii_uppercase()),
            None => language,
        },
    )
}

fn is_subtag(part: &str, allowed: fn(&u8) -> bool) -> bool {
    (2..=3).contains(&part.len()) && part.bytes().all(|byte| allowed(&byte))
}

/// The rendering and URL `args` ask for, or `None` when they name no URL.
fn fetch_args(args: &[Word]) -> Result<Option<(Rendering, &str)>, CommandError> {
    let has = |flag: &str| args.iter().any(|arg| arg.as_str() == flag);
    let rendering = match (has(RAW_FLAG), has(FULL_FLAG)) {
        (true, true) => {
            return Err(CommandError::usage(
                "--raw and --full cannot be combined",
                FETCH_USAGE,
            ));
        }
        (true, false) => Rendering::Raw,
        (false, true) => Rendering::Text(Extent::Whole),
        (false, false) => Rendering::Text(Extent::Article),
    };
    let targets: Vec<&str> = args
        .iter()
        .map(Word::as_str)
        .filter(|arg| ![RAW_FLAG, FULL_FLAG].contains(arg))
        .collect();
    match targets.as_slice() {
        [] => Ok(None),
        [raw] => Ok(Some((rendering, raw))),
        _ => Err(CommandError::usage(
            "fetch expects exactly one URL argument",
            FETCH_USAGE,
        )),
    }
}

fn web_url(raw: &str) -> Option<Url> {
    Url::parse(raw)
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https") && url.has_host())
}

/// Why `egress` refuses `url` before any name is resolved: a scheme or port
/// it does not allow, or a literal address it cannot reach.
fn refusal_of(url: &Url, egress: &EgressPolicy) -> Option<Refused> {
    if url.scheme() == "http" && !egress.allows_plaintext() {
        return Some(Refused::Plaintext);
    }
    if let Some(port) = url
        .port_or_known_default()
        .filter(|&port| !egress.allows_port(port))
    {
        return Some(Refused::Port(port));
    }
    let ip = match url.host()? {
        Host::Ipv4(ip) => IpAddr::V4(ip),
        Host::Ipv6(ip) => IpAddr::V6(ip),
        Host::Domain(_) => return None,
    };
    (!(egress.reachable)(ip)).then_some(Refused::Address(NonPublic::Address(ip)))
}

async fn read_response(
    response: Response,
    url: &Url,
    rendering: Rendering,
) -> Result<CommandOutput, CommandError> {
    let status = response.status();
    if !status.is_success() {
        return Err(fetch_failed(
            format_args!(
                "HTTP {} {}: {url}",
                status.as_u16(),
                status.canonical_reason().unwrap_or("")
            ),
            UNREACHABLE,
        ));
    }
    let answered_from = response.url().clone();
    let html_page = match rendering {
        Rendering::Text(extent) => HtmlPage::of(&response, extent),
        Rendering::Raw => None,
    };
    let body = read_capped(response, BODY_MAX)
        .await
        .map_err(|error| match error {
            BodyError::TooLarge { .. } => fetch_failed(
                format_args!("response body exceeded {BODY_MAX} bytes: {url}"),
                "a URL path that returns less content",
            ),
            BodyError::Read(e) => fetch_failed(
                format_args!("body read failed: {url}: {e}"),
                "re-running or a different URL",
            ),
        })?;
    let (text, title) = match html_page {
        Some(page) => on_blocking_pool(move || page.render(body))
            .await
            .map_err(|error| fetch_failed(format_args!("{error}: {url}"), RAW_RECOVERY))?,
        None => (body, None),
    };
    let fetched = Access::fetched(answered_from, title.as_deref());
    Ok(CommandOutput::ok(text).touching([fetched]))
}

/// `url` with its `http` scheme swapped for `https`, keeping any explicit port.
fn https_form(url: &Url) -> Url {
    let mut secure = url.clone();
    secure
        .set_scheme("https")
        .expect("http and https are both special schemes");
    secure
}

/// Whether a redirect to `target` after `previous` would carry the fetch over
/// plain HTTP the user did not agree to: from an HTTPS hop, or to another host.
fn is_downgrade(target: &Url, previous: &[Url]) -> bool {
    target.scheme() == "http"
        && !previous
            .iter()
            .all(|hop| hop.scheme() == "http" && hop.host_str() == target.host_str())
}

fn error_chain(err: &dyn Error) -> String {
    std::iter::successors(Some(err), |&e| e.source())
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(": ")
}

fn fetch_failed(what: impl Display, recovery: &str) -> CommandError {
    CommandError::failed(what, Hint::Try, recovery)
}

fn transport_failed(url: &Url, err: &reqwest::Error) -> CommandError {
    fetch_failed(
        format_args!("transport error: {url}: {}", error_chain(err)),
        UNREACHABLE,
    )
}

fn declined(what: impl Display) -> CommandError {
    CommandError::new(
        POLICY_DENIED_EXIT,
        what,
        Hint::Try,
        "answering without this page",
    )
}

/// What a fetch produced, or its failure, with `[note] web: <note>` ahead of its stderr.
fn with_note(note: impl Display, fetched: Result<CommandOutput, CommandError>) -> CommandOutput {
    let output = fetched
        .unwrap_or_else(|error| CommandOutput::failed(error.exit, error.line(NAME).into_bytes()));
    CommandOutput {
        stderr: format!("[note] {NAME}: {note}\n").into_bytes(),
        ..CommandOutput::default()
    }
    .then(output)
}

#[cfg(test)]
mod tests;
