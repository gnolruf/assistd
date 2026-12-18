//! ratatui render for the read-only list of sub-agents and of the agent files refused.

use assistd_config::{AgentCatalog, AgentFileError, AgentOrigin, AgentSpec};
use assistd_utils::terminal_text::escape_controls_single_line;
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use super::super::selection::list_window;
use super::super::text::ellipsize;
use super::super::theme::Theme;
use super::render::{NO_POINTER, SCROLL_MARGIN, pointed_line, titled_box};

pub(super) const AGENTS_HINT: &str = "↑/↓ move · Esc done";

/// Columns an agent's display name is cut and padded to in the list.
const NAME_WIDTH: usize = 24;
/// Columns an agent's identifier is padded to in the list.
const IDENTIFIER_WIDTH: usize = 24;
const TITLE: &str = "Sub-agents";

/// The agents of `catalog`, then its refused files, in a box, with entry `selected`
/// pointed at and kept in view.
pub(super) fn render_agent_list(
    frame: &mut Frame<'_>,
    area: Rect,
    catalog: &AgentCatalog,
    selected: usize,
    theme: &Theme,
) {
    let block = titled_box(TITLE, theme);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let width = usize::from(inner.width).saturating_sub(NO_POINTER.len());
    let mut lines: Vec<Line<'static>> = agent_rows(&catalog.agents, &catalog.refused, width, theme)
        .enumerate()
        .map(|(index, spans)| pointed_line(index == selected, theme, spans))
        .collect();
    let visible = usize::from(inner.height).max(1);
    let window = list_window(selected, lines.len(), visible, SCROLL_MARGIN);
    let lines: Vec<Line<'static>> = lines.drain(window).collect();
    frame.render_widget(Paragraph::new(lines), inner);
}

/// One row per agent of `agents`, then per file of `refused` cut to `width` columns.
pub(crate) fn agent_rows<'a>(
    agents: &'a [AgentSpec],
    refused: &'a [AgentFileError],
    width: usize,
    theme: &'a Theme,
) -> impl Iterator<Item = Vec<Span<'static>>> + 'a {
    let agents = agents.iter().map(|agent| agent_spans(agent, theme));
    let refused = refused
        .iter()
        .map(move |refused| refused_spans(refused, width, theme));
    agents.chain(refused)
}

/// What the detail line says of entry `selected` of `agents` then `refused`: an agent's
/// description, or why a file was refused.
pub(crate) fn agent_detail(
    agents: &[AgentSpec],
    refused: &[AgentFileError],
    selected: usize,
) -> String {
    let refused_index = selected.checked_sub(agents.len());
    match (agents.get(selected), refused_index) {
        (Some(agent), _) => format!("{} : {}", agent.display_name, agent.description),
        (None, Some(index)) => refused.get(index).map_or_default(ToString::to_string),
        (None, None) => String::new(),
    }
}

/// The agent's display name, then its identifier, where it comes from and the tools it
/// holds.
fn agent_spans(agent: &AgentSpec, theme: &Theme) -> Vec<Span<'static>> {
    let display_name = escape_controls_single_line(&agent.display_name);
    let name = format!("{:NAME_WIDTH$} ", ellipsize(&display_name, NAME_WIDTH));
    let identifier = agent.name.as_str();
    let origin = match agent.origin {
        AgentOrigin::BuiltIn => "built-in",
        AgentOrigin::File(_) => "file",
    };
    let servers = agent
        .mcp_servers
        .iter()
        .map(|server| format!("mcp:{}", server.as_str()));
    let reach: Vec<String> = agent
        .tools
        .iter()
        .map(|tool| tool.as_str().to_owned())
        .chain(servers)
        .collect();
    let reach = if reach.is_empty() {
        "no tools".to_owned()
    } else {
        reach.join(", ")
    };
    vec![
        Span::raw(name),
        Span::styled(
            format!("{identifier:IDENTIFIER_WIDTH$} {origin:9} {reach}"),
            theme.meta_style(),
        ),
    ]
}

/// The refused file's name and why, cut to `width` columns.
fn refused_spans(refused: &AgentFileError, width: usize, theme: &Theme) -> Vec<Span<'static>> {
    let file = refused
        .path
        .file_name()
        .map_or_default(|name| name.to_string_lossy().into_owned());
    let text = format!("! {file}: {}", refused.issue);
    vec![Span::styled(
        ellipsize(&escape_controls_single_line(&text), width),
        theme.warning_style(),
    )]
}
