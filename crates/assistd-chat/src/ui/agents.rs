//! The `/agents` panel: the list of agents, the form its open agent is written in, or the
//! MCP servers that agent chooses from.

use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};

use assistd_config::AgentOrigin;
use assistd_utils::terminal_text::escape_controls_single_line;

use super::super::agents::{AgentField, AgentForm, AgentRow, AgentsPanel, AgentsState};
use super::super::selection::list_window;
use super::super::settings::{
    FieldValue, FormFields, ServerListState, agent_detail, agent_rows, confirm_delete_line,
    form_hint, pointed_line, render_feedback, render_form, render_server_list, server_hint,
    titled_box,
};
use super::super::theme::Theme;
use super::render_rule;

/// Rows under the list for what the selection is, wrapped.
const DETAIL_ROWS: u16 = 2;
/// Columns the pointer takes before a row.
const POINTER_COLS: usize = 2;
/// Rows kept below the selection before the list scrolls.
const SCROLL_MARGIN: usize = 2;
const LIST_TITLE: &str = "Agents";
const ADD_ROW: &str = "+ add agent";
const FILE_HINT: &str = "↑/↓ move · Enter edit · a add · d delete · Ctrl+O built-ins · Esc close";
const READ_ONLY_HINT: &str = "↑/↓ move · a add · Ctrl+O built-ins · Esc close";
const REFUSED_HINT: &str = "↑/↓ move · a add · d delete · Ctrl+O built-ins · Esc close";
const ADD_HINT: &str = "↑/↓ move · Enter add · Ctrl+O built-ins · Esc close";
const CONFIRM_DELETE_HINT: &str = "y delete · n keep";
const TEXT_FIELD_HINT: &str = "↑/↓ field · Enter or Ctrl+S save · Esc back · Ctrl+U clear";
const CHOICE_FIELD_HINT: &str = "↑/↓ field · ←/→ choose · Enter or Ctrl+S save · Esc back";
const LIST_FIELD_HINT: &str = "↑/↓ field · Enter edit entries · Ctrl+S save · Esc back";
const PROSE_FIELD_HINT: &str = "↑/↓ field · Enter edit · Ctrl+S save · Esc back";
const UNSAVED_HINT: &str = "Enter save · d discard · Esc keep editing";
const UNSAVED_QUESTION: &str = "Save changes before leaving?";
const SERVERS_TITLE: &str = "MCP servers";
const SERVERS_FIELD_HINT: &str = "↑/↓ field · Enter choose servers · Ctrl+S save · Esc back";
const SERVERS_HINT: &str = "↑/↓ move · Space allow · Enter edit · a add · d delete · Esc done";
const SERVERS_HELP: &str = "Space toggles this agent's access to the selected server's tools. \
                            Servers are shared: changes are saved to the config and apply \
                            wherever the server is used.";

/// A title, the list, the open form or its servers, then what the selection is and how
/// the last change went. Mutates only the open prompt box's wrap width.
pub(super) fn render_agents_panel(
    frame: &mut Frame<'_>,
    area: Rect,
    panel: &mut AgentsPanel,
    theme: &Theme,
) {
    let [title_area, rule_area, body_area, detail_area, feedback_area] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Min(0),
        Constraint::Length(DETAIL_ROWS),
        Constraint::Length(1),
    ])
    .areas(area);
    frame.render_widget(Paragraph::new(title(panel, theme)), title_area);
    render_rule(frame, rule_area, theme);
    let detail =
        Paragraph::new(Span::styled(detail(panel), theme.meta_style())).wrap(Wrap { trim: true });
    frame.render_widget(detail, detail_area);
    render_feedback(frame, feedback_area, panel.feedback(), theme);
    let adding = matches!(panel.selected_row(), AgentRow::Add);
    if let Some(form) = panel.form_mut() {
        form.set_prose_width(body_area.width.saturating_sub(2));
        let title = if adding { "Add agent" } else { "Edit agent" };
        return render_form(frame, body_area, form, title, theme);
    }
    match panel.state() {
        AgentsState::Servers { form, list } => {
            let allowed = Some(form.fields().mcp_servers());
            let servers = panel.servers();
            render_server_list(
                frame,
                body_area,
                list,
                servers,
                allowed,
                SERVERS_TITLE,
                theme,
            );
        }
        _ => render_list(frame, body_area, panel, theme),
    }
}

/// The keys that work in the panel's state, for the status line.
pub(super) fn agents_panel_hint(panel: &AgentsPanel) -> &'static str {
    match (panel.state(), panel.selected_row()) {
        (AgentsState::Form(form), _) => field_hint(form),
        (AgentsState::Unsaved(_), _) => UNSAVED_HINT,
        (AgentsState::Servers { list, .. }, _) => match list.state() {
            ServerListState::Browse => SERVERS_HINT,
            ServerListState::Form(_) | ServerListState::ConfirmDelete => server_hint(list),
        },
        (AgentsState::ConfirmDelete, _) => CONFIRM_DELETE_HINT,
        (AgentsState::Browse, AgentRow::Add) => ADD_HINT,
        (AgentsState::Browse, AgentRow::Refused(_)) => REFUSED_HINT,
        (AgentsState::Browse, AgentRow::Agent(agent)) => match agent.origin {
            AgentOrigin::BuiltIn => READ_ONLY_HINT,
            AgentOrigin::File(_) => FILE_HINT,
        },
    }
}

/// The keys the form takes on its focused field, or its open box in its state.
fn field_hint(form: &AgentForm) -> &'static str {
    if form.open_list().is_some() || form.open_prose().is_some() {
        return form_hint(form);
    }
    if form.focus() == AgentField::McpServers {
        return SERVERS_FIELD_HINT;
    }
    match form.fields().value(form.focus()) {
        FieldValue::Text(_) | FieldValue::Secret(_) => TEXT_FIELD_HINT,
        FieldValue::Choice(_) => CHOICE_FIELD_HINT,
        FieldValue::List { .. } => LIST_FIELD_HINT,
        FieldValue::Prose(_) => PROSE_FIELD_HINT,
    }
}

/// `Agents`, then how many are built in and whether the list leaves those out, how many
/// are the user's own, and how many files were refused.
fn title(panel: &AgentsPanel, theme: &Theme) -> Line<'static> {
    let catalog = panel.catalog();
    let own = catalog
        .agents
        .iter()
        .filter(|agent| matches!(agent.origin, AgentOrigin::File(_)))
        .count();
    let built_in = catalog.agents.len() - own;
    let hidden = if panel.built_ins_listed() {
        ""
    } else {
        " hidden"
    };
    let refused = match catalog.refused.len() {
        0 => String::new(),
        refused => format!(" · {refused} refused"),
    };
    Line::from(vec![
        Span::styled(LIST_TITLE, Style::default().add_modifier(Modifier::BOLD)),
        Span::styled(
            format!(" ({built_in} built-in{hidden} · {own} yours{refused})"),
            theme.meta_style(),
        ),
    ])
}

/// What the focused field holds while the form is open; else the selected agent's
/// description, why its file was refused, or where a new agent's file goes.
fn detail(panel: &AgentsPanel) -> String {
    let text = match (panel.state(), panel.selected_row()) {
        (AgentsState::Form(form), _) => form.focus().help(),
        (AgentsState::Unsaved(_), _) => UNSAVED_QUESTION.to_string(),
        (AgentsState::Servers { .. }, _) => SERVERS_HELP.to_string(),
        (_, AgentRow::Add) => format!("agent files are kept in {}", panel.dir().display()),
        (_, AgentRow::Agent(_) | AgentRow::Refused(_)) => agent_detail(
            panel.listed_agents(),
            &panel.catalog().refused,
            panel.selected(),
        ),
    };
    escape_controls_single_line(&text).into_owned()
}

/// The listed agents, each refused file, then the add row, in a box scrolled to keep the
/// selection in view.
fn render_list(frame: &mut Frame<'_>, area: Rect, panel: &AgentsPanel, theme: &Theme) {
    let block = titled_box(LIST_TITLE, theme);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let width = usize::from(inner.width).saturating_sub(POINTER_COLS);
    let selected = panel.selected();
    let deleting = matches!(panel.state(), AgentsState::ConfirmDelete);
    let deleted_file = panel
        .selected_row()
        .file()
        .filter(|_| deleting)
        .and_then(|path| path.file_name())
        .map(|name| toml::Value::from(name.to_string_lossy().into_owned()));
    let rows = agent_rows(
        panel.listed_agents(),
        &panel.catalog().refused,
        width,
        theme,
    );
    let add_row = vec![Span::styled(ADD_ROW, theme.meta_style())];
    let mut lines: Vec<Line<'static>> = rows
        .chain([add_row])
        .enumerate()
        .map(|(index, spans)| match &deleted_file {
            Some(file) if index == selected => confirm_delete_line(file, width, theme),
            _ => pointed_line(index == selected, theme, spans),
        })
        .collect();
    let visible = usize::from(inner.height).max(1);
    let window = list_window(selected, lines.len(), visible, SCROLL_MARGIN);
    let lines: Vec<Line<'static>> = lines.drain(window).collect();
    frame.render_widget(Paragraph::new(lines), inner);
}
