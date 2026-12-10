//! A relay's sub-agents, drawn in place of the `relay` tool block: one line each behind a
//! marker, the latest turns of a running one beneath it, and how each ended.

use std::borrow::Cow;
use std::path::Path;
use std::time::{Duration, Instant};

use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use textwrap::core::display_width;

use assistd_ipc::{AgentId, EventBody, RelayStepEnd, RelayStepPlan};
use assistd_utils::terminal_text::escape_controls_single_line;

use super::{
    BlockTiming, CompactionBlock, OutputItem, OutputPane, ToolBlock, ToolState, elapsed_text,
};
use crate::text::ellipsize;
use crate::theme::Theme;
use crate::ui::compact_count;

/// Latest turns a running sub-agent shows beneath its line.
const TAIL_TURNS: usize = 4;
/// Columns a description keeps on a sub-agent's line however narrow the pane.
const MIN_DESCRIPTION_COLS: usize = 16;
/// Marks a sub-agent that neither waits on another step nor is waited on.
const UNORDERED_MARKER: &str = ">";
const NOT_RUN: &str = " · not run";
const STOPPED_MESSAGE: &str = "stopped before it reported";

/// Every sub-agent one `relay` call planned, in plan order.
pub(crate) struct RelayRun {
    steps: Vec<RelayStepTrace>,
}

impl RelayRun {
    pub(super) fn planned(plan: Vec<RelayStepPlan>) -> Self {
        let waited_on: Vec<u32> = plan
            .iter()
            .flat_map(|planned| planned.after.iter().copied())
            .collect();
        let steps = (1..)
            .zip(plan)
            .map(|(step, planned)| {
                let linked = !planned.after.is_empty()
                    || u32::try_from(step).is_ok_and(|step| waited_on.contains(&step));
                RelayStepTrace::pending(planned, step, linked)
            })
            .collect();
        Self { steps }
    }

    /// Hand step `step`, counted from 1, to sub-agent `agent`; an unknown step is ignored.
    pub(super) fn start(&mut self, step: u32, agent: AgentId) {
        if let Some(trace) = self.step_mut(step) {
            trace.start(agent);
        }
    }

    /// End step `step`, counted from 1, after it ran for `took`, if it is running.
    pub(super) fn end_step(&mut self, step: u32, end: RelayStepEnd, took: Duration) {
        if let Some(trace) = self.step_mut(step) {
            trace.finish(end, took);
        }
    }

    /// Record `body` as a turn of the step sub-agent `agent` is running; with none, it is
    /// dropped.
    pub(super) fn apply(&mut self, agent: AgentId, body: EventBody) {
        if let Some(step) = self.steps.iter_mut().find(|step| step.is_run_by(agent)) {
            step.apply(body);
        }
    }

    fn step_mut(&mut self, step: u32) -> Option<&mut RelayStepTrace> {
        let index = usize::try_from(step).ok()?.checked_sub(1)?;
        self.steps.get_mut(index)
    }

    /// Fail a step still running when the relay's tool call ends.
    pub(super) fn end(&mut self) {
        for step in &mut self.steps {
            if let StepState::Running { started_at, .. } = step.state {
                let stopped = RelayStepEnd::Failed {
                    message: STOPPED_MESSAGE.into(),
                };
                step.finish(stopped, started_at.elapsed());
            }
        }
    }
}

/// One plan step: what it is for, where it stands, and what its sub-agent did.
struct RelayStepTrace {
    description: String,
    agent: String,
    /// Position in the plan, counted from 1.
    step: usize,
    /// The positions of the steps whose reports it is handed.
    after: Vec<u32>,
    /// It waits on another step or another waits on it, so it is marked with its position.
    linked: bool,
    state: StepState,
    /// Tokens its history has held, once reported.
    tokens: Option<u32>,
    /// Its sub-agent's turn, reduced from its events as any agent's is.
    transcript: OutputPane,
}

impl RelayStepTrace {
    fn pending(planned: RelayStepPlan, step: usize, linked: bool) -> Self {
        Self {
            description: planned.description,
            agent: planned.agent,
            step,
            after: planned.after,
            linked,
            state: StepState::Pending,
            tokens: None,
            transcript: OutputPane::new(),
        }
    }

    fn start(&mut self, agent: AgentId) {
        self.state = StepState::Running {
            agent,
            started_at: Instant::now(),
        };
    }

    /// Record `body`, one event of the sub-agent's turn or one stored message of its history.
    fn apply(&mut self, body: EventBody) {
        match body {
            EventBody::ContextSize { total, .. } => self.tokens = Some(total),
            entry @ EventBody::HistoryEntry { .. } => self.transcript.push_history_entry(entry),
            body => self.transcript.apply_agent_event(body),
        }
    }

    fn finish(&mut self, outcome: RelayStepEnd, elapsed: Duration) {
        if !matches!(self.state, StepState::Running { .. }) {
            return;
        }
        self.transcript.abandon_running_tool();
        self.state = StepState::Finished { elapsed, outcome };
    }

    fn is_run_by(&self, agent: AgentId) -> bool {
        matches!(self.state, StepState::Running { agent: runner, .. } if runner == agent)
    }

    fn tool_uses(&self) -> usize {
        self.transcript
            .items
            .iter()
            .filter(|item| matches!(item, OutputItem::Tool(_)))
            .count()
    }

    /// `>`, or `2.` for a step that waits on another or is waited on.
    fn marker(&self) -> String {
        if self.linked {
            format!("{}.", self.step)
        } else {
            UNORDERED_MARKER.to_string()
        }
    }

    /// The marker's style: dim until the step starts, then the color of how it stands.
    fn marker_style(&self, theme: &Theme) -> Style {
        let color = match &self.state {
            StepState::Pending => return theme.meta_style().add_modifier(Modifier::DIM),
            StepState::Running { .. } => theme.accent,
            StepState::Finished {
                outcome: RelayStepEnd::Answered { .. },
                ..
            } => theme.success,
            StepState::Finished {
                outcome: RelayStepEnd::Failed { .. },
                ..
            } => theme.error,
        };
        Style::default().fg(color).add_modifier(Modifier::BOLD)
    }

    /// ` · after 1, 2`, or ` · after none` for a later step handed nothing; empty for a step
    /// handed just the step before it, as a chain's are, and for one marked as unordered.
    fn handed(&self) -> String {
        let before = (1..self.step)
            .next_back()
            .and_then(|before| u32::try_from(before).ok());
        if !self.linked || self.after.iter().copied().eq(before) {
            return String::new();
        }
        let named = match self.after.as_slice() {
            [] => "none".to_string(),
            after => after
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", "),
        };
        format!(" · after {named}")
    }

    /// `3 tool uses · 12.1k tokens · 41s`, leaving out tokens not yet reported.
    fn stats(&self, elapsed: Duration) -> String {
        let uses = match self.tool_uses() {
            1 => "1 tool use".to_string(),
            count => format!("{count} tool uses"),
        };
        match self.tokens {
            Some(tokens) => format!(
                "{uses} · {} tokens · {}",
                compact_count(u64::from(tokens)),
                elapsed_text(elapsed)
            ),
            None => format!("{uses} · {}", elapsed_text(elapsed)),
        }
    }

    /// What follows the description on its line: a running step's stats, or that a step
    /// never ran once the relay `ended`.
    fn tail(&self, ended: bool) -> String {
        match &self.state {
            StepState::Running { started_at, .. } => {
                format!(" · {}", self.stats(started_at.elapsed()))
            }
            StepState::Pending if ended => NOT_RUN.to_string(),
            StepState::Pending | StepState::Finished { .. } => String::new(),
        }
    }

    /// One row per tool call, message and compaction of its turn, oldest first.
    fn turn_rows(&self, theme: &Theme) -> Vec<DetailRow> {
        self.transcript
            .items
            .iter()
            .filter_map(|item| match item {
                OutputItem::Tool(block) => Some(call_row(block, theme)),
                OutputItem::Assistant(text) => message_row(text, theme),
                OutputItem::Compaction(block) => Some(compaction_row(block, theme)),
                _ => None,
            })
            .collect()
    }

    /// The rows beneath its line: the latest turns while it runs, then how it ended. `all`
    /// keeps every turn and names the file a report was saved to.
    fn detail_rows(&self, all: bool, theme: &Theme) -> Vec<DetailRow> {
        let mut rows = self.turn_rows(theme);
        let shown = match (&self.state, all) {
            (_, true) => rows.len(),
            (StepState::Running { .. }, false) => TAIL_TURNS.min(rows.len()),
            _ => 0,
        };
        rows.drain(..rows.len() - shown);
        match &self.state {
            StepState::Pending | StepState::Running { .. } => {}
            StepState::Finished {
                elapsed,
                outcome: RelayStepEnd::Answered { answer_file },
            } => {
                rows.push(DetailRow::cut(
                    format!("Done ({})", self.stats(*elapsed)),
                    theme.meta_style(),
                ));
                if all {
                    rows.push(report_row(answer_file, theme));
                }
            }
            StepState::Finished {
                elapsed,
                outcome: RelayStepEnd::Failed { message },
            } => rows.push(DetailRow::wrapped(
                format!(
                    "Failed: {} ({})",
                    escape_controls_single_line(message),
                    self.stats(*elapsed)
                ),
                theme.error_style(),
            )),
        }
        rows
    }
}

enum StepState {
    Pending,
    /// Sub-agent `agent` is running it.
    Running {
        agent: AgentId,
        started_at: Instant,
    },
    Finished {
        elapsed: Duration,
        outcome: RelayStepEnd,
    },
}

/// One row beneath a sub-agent's line.
struct DetailRow {
    text: String,
    style: Style,
    /// Wrapped onto further rows when too long, where the others are cut.
    wraps: bool,
}

impl DetailRow {
    fn cut(text: String, style: Style) -> Self {
        Self {
            text,
            style,
            wraps: false,
        }
    }

    fn wrapped(text: String, style: Style) -> Self {
        Self {
            text,
            style,
            wraps: true,
        }
    }
}

/// Draw `run` as one line per sub-agent, each behind its marker with its rows beneath.
/// `collapsed` leaves a running step its latest turns and a finished one only how it ended;
/// `ended` says the relay's tool call is over.
pub(super) fn render_relay_block(
    out: &mut Vec<Line<'static>>,
    run: &RelayRun,
    ended: bool,
    collapsed: bool,
    width: u16,
    theme: &Theme,
) {
    let markers: Vec<String> = run.steps.iter().map(RelayStepTrace::marker).collect();
    let marker_cols = markers
        .iter()
        .map(|marker| display_width(marker))
        .max()
        .unwrap_or(0)
        + 1;
    let cols = usize::from(width).saturating_sub(marker_cols).max(1);
    for (step, marker) in run.steps.iter().zip(markers) {
        let mut spans = vec![Span::styled(
            format!("{marker:marker_cols$}"),
            step.marker_style(theme),
        )];
        spans.extend(step_spans(step, ended, cols, theme));
        out.push(Line::from(spans));
        for row in step.detail_rows(!collapsed, theme) {
            push_detail_row(out, &row, marker_cols, cols);
        }
    }
    out.push(Line::from(""));
}

/// `{agent} · {description}{handed}{tail}` in `cols` columns, the description cut to fit
/// but kept to at least [`MIN_DESCRIPTION_COLS`].
fn step_spans(
    step: &RelayStepTrace,
    ended: bool,
    cols: usize,
    theme: &Theme,
) -> [Span<'static>; 3] {
    let agent = format!("{} · ", escape_controls_single_line(&step.agent));
    let handed = step.handed();
    let tail = step.tail(ended);
    let room = cols
        .saturating_sub(display_width(&agent) + display_width(&handed) + display_width(&tail))
        .max(MIN_DESCRIPTION_COLS);
    let description = ellipsize(&escape_controls_single_line(&step.description), room);
    let (name_style, description_style) = match step.state {
        StepState::Pending => {
            let dim = theme.meta_style().add_modifier(Modifier::DIM);
            (dim, dim)
        }
        StepState::Running { .. } | StepState::Finished { .. } => (
            Style::default().add_modifier(Modifier::BOLD),
            Style::default(),
        ),
    };
    [
        Span::styled(agent, name_style),
        Span::styled(format!("{description}{handed}"), description_style),
        Span::styled(tail, theme.meta_style()),
    ]
}

/// `row` indented by `indent` columns, in `cols` columns of text.
fn push_detail_row(out: &mut Vec<Line<'static>>, row: &DetailRow, indent: usize, cols: usize) {
    let texts: Vec<String> = if row.wraps {
        textwrap::wrap(&row.text, cols)
            .into_iter()
            .map(Cow::into_owned)
            .collect()
    } else {
        vec![ellipsize(&row.text, cols)]
    };
    out.extend(texts.into_iter().map(|text| {
        Line::from(vec![
            Span::raw(" ".repeat(indent)),
            Span::styled(text, row.style),
        ])
    }));
}

fn call_row(block: &ToolBlock, theme: &Theme) -> DetailRow {
    let command = escape_controls_single_line(&block.command);
    let (text, style) = match block.state {
        ToolState::Running { .. } => (format!("$ {command} …"), theme.aside_style()),
        ToolState::Finished { exit_code, .. } if exit_code != 0 => (
            format!("$ {command}  [exit:{exit_code}]"),
            theme.error_style(),
        ),
        ToolState::Finished { .. } => (format!("$ {command}"), theme.code_style()),
    };
    DetailRow::cut(text, style)
}

/// The first line of what the sub-agent wrote in one message; `None` for a blank one.
fn message_row(text: &str, theme: &Theme) -> Option<DetailRow> {
    let first = text.lines().map(str::trim).find(|line| !line.is_empty())?;
    Some(DetailRow::cut(
        escape_controls_single_line(first).into_owned(),
        theme.aside_style(),
    ))
}

fn compaction_row(block: &CompactionBlock, theme: &Theme) -> DetailRow {
    let text = match block.timing {
        BlockTiming::Live { started_at } => format!(
            "compacting history… ({})",
            elapsed_text(started_at.elapsed())
        ),
        BlockTiming::Finished { elapsed } => {
            format!("compacted history in {}", elapsed_text(elapsed))
        }
    };
    DetailRow::cut(text, theme.aside_style())
}

fn report_row(answer_file: &Path, theme: &Theme) -> DetailRow {
    let path = answer_file.to_string_lossy();
    DetailRow::wrapped(
        format!("report saved to {}", escape_controls_single_line(&path)),
        theme.meta_style(),
    )
}
