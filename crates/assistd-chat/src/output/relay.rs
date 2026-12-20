//! A relay's sub-agents, drawn in place of the `relay` tool block: one line each behind a
//! marker, the latest turns of a running one beneath it, and how each ended. A turn that
//! is itself a relay is drawn as its own sub-agents, indented, a map step as one line
//! that counts its items, with a numbered list of its runs beneath while it runs, and a
//! step under review with the checks of its answer beneath.

use std::borrow::Cow;
use std::ops::Range;
use std::path::Path;
use std::time::{Duration, Instant};

use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use textwrap::core::display_width;

use assistd_ipc::{AgentId, EventBody, RelayStepEnd, RelayStepPlan, RelayVerdict};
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
/// Columns of a map step's list shown on its line before it has turned into its items.
const MAX_OVER_COLS: usize = 32;
/// Rows a running map step's parts take while collapsed, a row for each cut included.
const MAP_LIST_ROWS: usize = 15;
/// Parts listed above the one a running map step has reached.
const MAP_LIST_LEAD: usize = 4;
/// Marks a sub-agent that neither waits on another step nor is waited on.
const UNORDERED_MARKER: &str = ">";
const NOT_RUN: &str = " · not run";
const REUSED: &str = "from an earlier call";
const STOPPED_MESSAGE: &str = "stopped before it reported";

/// Every sub-agent one `relay` call planned: its plan's steps in order, then the parts
/// its map steps turned into and the checks of its steps' answers, each numbered by its
/// place here.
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
                let linked = !planned.after.is_empty() || waited_on.contains(&step);
                RelayStepTrace::pending(planned, step, linked)
            })
            .collect();
        Self { steps }
    }

    /// Turn map step `step`, counted from 1, into `parts`, numbered on from the last step
    /// or part known; an unknown step is ignored.
    pub(super) fn expand(&mut self, step: u32, parts: Vec<RelayStepPlan>) {
        let Some(map) = self.step_mut(step) else {
            return;
        };
        if matches!(map.state, StepState::Pending) {
            map.state = StepState::Expanded {
                started_at: Instant::now(),
            };
        }
        let first = u32::try_from(self.steps.len()).unwrap_or(u32::MAX);
        let parts =
            (first.saturating_add(1)..)
                .zip(1..)
                .zip(parts)
                .map(|((number, place), planned)| {
                    RelayStepTrace::part(planned, number, MapPart { of: step, place })
                });
        self.steps.extend(parts);
    }

    /// Add `check`, a check of the answer of step `step`, numbered on from the last step
    /// or part known.
    pub(super) fn check(&mut self, step: u32, check: RelayStepPlan) {
        let known = u32::try_from(self.steps.len()).unwrap_or(u32::MAX);
        self.steps.push(RelayStepTrace {
            checks: Some(step),
            ..RelayStepTrace::pending(check, known.saturating_add(1), false)
        });
    }

    /// Record the verdict run `check`, counted from 1, gave; an unknown run is ignored.
    pub(super) fn give_verdict(&mut self, check: u32, verdict: RelayVerdict) {
        if let Some(trace) = self.step_mut(check) {
            trace.verdict = Some(verdict);
        }
    }

    /// Hand step `step`, counted from 1, to sub-agent `agent`; an unknown step is ignored.
    pub(super) fn start(&mut self, step: u32, agent: AgentId) {
        if let Some(trace) = self.step_mut(step) {
            trace.start(agent);
        }
    }

    /// End step `step`, counted from 1, after it ran for `took`, unless it has ended.
    pub(super) fn end_step(&mut self, step: u32, end: RelayStepEnd, took: Duration) {
        if let Some(trace) = self.step_mut(step) {
            trace.finish(end, took);
        }
    }

    /// Record `body` as the sub-agent streamed it that `path` leads to: the one running a
    /// step here, then the sub-agents of each one's latest relay in turn. With no such
    /// sub-agent, it is dropped.
    pub(super) fn apply(&mut self, path: &[AgentId], body: EventBody) {
        let Some((agent, below)) = path.split_first() else {
            return;
        };
        if let Some(step) = self.steps.iter_mut().find(|step| step.is_run_by(*agent)) {
            step.apply(below, body);
        }
    }

    fn step_mut(&mut self, step: u32) -> Option<&mut RelayStepTrace> {
        let index = usize::try_from(step).ok()?.checked_sub(1)?;
        self.steps.get_mut(index)
    }

    fn parts_of(&self, step: u32) -> impl Iterator<Item = &RelayStepTrace> {
        self.steps
            .iter()
            .filter(move |part| part.part.is_some_and(|part| part.of == step))
    }

    fn checks_of(&self, step: u32) -> impl Iterator<Item = &RelayStepTrace> {
        self.steps
            .iter()
            .filter(move |check| check.checks == Some(step))
    }

    /// Where the review of `step`'s answer stands, by its latest check: ` · checking,
    /// round 2` while that runs, then what it made of the answer. Nothing for a step no
    /// check was announced for.
    fn review_progress(&self, step: &RelayStepTrace) -> String {
        let Some((earlier, latest)) = self.checks_of(step.step).enumerate().last() else {
            return String::new();
        };
        let rounds = earlier + 1;
        let after = match rounds {
            1 => "after 1 round".to_string(),
            rounds => format!("after {rounds} rounds"),
        };
        let step_ended = matches!(step.state, StepState::Finished { .. });
        match (&latest.state, latest.verdict) {
            (StepState::Finished { .. }, Some(RelayVerdict::Accept)) => {
                format!(" · accepted {after}")
            }
            (StepState::Finished { .. }, Some(RelayVerdict::Revise)) if step_ended => {
                format!(" · not accepted {after}")
            }
            (StepState::Finished { .. }, Some(RelayVerdict::Revise)) => {
                format!(" · revising, round {rounds}")
            }
            (StepState::Finished { .. }, None) => format!(" · no verdict in round {rounds}"),
            _ => format!(" · checking, round {rounds}"),
        }
    }

    /// ` · 12 of 30` for map step `step` once it has turned into its items, the parts
    /// handed no report, with ` · joining` once every item has ended; before, the list
    /// it is run across. Nothing for a step that is no map.
    fn map_progress(&self, step: &RelayStepTrace) -> String {
        let Some(over) = &step.over else {
            return String::new();
        };
        let (items, ended) = self
            .parts_of(step.step)
            .filter(|part| part.after.is_empty())
            .fold((0usize, 0usize), |(items, ended), item| {
                let has_ended = matches!(item.state, StepState::Finished { .. });
                (items + 1, ended + usize::from(has_ended))
            });
        if items == 0 {
            let over = ellipsize(&escape_controls_single_line(over), MAX_OVER_COLS);
            return format!(" · over {over}");
        }
        let joining = ended == items && matches!(step.state, StepState::Expanded { .. });
        format!(
            " · {ended} of {items}{}",
            if joining { " · joining" } else { "" }
        )
    }

    /// Fail a step still running when the relay's tool call ends.
    pub(super) fn end(&mut self) {
        for step in &mut self.steps {
            if let StepState::Running { started_at, .. } | StepState::Expanded { started_at } =
                step.state
            {
                let stopped = RelayStepEnd::Failed {
                    message: STOPPED_MESSAGE.into(),
                };
                step.finish(stopped, started_at.elapsed());
            }
        }
    }
}

/// One plan step, one part of a map step, or one check of a step's answer: what it is
/// for, where it stands, and what its sub-agent did.
struct RelayStepTrace {
    description: String,
    agent: String,
    /// Its number, counted from 1: a step's position in the plan, a part's after them.
    step: u32,
    /// The list a map step is run across, as its call named it.
    over: Option<String>,
    /// Where a part stands in its map step.
    part: Option<MapPart>,
    /// The step whose answer a check checks, by its position in the plan.
    checks: Option<u32>,
    /// What a check made of the answer, once it has said.
    verdict: Option<RelayVerdict>,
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
    fn pending(planned: RelayStepPlan, step: u32, linked: bool) -> Self {
        Self {
            description: planned.description,
            agent: planned.agent,
            step,
            over: planned.map.map(|map| map.over),
            part: None,
            checks: None,
            verdict: None,
            after: planned.after,
            linked,
            state: StepState::Pending,
            tokens: None,
            transcript: OutputPane::new(),
        }
    }

    /// The run numbered `number` that is `part` of a map step, as announced.
    fn part(planned: RelayStepPlan, number: u32, part: MapPart) -> Self {
        Self {
            part: Some(part),
            ..Self::pending(planned, number, false)
        }
    }

    /// Hand it to sub-agent `agent`. One started before starts over, and what its earlier
    /// sub-agent did is dropped.
    fn start(&mut self, agent: AgentId) {
        if !matches!(self.state, StepState::Pending) {
            self.tokens = None;
            self.transcript = OutputPane::new();
        }
        self.state = StepState::Running {
            agent,
            started_at: Instant::now(),
        };
    }

    /// Record `body`, one event of the sub-agent's turn or one stored message of its
    /// history; with a path `below`, as the sub-agent's it leads to from its latest relay.
    fn apply(&mut self, below: &[AgentId], body: EventBody) {
        if !below.is_empty() {
            self.transcript.apply_sub_agent_event(below, body);
            return;
        }
        match body {
            EventBody::ContextSize { total, .. } => self.tokens = Some(total),
            entry @ EventBody::HistoryEntry { .. } => self.transcript.push_history_entry(entry),
            body => self.transcript.apply_agent_event(body),
        }
    }

    /// End it, unless it has ended.
    fn finish(&mut self, outcome: RelayStepEnd, elapsed: Duration) {
        if matches!(self.state, StepState::Finished { .. }) {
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

    /// `>`, or `2.` for a step that waits on another or is waited on, and for a map
    /// step's part, numbered by its place among them.
    fn marker(&self) -> String {
        match self.part {
            Some(part) => format!("{}.", part.place),
            None if self.linked => format!("{}.", self.step),
            None => UNORDERED_MARKER.to_string(),
        }
    }

    fn marker_style(&self, theme: &Theme) -> Style {
        let color = match &self.state {
            StepState::Pending => return theme.meta_style().add_modifier(Modifier::DIM),
            StepState::Running { .. } | StepState::Expanded { .. } => theme.accent,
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
        let before = self.step.checked_sub(1).filter(|before| *before > 0);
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

    /// `3 tool uses · 12.1k tokens · 41s`, leaving out tokens not yet reported; the time
    /// alone for a map step, which makes no call of its own.
    fn stats(&self, elapsed: Duration) -> String {
        if self.over.is_some() {
            return elapsed_text(elapsed);
        }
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
            StepState::Running { started_at, .. } | StepState::Expanded { started_at } => {
                format!(" · {}", self.stats(started_at.elapsed()))
            }
            StepState::Pending if ended => NOT_RUN.to_string(),
            StepState::Pending | StepState::Finished { .. } => String::new(),
        }
    }

    /// How a run that reported is said to have ended: a check by its verdict.
    fn answered_as(&self) -> &'static str {
        match (self.checks, self.verdict) {
            (None, _) => "Done",
            (Some(_), Some(RelayVerdict::Accept)) => "Accepted",
            (Some(_), Some(RelayVerdict::Revise)) => "Revise",
            (Some(_), None) => "No verdict",
        }
    }

    /// `Done (1 tool use · 9s)` for a run that reported after `elapsed`, or `Done (from an
    /// earlier call)` for a step whose report was `reused`.
    fn answered_text(&self, elapsed: Duration, reused: bool) -> String {
        if reused {
            format!("{} ({REUSED})", self.answered_as())
        } else {
            format!("{} ({})", self.answered_as(), self.stats(elapsed))
        }
    }

    /// ` · Done (1 tool use · 9s)` or ` · Failed` once it has ended, for a line that has
    /// no rows beneath it to say so.
    fn ended_tail(&self) -> String {
        match &self.state {
            StepState::Finished {
                elapsed,
                outcome: RelayStepEnd::Answered { reused, .. },
            } => format!(" · {}", self.answered_text(*elapsed, *reused)),
            StepState::Finished {
                outcome: RelayStepEnd::Failed { .. },
                ..
            } => " · Failed".to_string(),
            StepState::Pending | StepState::Running { .. } | StepState::Expanded { .. } => {
                String::new()
            }
        }
    }

    /// One detail per tool call, message and compaction of its turn, oldest first; a
    /// relay it called is its sub-agents.
    fn turns(&self, theme: &Theme) -> Vec<StepDetail<'_>> {
        self.transcript
            .items
            .iter()
            .filter_map(|item| match item {
                OutputItem::Tool(ToolBlock {
                    relay: Some(run),
                    state,
                    ..
                }) => Some(StepDetail::SubAgents {
                    run,
                    ended: !matches!(state, ToolState::Running { .. }),
                }),
                OutputItem::Tool(block) => Some(StepDetail::Row(call_row(block, theme))),
                OutputItem::Assistant(text) => message_row(text, theme).map(StepDetail::Row),
                OutputItem::Compaction(block) => {
                    Some(StepDetail::Row(compaction_row(block, theme)))
                }
                _ => None,
            })
            .collect()
    }

    /// What is drawn beneath its line: the latest turns while it runs, then how it ended.
    /// `all` keeps every turn and names the file a report was saved to.
    fn details(&self, all: bool, theme: &Theme) -> Vec<StepDetail<'_>> {
        let mut details = self.turns(theme);
        let shown = match (&self.state, all) {
            (_, true) => details.len(),
            (StepState::Running { .. }, false) => TAIL_TURNS.min(details.len()),
            _ => 0,
        };
        details.drain(..details.len() - shown);
        details.extend(self.end_rows(all, theme).into_iter().map(StepDetail::Row));
        details
    }

    /// How it ended, once it has; `all` names the file a report was saved to.
    fn end_rows(&self, all: bool, theme: &Theme) -> Vec<DetailRow> {
        match &self.state {
            StepState::Pending | StepState::Running { .. } | StepState::Expanded { .. } => {
                Vec::new()
            }
            StepState::Finished {
                elapsed,
                outcome:
                    RelayStepEnd::Answered {
                        answer_file,
                        reused,
                    },
            } => {
                let done =
                    DetailRow::cut(self.answered_text(*elapsed, *reused), theme.meta_style());
                if all {
                    vec![done, report_row(answer_file, theme)]
                } else {
                    vec![done]
                }
            }
            StepState::Finished {
                elapsed,
                outcome: RelayStepEnd::Failed { message },
            } => vec![DetailRow::wrapped(
                format!(
                    "Failed: {} ({})",
                    escape_controls_single_line(message),
                    self.stats(*elapsed)
                ),
                theme.error_style(),
            )],
        }
    }
}

/// One run of a map step among those it turned into.
#[derive(Debug, Clone, Copy)]
struct MapPart {
    /// The map step, by its position in the plan.
    of: u32,
    /// Its place among the map step's parts, counted from 1: the items, then the joins.
    place: u32,
}

enum StepState {
    Pending,
    /// Sub-agent `agent` is running it.
    Running {
        agent: AgentId,
        started_at: Instant,
    },
    /// A map step whose parts are under way.
    Expanded {
        started_at: Instant,
    },
    Finished {
        elapsed: Duration,
        outcome: RelayStepEnd,
    },
}

/// One thing drawn beneath a sub-agent's line.
enum StepDetail<'a> {
    Row(DetailRow),
    /// The sub-agents of a relay it called, whose tool call has `ended` or not.
    SubAgents {
        run: &'a RelayRun,
        ended: bool,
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

/// How a relay's sub-agents are drawn, at every depth.
#[derive(Clone, Copy)]
struct TreeLayout<'a> {
    /// Leaves a running step its latest turns and a finished one only how it ended.
    collapsed: bool,
    width: usize,
    theme: &'a Theme,
}

/// Draw `run` as one line per sub-agent behind its marker, its rows beneath, a relay it
/// called among them as that relay's sub-agents. `collapsed` is as [`TreeLayout`] says;
/// `ended` says the relay's tool call is over.
pub(super) fn render_relay_block(
    out: &mut Vec<Line<'static>>,
    run: &RelayRun,
    ended: bool,
    collapsed: bool,
    width: u16,
    theme: &Theme,
) {
    let layout = TreeLayout {
        collapsed,
        width: usize::from(width),
        theme,
    };
    push_sub_agents(out, run, ended, 0, layout);
    out.push(Line::from(""));
}

/// Draw the sub-agents of `run`, whose tool call has `ended` or not, `indent` columns in.
fn push_sub_agents(
    out: &mut Vec<Line<'static>>,
    run: &RelayRun,
    ended: bool,
    indent: usize,
    layout: TreeLayout<'_>,
) {
    let planned: Vec<&RelayStepTrace> = run
        .steps
        .iter()
        .filter(|step| step.part.is_none() && step.checks.is_none())
        .collect();
    push_steps(out, run, &planned, ended, indent, layout);
}

/// Draw `steps` of `run`, whose tool call has `ended` or not, `indent` columns in, each
/// with its parts and its checks under it. A part or a check of a collapsed tree is one
/// line that says how it ended, with rows beneath it only while it runs.
fn push_steps(
    out: &mut Vec<Line<'static>>,
    run: &RelayRun,
    steps: &[&RelayStepTrace],
    ended: bool,
    indent: usize,
    layout: TreeLayout<'_>,
) {
    let markers: Vec<String> = steps.iter().map(|step| step.marker()).collect();
    let marker_cols = markers
        .iter()
        .map(|marker| display_width(marker))
        .max()
        .unwrap_or(0)
        + 1;
    let beneath = indent + marker_cols;
    let cols = layout.width.saturating_sub(beneath).max(1);
    for (step, marker) in steps.iter().zip(markers) {
        let mut spans = vec![Span::styled(
            format!("{:indent$}{marker:marker_cols$}", ""),
            step.marker_style(layout.theme),
        )];
        let listed = layout.collapsed && (step.part.is_some() || step.checks.is_some());
        let mut tail = format!(
            "{}{}{}",
            run.map_progress(step),
            run.review_progress(step),
            step.tail(ended)
        );
        if listed {
            tail.push_str(&step.ended_tail());
        }
        spans.extend(step_spans(step, tail, cols, layout.theme));
        out.push(Line::from(spans));
        push_parts(out, run, step, ended, beneath, layout);
        if listed && !matches!(step.state, StepState::Running { .. }) {
            continue;
        }
        for detail in step.details(!layout.collapsed, layout.theme) {
            match detail {
                StepDetail::Row(row) => push_detail_row(out, &row, beneath, cols),
                StepDetail::SubAgents { run, ended } => {
                    push_sub_agents(out, run, ended, beneath, layout);
                }
            }
        }
        push_checks(out, run, step, ended, beneath, layout);
    }
}

/// Draw the checks of the answer of `step`, a step of `run`: all of them in an expanded
/// tree, and in a collapsed one only while the step is under way.
fn push_checks(
    out: &mut Vec<Line<'static>>,
    run: &RelayRun,
    step: &RelayStepTrace,
    ended: bool,
    indent: usize,
    layout: TreeLayout<'_>,
) {
    if layout.collapsed && !matches!(step.state, StepState::Running { .. }) {
        return;
    }
    let checks: Vec<&RelayStepTrace> = run.checks_of(step.step).collect();
    push_steps(out, run, &checks, ended, indent, layout);
}

/// Draw the parts of `map`, a step of `run`: all of them in an expanded tree; in a
/// collapsed one, while the step runs, those [`listed_window`] keeps, with a row for the
/// parts cut above and one for those cut below.
fn push_parts(
    out: &mut Vec<Line<'static>>,
    run: &RelayRun,
    map: &RelayStepTrace,
    ended: bool,
    indent: usize,
    layout: TreeLayout<'_>,
) {
    let under_way = matches!(map.state, StepState::Expanded { .. });
    if map.over.is_none() || (layout.collapsed && !under_way) {
        return;
    }
    let parts: Vec<&RelayStepTrace> = run.parts_of(map.step).collect();
    if !layout.collapsed {
        push_steps(out, run, &parts, ended, indent, layout);
        return;
    }
    let listed = listed_window(&parts);
    let (earlier, later) = (listed.start, parts.len() - listed.end);
    let cut_row = |hidden: usize, side: &str| {
        let style = layout.theme.meta_style().add_modifier(Modifier::DIM);
        Line::from(Span::styled(
            format!("{:indent$}… {hidden} {side}", ""),
            style,
        ))
    };
    if earlier > 0 {
        out.push(cut_row(earlier, "earlier"));
    }
    push_steps(out, run, &parts[listed], ended, indent, layout);
    if later > 0 {
        out.push(cut_row(later, "later"));
    }
}

/// Which of a running map step's `parts` are listed in [`MAP_LIST_ROWS`] rows, counting a
/// row for each end that is cut: those around the first part that is running, or is next
/// to run. A cut never hides one part alone.
fn listed_window(parts: &[&RelayStepTrace]) -> Range<usize> {
    let count = parts.len();
    if count <= MAP_LIST_ROWS {
        return 0..count;
    }
    let reached = parts
        .iter()
        .position(|part| matches!(part.state, StepState::Running { .. }))
        .or_else(|| {
            parts
                .iter()
                .position(|part| matches!(part.state, StepState::Pending))
        })
        .unwrap_or(count - 1);
    let start = match reached.saturating_sub(MAP_LIST_LEAD) {
        1 => 0,
        start => start,
    };
    let room = MAP_LIST_ROWS - usize::from(start > 0);
    if start + room >= count {
        return count + 1 - MAP_LIST_ROWS..count;
    }
    start..start + room - 1
}

/// `{agent} · {description}{handed}{tail}` in `cols` columns, the description cut to fit
/// but kept to at least [`MIN_DESCRIPTION_COLS`].
fn step_spans(
    step: &RelayStepTrace,
    tail: String,
    cols: usize,
    theme: &Theme,
) -> [Span<'static>; 3] {
    let agent = format!("{} · ", escape_controls_single_line(&step.agent));
    let handed = step.handed();
    let room = cols
        .saturating_sub(display_width(&agent) + display_width(&handed) + display_width(&tail))
        .max(MIN_DESCRIPTION_COLS);
    let description = ellipsize(&escape_controls_single_line(&step.description), room);
    let (name_style, description_style) = match step.state {
        StepState::Pending => {
            let dim = theme.meta_style().add_modifier(Modifier::DIM);
            (dim, dim)
        }
        StepState::Running { .. } | StepState::Expanded { .. } | StepState::Finished { .. } => (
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
