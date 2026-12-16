//! The questions drawn under the transcript while the agent waits on their answers.

use assistd_utils::terminal_text::escape_controls_single_line;
use ratatui::Frame;
use ratatui::layout::{Margin, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use super::super::app::{AnswerTo, QuestionChoice, QuestionPage, QuestionPrompt};
use super::super::settings::place_cursor;
use super::super::text::{ellipsize, locate_cursor, wrap_input};
use super::super::theme::Theme;
use super::{
    CONFIRM_BORDER_ROWS, TRANSCRIPT_MIN_ROWS, choice_lead, indented_rows, render_prompt_dock,
    saturating_u16,
};

const OWN_WORDS_PLACEHOLDER: &str = "Other...";
const ANSWER_INDENT: &str = "  ";

/// A page's rows, and the row and column among them where the cursor goes while the user's
/// own answer is selected.
struct PageRows {
    lines: Vec<Line<'static>>,
    cursor: Option<(usize, usize)>,
}

/// Draw the page on screen at the bottom of `area` in place of the input line, returning the
/// rows above it for the transcript.
pub(super) fn render_question_dock(
    frame: &mut Frame<'_>,
    area: Rect,
    prompt: &QuestionPrompt,
    theme: &Theme,
) -> Rect {
    let width = usize::from(area.width.saturating_sub(2));
    let max_rows =
        usize::from(area.height).saturating_sub(TRANSCRIPT_MIN_ROWS + CONFIRM_BORDER_ROWS);
    let rows = match prompt.shown_question() {
        Some((_, page)) => question_page_rows(page, width, max_rows, theme),
        None => PageRows {
            lines: submit_page_rows(prompt.pages(), width, max_rows, theme),
            cursor: None,
        },
    };
    let title = page_title(prompt);
    let output_area = render_prompt_dock(frame, area, title, theme.accent_style(), rows.lines);
    if let Some((row, column)) = rows.cursor {
        let dock = Rect {
            y: output_area.bottom(),
            height: area.height.saturating_sub(output_area.height),
            ..area
        };
        place_cursor(frame, dock.inner(Margin::new(1, 1)), row, column);
    }
    output_area
}

/// The keys the page on screen takes.
pub(super) fn question_hint(prompt: &QuestionPrompt) -> &'static str {
    match prompt.shown_question() {
        None => "Enter submit · ← change an answer",
        Some(_) if prompt.pages().len() == 1 => "↑/↓ select · Enter answer · Esc skip",
        Some(_) => "↑/↓ select · Enter answer · ←/→ turn page · Esc skip the rest",
    }
}

fn page_title(prompt: &QuestionPrompt) -> String {
    let page = match (prompt.shown_question(), prompt.pages().len()) {
        (None, _) => "Your answers".to_string(),
        (Some(_), 1) => "Question".to_string(),
        (Some((number, _)), count) => format!("Question {number} of {count}"),
    };
    match prompt.answer_to {
        AnswerTo::Reply => format!(" {page} "),
        AnswerTo::TaskRun(run) => format!(" {page} · task run {run} "),
    }
}

/// The question of `page` over its answers.
fn question_page_rows(
    page: &QuestionPage,
    width: usize,
    max_rows: usize,
    theme: &Theme,
) -> PageRows {
    let choices = question_choice_rows(page, width, theme);
    let text_budget = max_rows.saturating_sub(choices.lines.len() + 1).max(1);
    let mut lines = question_rows(&page.question.text, width, text_budget);
    lines.push(Line::default());
    let cursor = choices
        .cursor
        .map(|(row, column)| (lines.len() + row, column));
    lines.extend(choices.lines);
    PageRows { lines, cursor }
}

/// Each question over its answer, one row each, then the row that submits them.
fn submit_page_rows(
    pages: &[QuestionPage],
    width: usize,
    max_rows: usize,
    theme: &Theme,
) -> Vec<Line<'static>> {
    let one_row = |text: &str| ellipsize(&escape_controls_single_line(text), width);
    let mut lines: Vec<Line<'static>> = pages
        .iter()
        .flat_map(|page| {
            let answer = match page.answer() {
                Some(answer) => Line::styled(
                    one_row(&format!("{ANSWER_INDENT}{answer}")),
                    Style::default().add_modifier(Modifier::BOLD),
                ),
                None => Line::styled(format!("{ANSWER_INDENT}Not answered"), theme.meta_style()),
            };
            [Line::raw(one_row(&page.question.text)), answer]
        })
        .collect();
    lines.truncate(max_rows.saturating_sub(2));
    lines.push(Line::default());
    lines.push(Line::styled("❯ Submit answers", theme.title_style()));
    lines
}

/// `text` wrapped between words, cut to `budget` rows.
fn question_rows(text: &str, width: usize, budget: usize) -> Vec<Line<'static>> {
    let style = Style::default().add_modifier(Modifier::BOLD);
    let escaped = escape_controls_single_line(text);
    let mut rows: Vec<String> = textwrap::wrap(&escaped, width.max(1))
        .into_iter()
        .map(String::from)
        .collect();
    if rows.len() > budget {
        rows.truncate(budget.saturating_sub(1));
        rows.push("…".to_string());
    }
    rows.into_iter()
        .map(|row| Line::styled(row, style))
        .collect()
}

/// The question's options, numbered and the picked one ticked, then the row the user's own
/// answer is typed on.
fn question_choice_rows(page: &QuestionPage, width: usize, theme: &Theme) -> PageRows {
    let mut lines = Vec::new();
    let mut cursor = None;
    for (index, (choice, selected)) in page.choices.rows().enumerate() {
        let (lead, style) = choice_lead(index, selected, theme);
        if let QuestionChoice::Option(option) = choice {
            let tick = if page.picked == Some(choice) {
                " ✓"
            } else {
                ""
            };
            let text = format!("{}{tick}", page.question.options[option]);
            lines.extend(indented_rows(&lead, &text, style, width));
            continue;
        }
        let lead = Span::styled(lead, style);
        let own_words = own_words_rows(page.choices.typed(), lead, width, theme);
        cursor = own_words
            .cursor
            .filter(|_| selected)
            .map(|(row, column)| (lines.len() + row, column));
        lines.extend(own_words.lines);
    }
    PageRows { lines, cursor }
}

/// `typed` after `lead`, wrapped to `width`, or the placeholder before anything is typed, with
/// the cursor where the next character goes.
fn own_words_rows(typed: &str, lead: Span<'static>, width: usize, theme: &Theme) -> PageRows {
    let indent = lead.width();
    if typed.is_empty() {
        let placeholder = Span::styled(OWN_WORDS_PLACEHOLDER, theme.meta_style());
        return PageRows {
            lines: vec![Line::from(vec![lead, placeholder])],
            cursor: Some((0, indent)),
        };
    }
    let chars: Vec<char> = escape_controls_single_line(typed).chars().collect();
    let rows = wrap_input(&chars, saturating_u16(indent), saturating_u16(width));
    let (cursor_row, cursor_column) = locate_cursor(&chars, &rows, chars.len());
    let mut row_lead = Some(lead);
    let lines = rows
        .iter()
        .map(|&(start, end)| {
            let lead = row_lead
                .take()
                .unwrap_or_else(|| Span::raw(" ".repeat(indent)));
            let text: String = chars[start..end].iter().collect();
            Line::from(vec![lead, Span::raw(text)])
        })
        .collect();
    PageRows {
        lines,
        cursor: Some((cursor_row, indent + cursor_column)),
    }
}
