//! The question prompt drawn under the transcript while the agent waits on its answer.

use assistd_utils::terminal_text::escape_controls_single_line;
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::Line;

use super::super::app::{AnswerTo, QuestionChoice, QuestionPrompt};
use super::super::theme::Theme;
use super::{
    CONFIRM_BORDER_ROWS, TRANSCRIPT_MIN_ROWS, choice_rows, render_prompt_dock, typed_label,
};

const OWN_WORDS_PLACEHOLDER: &str = "Something else (type your answer)";

/// Draw the question and its answers at the bottom of `area` in place of the input line,
/// returning the rows above it for the transcript.
pub(super) fn render_question_dock(
    frame: &mut Frame<'_>,
    area: Rect,
    prompt: &QuestionPrompt,
    theme: &Theme,
) -> Rect {
    let width = usize::from(area.width.saturating_sub(2));
    let max_rows =
        usize::from(area.height).saturating_sub(TRANSCRIPT_MIN_ROWS + CONFIRM_BORDER_ROWS);
    let choices = question_choice_rows(prompt, width, theme);
    let text_budget = max_rows.saturating_sub(choices.len() + 1).max(1);
    let mut body = question_rows(&prompt.question.text, width, text_budget);
    body.push(Line::default());
    body.extend(choices);
    let title = match prompt.answer_to {
        AnswerTo::Reply => " Question ".to_string(),
        AnswerTo::TaskRun(run) => format!(" Question from task run {run} "),
    };
    render_prompt_dock(frame, area, title, theme.accent_style(), body)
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

/// The question's options and the row the user's own answer is typed on, numbered.
fn question_choice_rows(
    prompt: &QuestionPrompt,
    width: usize,
    theme: &Theme,
) -> Vec<Line<'static>> {
    choice_rows(&prompt.choices, width, theme, |choice| match choice {
        QuestionChoice::Option(index) => prompt.question.options[index].clone(),
        QuestionChoice::OwnWords | QuestionChoice::Dismiss => typed_label(
            prompt.choices.typed(),
            "Something else",
            OWN_WORDS_PLACEHOLDER,
        ),
    })
}
