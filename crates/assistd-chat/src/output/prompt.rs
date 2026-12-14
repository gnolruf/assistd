//! A user prompt as the transcript draws it: after `> ` on the user-message background, with
//! a chip in place of each mention of a path or a sub-agent.

use std::ops::Range;

use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use textwrap::core::display_width;

use crate::mention::{is_path, mentions};
use crate::theme::Theme;

const PROMPT_PREFIX: &str = "> ";
const PROMPT_INDENT: &str = "  ";
/// Pads a chip and stands for the spaces in its label, so wrapping keeps the chip whole.
const CHIP_SPACE: &str = "\u{a0}";

/// A prompt's text with chips in place of the mentions they stand for.
struct ChippedPrompt {
    text: String,
    /// The bytes of `text` each chip is at, in order.
    chips: Vec<Range<usize>>,
}

impl ChippedPrompt {
    /// `prompt` with a chip for each mention of a path, labelled with the path's last
    /// component, and for each mention of one of `agents`.
    fn new(prompt: &str, agents: &[String]) -> Self {
        let mut text = String::with_capacity(prompt.len());
        let mut chips = Vec::new();
        let mut copied = 0;
        for mention in mentions(prompt) {
            let label = if is_path(mention.target) {
                last_component(mention.target)
            } else if agents.iter().any(|agent| agent == mention.target) {
                &prompt[mention.start..mention.end]
            } else {
                continue;
            };
            text.push_str(&prompt[copied..mention.start]);
            let chip_start = text.len();
            text.push_str(CHIP_SPACE);
            text.push_str(&label.replace(' ', CHIP_SPACE));
            text.push_str(CHIP_SPACE);
            chips.push(chip_start..text.len());
            copied = mention.end;
        }
        text.push_str(&prompt[copied..]);
        Self { text, chips }
    }

    /// The bytes `row` of `text` in `plain`, those of them inside a chip in `chip`.
    fn row_spans(&self, row: Range<usize>, plain: Style, chip: Style) -> Vec<Span<'static>> {
        let mut spans = Vec::new();
        let mut drawn = row.start;
        for range in &self.chips {
            let (start, end) = (range.start.max(drawn), range.end.min(row.end));
            if start >= end {
                continue;
            }
            if drawn < start {
                spans.push(Span::styled(self.text[drawn..start].to_owned(), plain));
            }
            spans.push(Span::styled(self.text[start..end].to_owned(), chip));
            drawn = end;
        }
        if drawn < row.end {
            spans.push(Span::styled(self.text[drawn..row.end].to_owned(), plain));
        }
        spans
    }
}

/// Append `prompt` wrapped to `width`, each row filled to it, with a chip for each mention
/// of a path or of one of `agents`.
pub(super) fn render_prompt(
    out: &mut Vec<Line<'static>>,
    prompt: &str,
    agents: &[String],
    width: u16,
    theme: &Theme,
) {
    let chipped = ChippedPrompt::new(prompt, agents);
    let plain = user_style(theme);
    let chip = plain
        .patch(theme.title_style())
        .add_modifier(Modifier::REVERSED);
    let width = usize::from(width);
    let text_width = width.saturating_sub(display_width(PROMPT_PREFIX)).max(1);
    let mut wrapped_to = 0;
    for (index, row) in textwrap::wrap(&chipped.text, text_width).iter().enumerate() {
        let start = wrapped_to + chipped.text[wrapped_to..].find(row.as_ref()).unwrap_or(0);
        wrapped_to = start + row.len();
        let lead = if index == 0 {
            PROMPT_PREFIX
        } else {
            PROMPT_INDENT
        };
        let mut spans = vec![Span::styled(lead, plain)];
        spans.extend(chipped.row_spans(start..wrapped_to, plain, chip));
        let filled = display_width(lead) + display_width(row);
        spans.push(Span::styled(
            " ".repeat(width.saturating_sub(filled)),
            plain,
        ));
        out.push(Line::from(spans));
    }
}

/// `prompt` one row to a line of its own, mentions as typed.
pub(super) fn unwrapped_prompt_rows<'a>(
    prompt: &'a str,
    theme: &Theme,
) -> impl Iterator<Item = Line<'static>> + 'a {
    let style = user_style(theme);
    prompt.split('\n').enumerate().map(move |(index, row)| {
        let lead = if index == 0 {
            PROMPT_PREFIX
        } else {
            PROMPT_INDENT
        };
        Line::from(Span::styled(format!("{lead}{row}"), style))
    })
}

/// What names `path` in its directory, a directory's with its closing `/`.
fn last_component(path: &str) -> &str {
    let named = path.trim_end_matches('/');
    let name_start = named.rfind('/').map_or(0, |slash| slash + 1);
    if name_start == named.len() {
        path
    } else {
        &path[name_start..]
    }
}

fn user_style(theme: &Theme) -> Style {
    Style::default().bg(theme.user_message)
}
