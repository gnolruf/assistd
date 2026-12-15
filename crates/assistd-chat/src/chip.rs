//! Chips: the outlined labels a prompt shows in place of its mentions of paths and
//! sub-agents.

use std::ops::Range;
use std::path::Path;

use ratatui::style::{Modifier, Style};
use ratatui::text::Span;
use textwrap::core::display_width;

use crate::mention::{is_path, mentions};
use crate::text::char_width;
use crate::theme::Theme;

const CHIP_OPEN: char = '[';
const CHIP_CLOSE: char = ']';
/// Stands for the spaces in a chip's label, so wrapping keeps the chip whole.
const CHIP_SPACE: &str = "\u{a0}";

/// A mention in some text and the chip drawn for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MentionChip {
    /// The bytes of the text the mention is at.
    pub mention: Range<usize>,
    /// What is mentioned: the path, or the sub-agent's name.
    pub target: String,
    /// What the chip shows inside its outline.
    pub label: String,
}

/// The styles a chipped text is drawn in.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChipStyles {
    plain: Style,
    outline: Style,
    label: Style,
}

impl ChipStyles {
    /// Chips outlined in the theme's accent, among text drawn in `plain`.
    pub(crate) fn among(plain: Style, theme: &Theme) -> Self {
        Self {
            plain,
            outline: plain.patch(theme.accent_style()),
            label: plain.add_modifier(Modifier::BOLD),
        }
    }
}

/// Text with chips, or their bare labels, in place of the mentions they stand for.
#[derive(Debug)]
pub(crate) struct Chipped {
    pub text: String,
    /// The bytes of `text` each chip is at, in order.
    chips: Vec<Range<usize>>,
    /// The bytes of the typed text each chip's mention is at.
    mentions: Vec<Range<usize>>,
    /// Whether each chip is drawn with its outline.
    outlined: bool,
}

impl Chipped {
    /// `typed` with the outlined chip of each of `chips`, given in order, in place of its
    /// mention.
    pub(crate) fn outlined<'a>(
        typed: &str,
        chips: impl IntoIterator<Item = &'a MentionChip>,
    ) -> Self {
        Self::new(typed, chips, true)
    }

    /// `typed` with the label of each of `chips`, given in order, in place of its mention.
    pub(crate) fn labelled<'a>(
        typed: &str,
        chips: impl IntoIterator<Item = &'a MentionChip>,
    ) -> Self {
        Self::new(typed, chips, false)
    }

    fn new<'a>(
        typed: &str,
        chips: impl IntoIterator<Item = &'a MentionChip>,
        outlined: bool,
    ) -> Self {
        let mut text = String::with_capacity(typed.len());
        let (mut shown, mut mentions) = (Vec::new(), Vec::new());
        let mut copied = 0;
        for MentionChip { mention, label, .. } in chips {
            text.push_str(&typed[copied..mention.start]);
            let chip_start = text.len();
            text.extend(outlined.then_some(CHIP_OPEN));
            text.push_str(label);
            text.extend(outlined.then_some(CHIP_CLOSE));
            shown.push(chip_start..text.len());
            mentions.push(mention.clone());
            copied = mention.end;
        }
        text.push_str(&typed[copied..]);
        Self {
            text,
            chips: shown,
            mentions,
            outlined,
        }
    }

    /// Where the byte `offset` of the typed text is in `text`. It must not be inside a
    /// mention a chip stands for.
    pub(crate) fn shown_offset(&self, offset: usize) -> usize {
        let (mut typed, mut shown) = (0, 0);
        for (chip, mention) in self.chips.iter().zip(&self.mentions) {
            if offset < mention.end {
                break;
            }
            typed += mention.len();
            shown += chip.len();
        }
        offset - typed + shown
    }

    /// The byte of the typed text that the byte `offset` of `text` stands for: the first of
    /// its mention when `offset` is inside a chip.
    pub(crate) fn typed_offset(&self, offset: usize) -> usize {
        let (mut typed, mut shown) = (0, 0);
        for (chip, mention) in self.chips.iter().zip(&self.mentions) {
            if offset <= chip.start {
                break;
            }
            if offset < chip.end {
                return mention.start;
            }
            typed += mention.len();
            shown += chip.len();
        }
        offset - shown + typed
    }

    /// The bytes `row` of `text` as spans, each chip's outline and label in their styles.
    pub(crate) fn row_spans(&self, row: Range<usize>, styles: ChipStyles) -> Vec<Span<'static>> {
        let outline = if self.outlined {
            (CHIP_OPEN.len_utf8(), CHIP_CLOSE.len_utf8())
        } else {
            (0, 0)
        };
        let mut spans = Vec::new();
        let mut push = |bytes: Range<usize>, style: Style| {
            if !bytes.is_empty() {
                spans.push(Span::styled(self.text[bytes].to_owned(), style));
            }
        };
        let mut drawn = row.start;
        for chip in &self.chips {
            let (start, end) = (chip.start.max(drawn), chip.end.min(row.end));
            if start >= end {
                continue;
            }
            let label_start = (chip.start + outline.0).max(start);
            let label_end = (chip.end - outline.1).min(end);
            push(drawn..start, styles.plain);
            push(start..label_start, styles.outline);
            push(label_start..label_end, styles.label);
            push(label_end..end, styles.outline);
            drawn = end;
        }
        push(drawn..row.end, styles.plain);
        spans
    }
}

/// The chip for each mention in `text` of a path, labelled with the path's last component,
/// and of one of `agents`, labelled `@name`. With a `working_dir`, a mention that is
/// neither is a path when something exists at it there.
pub(crate) fn mention_chips(
    text: &str,
    agents: &[String],
    working_dir: Option<&Path>,
) -> Vec<MentionChip> {
    mentions(text)
        .into_iter()
        .filter_map(|mention| {
            let target = mention.target;
            let label = if is_path(target) {
                last_component(target).to_owned()
            } else if agents.iter().any(|agent| agent == target) {
                format!("@{target}")
            } else if working_dir.is_some_and(|dir| !target.is_empty() && dir.join(target).exists())
            {
                last_component(target).to_owned()
            } else {
                return None;
            };
            Some(MentionChip {
                mention: mention.start..mention.end,
                target: target.to_owned(),
                label: label.replace(' ', CHIP_SPACE),
            })
        })
        .collect()
}

/// `label` as a chip on its own: its outline either side of it.
pub(crate) fn chip_spans(label: &str, styles: ChipStyles) -> [Span<'static>; 3] {
    [
        Span::styled(CHIP_OPEN.to_string(), styles.outline),
        Span::styled(label.to_owned(), styles.label),
        Span::styled(CHIP_CLOSE.to_string(), styles.outline),
    ]
}

/// Columns the chip of `label` takes.
pub(crate) fn chip_width(label: &str) -> usize {
    display_width(label) + char_width(CHIP_OPEN) + char_width(CHIP_CLOSE)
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
