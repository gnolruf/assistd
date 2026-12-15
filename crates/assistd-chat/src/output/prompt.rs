//! A user prompt as the transcript draws it: the images sent with it side by side, a row
//! of chips for the paths and sub-agent it mentions, each image's centered under it, then
//! its text after `> ` on the user-message background.

use ratatui::layout::Size;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui_image::Resize;
use ratatui_image::protocol::StatefulProtocol;
use textwrap::core::display_width;

use crate::chip::{ChipStyles, Chipped, MentionChip, chip_spans, chip_width, mention_chips};
use crate::theme::Theme;

const PROMPT_PREFIX: &str = "> ";
const PROMPT_INDENT: &str = "  ";
/// The most columns and rows an image above a prompt takes.
const IMAGE_MAX_SIZE: Size = Size::new(32, 7);
/// Columns between two attachments on a row.
const ATTACHMENT_GAP: usize = 2;

/// One user prompt.
pub(super) struct Prompt {
    pub text: String,
    /// The images sent with it, drawn above it.
    pub images: Vec<PromptImage>,
}

/// An image sent with a prompt.
pub(crate) struct PromptImage {
    /// The path the prompt mentions it by.
    pub path: String,
    pub protocol: StatefulProtocol,
}

/// Where one of a prompt's images is drawn.
pub(super) struct ImagePlace {
    /// Which of the prompt's images.
    pub image: usize,
    /// Rows below the prompt's first.
    pub row: usize,
    pub column: u16,
    /// The cells the image takes.
    pub size: Size,
}

/// One chip above a prompt, with the image it is drawn under. The narrower of the two is
/// centered on the wider.
struct Attachment {
    label: String,
    /// Which of the prompt's images, and the cells it takes.
    image: Option<(usize, Size)>,
    column: usize,
}

impl Attachment {
    fn width(&self) -> usize {
        chip_width(&self.label).max(self.image_width())
    }

    fn image_width(&self) -> usize {
        self.image.map_or(0, |(_, size)| usize::from(size.width))
    }

    fn chip_column(&self) -> usize {
        self.column + (self.width() - chip_width(&self.label)) / 2
    }

    fn image_column(&self) -> usize {
        self.column + (self.width() - self.image_width()) / 2
    }
}

impl Prompt {
    /// Where each image is drawn when the prompt is `width` columns wide and mentions of
    /// `agents` are chips.
    pub(super) fn image_places(&self, agents: &[String], width: u16) -> Vec<ImagePlace> {
        let chips = mention_chips(&self.text, agents, None);
        let mut places = Vec::new();
        let mut row_start = 0;
        for row in self.attachment_rows(&chips, width) {
            let image_rows = image_rows(&row);
            places.extend(row.iter().filter_map(|attachment| {
                let (image, size) = attachment.image?;
                Some(ImagePlace {
                    image,
                    row: row_start + image_rows - usize::from(size.height),
                    column: u16::try_from(attachment.image_column()).ok()?,
                    size,
                })
            }));
            row_start += image_rows + 1;
        }
        places
    }

    /// One attachment for each thing `chips` mention, those sent as images first, flowed
    /// into rows `width` columns wide.
    fn attachment_rows(&self, chips: &[MentionChip], width: u16) -> Vec<Vec<Attachment>> {
        let mut attachments: Vec<Attachment> = Vec::new();
        for (index, chip) in chips.iter().enumerate() {
            if chips[..index].iter().any(|seen| seen.target == chip.target) {
                continue;
            }
            let image = self
                .images
                .iter()
                .position(|image| image.path == chip.target)
                .map(|image| (image, fitted_size(&self.images[image].protocol, width)));
            attachments.push(Attachment {
                label: chip.label.clone(),
                image,
                column: 0,
            });
        }
        attachments.sort_by_key(|attachment| attachment.image.is_none());
        flowed(attachments, usize::from(width))
    }
}

/// Append `prompt` at `width` columns: a row of its images over a row of chips, one for
/// each path it mentions and each of `agents`, then its text wrapped and filled to `width`.
pub(super) fn render_prompt(
    out: &mut Vec<Line<'static>>,
    prompt: &Prompt,
    agents: &[String],
    width: u16,
    theme: &Theme,
) {
    let chips = mention_chips(&prompt.text, agents, None);
    let chip_styles = ChipStyles::among(Style::default(), theme);
    for row in prompt.attachment_rows(&chips, width) {
        out.extend(std::iter::repeat_n(Line::from(""), image_rows(&row)));
        out.push(chip_row(&row, chip_styles));
    }
    render_text(out, &Chipped::labelled(&prompt.text, &chips), width, theme);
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

/// The cells `image` takes: its own size, scaled down to fit [`IMAGE_MAX_SIZE`] and `width`.
fn fitted_size(image: &StatefulProtocol, width: u16) -> Size {
    let available = Size::new(width.min(IMAGE_MAX_SIZE.width), IMAGE_MAX_SIZE.height);
    image.size_for(Resize::default(), available)
}

/// `attachments` in rows, each given its column, a new row begun by one that does not fit
/// the `width` left on its row.
fn flowed(attachments: Vec<Attachment>, width: usize) -> Vec<Vec<Attachment>> {
    let mut rows: Vec<Vec<Attachment>> = Vec::new();
    let mut next_column = 0;
    for mut attachment in attachments {
        let columns = attachment.width();
        match rows.last_mut() {
            Some(row) if next_column + columns <= width => {
                attachment.column = next_column;
                row.push(attachment);
            }
            _ => {
                next_column = 0;
                rows.push(vec![attachment]);
            }
        }
        next_column += columns + ATTACHMENT_GAP;
    }
    rows
}

/// Rows the tallest image of `row` takes.
fn image_rows(row: &[Attachment]) -> usize {
    row.iter()
        .filter_map(|attachment| attachment.image)
        .map(|(_, size)| usize::from(size.height))
        .max()
        .unwrap_or(0)
}

fn chip_row(row: &[Attachment], styles: ChipStyles) -> Line<'static> {
    let mut spans = Vec::new();
    let mut drawn_to = 0;
    for attachment in row {
        let column = attachment.chip_column();
        spans.push(Span::raw(" ".repeat(column - drawn_to)));
        spans.extend(chip_spans(&attachment.label, styles));
        drawn_to = column + chip_width(&attachment.label);
    }
    Line::from(spans)
}

/// Append `text` after `> `, wrapped to `width` and each row filled to it, the labels that
/// stand for its mentions in bold.
fn render_text(out: &mut Vec<Line<'static>>, text: &Chipped, width: u16, theme: &Theme) {
    let plain = user_style(theme);
    let styles = ChipStyles::among(plain, theme);
    let width = usize::from(width);
    let text_width = width.saturating_sub(display_width(PROMPT_PREFIX)).max(1);
    let mut wrapped_to = 0;
    for (index, row) in textwrap::wrap(&text.text, text_width).iter().enumerate() {
        let start = wrapped_to + text.text[wrapped_to..].find(row.as_ref()).unwrap_or(0);
        wrapped_to = start + row.len();
        let lead = if index == 0 {
            PROMPT_PREFIX
        } else {
            PROMPT_INDENT
        };
        let mut spans = vec![Span::styled(lead, plain)];
        spans.extend(text.row_spans(start..wrapped_to, styles));
        let filled = display_width(lead) + display_width(row);
        spans.push(Span::styled(
            " ".repeat(width.saturating_sub(filled)),
            plain,
        ));
        out.push(Line::from(spans));
    }
}

fn user_style(theme: &Theme) -> Style {
    Style::default().bg(theme.user_message)
}
