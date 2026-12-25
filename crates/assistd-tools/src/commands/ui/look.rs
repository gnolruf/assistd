//! What `ui look` shows of a window: a capture cut to its rectangle, in a square image
//! of a fixed size, and the positions in that image which `click` and `scroll` take.

use std::collections::HashMap;
use std::fmt;
use std::io::Cursor;
use std::sync::Arc;
use std::time::Duration;

use assistd_wm::{LayoutPoint, Placement, PointerAction, Rect, Scroll, ScrollDirection, WindowId};
use image::imageops::{self, FilterType};
use image::{ImageError, ImageFormat, Rgb, RgbImage};
use parking_lot::Mutex;

use super::windows::WindowTarget;
use crate::chain::Word;
use crate::command::{CommandError, Hint};
use crate::commands::screenshot::{CaptureError, capture_wayland_rect};
use crate::policy::on_blocking_pool;

/// Each side of the image the model is shown, in pixels, and the end of the positions
/// in it. The model gives a position now in pixels and now in thousandths of a side:
/// in an image of this size the two are one number.
const SIDE: u32 = 1000;

/// What fills the image where the window, being no square, leaves it empty.
const BESIDE_THE_WINDOW: Rgb<u8> = Rgb([128, 128, 128]);

const CAPTURE_TIMEOUT: Duration = Duration::from_secs(5);

/// How far `scroll` turns the wheel when it is given no number.
const DEFAULT_NOTCHES: u32 = 3;

const MAX_NOTCHES: u32 = 30;

/// A position in the image of a window, in pixels from its top left corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ImagePoint {
    x: u32,
    y: u32,
}

impl ImagePoint {
    /// `None` unless both are whole numbers from 0 to 1000.
    pub(super) fn parse(x: &str, y: &str) -> Option<Self> {
        let in_image = |written: &str| written.parse().ok().filter(|position| *position <= SIDE);
        Some(Self {
            x: in_image(x)?,
            y: in_image(y)?,
        })
    }

    /// The pixel of the window at `placement` that this stands for; `None` when it is
    /// in the part of the image the window does not fill.
    pub(super) fn in_layout(self, placement: Placement) -> Option<LayoutPoint> {
        let Rect {
            x,
            y,
            width,
            height,
        } = placement.content;
        let longer = width.max(height);
        Some(LayoutPoint {
            x: x.saturating_add_unsigned(along(self.x, width, longer)?),
            y: y.saturating_add_unsigned(along(self.y, height, longer)?),
            layout: placement.layout,
        })
    }
}

impl fmt::Display for ImagePoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.x, self.y)
    }
}

/// The width and height of a window's content, in the layout's pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ContentSize(u32, u32);

impl ContentSize {
    pub(super) fn of(placement: Placement) -> Self {
        Self(placement.content.width, placement.content.height)
    }

    /// The window's bottom right corner in the image, whose top left corner is the
    /// window's: its longer side is the image's.
    pub(super) fn end_in_image(self) -> ImagePoint {
        let Self(width, height) = self;
        let longer = width.max(height);
        ImagePoint {
            x: end_in_image(width, longer),
            y: end_in_image(height, longer),
        }
    }
}

/// The windows one agent has looked at in one turn, each with the size it had at the
/// last look. Clones share them.
#[derive(Debug, Clone, Default)]
pub(crate) struct LookedWindows(Arc<Mutex<HashMap<WindowId, ContentSize>>>);

impl LookedWindows {
    pub(super) fn looked_at(&self, window: WindowId, size: ContentSize) {
        self.0.lock().insert(window, size);
    }

    /// The size the agent's last look at `window` showed it at; `None` when it has not
    /// looked at the window.
    pub(super) fn size_at_look(&self, window: WindowId) -> Option<ContentSize> {
        self.0.lock().get(&window).copied()
    }
}

/// A subcommand that sends the pointer to a position in a window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PointerOp {
    Click,
    Scroll,
}

impl PointerOp {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Click => "click",
            Self::Scroll => "scroll",
        }
    }

    /// What `args`, the subcommand's own, ask for. `Err` says what is wrong with them.
    pub(super) fn parse(self, args: &[Word]) -> Result<Pointing, String> {
        match (self, args) {
            (Self::Click, [window, x, y]) => Pointing::at(window, x, y, PointerAction::Click),
            (Self::Click, _) => Err("it takes a window and a position".to_owned()),
            (Self::Scroll, [window, x, y, direction, notches @ ..]) => {
                let scroll = scroll(direction, notches)?;
                Pointing::at(window, x, y, PointerAction::Scroll(scroll))
            }
            (Self::Scroll, _) => Err("it takes a window, a position and a direction".to_owned()),
        }
    }
}

/// What `click` or `scroll` was asked to do, and where.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Pointing {
    pub(super) target: WindowTarget,
    pub(super) at: ImagePoint,
    pub(super) action: PointerAction,
}

impl Pointing {
    fn at(window: &Word, x: &Word, y: &Word, action: PointerAction) -> Result<Self, String> {
        let target = window
            .as_str()
            .parse()
            .map_err(|_| format!("'{window}' is not a window id"))?;
        let at = ImagePoint::parse(x.as_str(), y.as_str())
            .ok_or_else(|| format!("'{x} {y}' is not a position from 0 0 to {SIDE} {SIDE}"))?;
        Ok(Self { target, at, action })
    }

    /// What was done once the pointer has acted, as a result line starts.
    pub(super) fn done(&self) -> String {
        let Scroll { direction, notches } = match self.action {
            PointerAction::Click => return "clicked".to_owned(),
            PointerAction::Scroll(scroll) => scroll,
        };
        let direction = match direction {
            ScrollDirection::Up => "up",
            ScrollDirection::Down => "down",
            ScrollDirection::Left => "left",
            ScrollDirection::Right => "right",
        };
        format!("turned the wheel {direction} by {notches}")
    }
}

/// A capture of `content` as a square PNG, the window from its top left corner and
/// its longer side the image's.
pub(super) async fn captured(content: Rect) -> Result<Vec<u8>, CommandError> {
    let png = capture_wayland_rect(content, CAPTURE_TIMEOUT)
        .await
        .map_err(capture_failed)?;
    on_blocking_pool(move || squared_for_model(&png))
        .await
        .map_err(|error| {
            CommandError::failed(
                format_args!("look: the capture is not an image that can be scaled: {error}"),
                Hint::Try,
                "ui look again",
            )
        })
}

/// The turn of the wheel that `direction` and `notches`, none or one word, ask for.
fn scroll(direction: &Word, notches: &[Word]) -> Result<Scroll, String> {
    let direction = match direction.as_str() {
        "up" => ScrollDirection::Up,
        "down" => ScrollDirection::Down,
        "left" => ScrollDirection::Left,
        "right" => ScrollDirection::Right,
        other => return Err(format!("'{other}' is not a direction")),
    };
    let notches = match notches {
        [] => DEFAULT_NOTCHES,
        [written] => written
            .as_str()
            .parse()
            .ok()
            .filter(|notches| (1..=MAX_NOTCHES).contains(notches))
            .ok_or_else(|| {
                format!("'{written}' is not a number of notches from 1 to {MAX_NOTCHES}")
            })?,
        _ => return Err("it takes one number of notches".to_owned()),
    };
    Ok(Scroll { direction, notches })
}

/// Where in the image a side of `length` pixels ends, when the window's longer side is
/// `longer` pixels.
fn end_in_image(length: u32, longer: u32) -> u32 {
    let end = (u64::from(length) * u64::from(SIDE)).div_ceil(u64::from(longer.max(1)));
    u32::try_from(end).unwrap_or(SIDE).min(SIDE)
}

/// How many pixels into a side of `length` pixels the image position `position` lies,
/// when the window's longer side is `longer` pixels; `None` past the side's end.
fn along(position: u32, length: u32, longer: u32) -> Option<u32> {
    if position > end_in_image(length, longer) {
        return None;
    }
    let pixels = u64::from(position) * u64::from(longer) / u64::from(SIDE);
    let last = length.saturating_sub(1);
    Some(u32::try_from(pixels).map_or(last, |pixels| pixels.min(last)))
}

/// `png` scaled so that its longer side is [`SIDE`], at the top left of a square image
/// of that side.
fn squared_for_model(png: &[u8]) -> Result<Vec<u8>, ImageError> {
    let capture = image::load_from_memory_with_format(png, ImageFormat::Png)?;
    let scaled = capture
        .resize(SIDE, SIDE, FilterType::CatmullRom)
        .into_rgb8();
    let mut square = RgbImage::from_pixel(SIDE, SIDE, BESIDE_THE_WINDOW);
    imageops::replace(&mut square, &scaled, 0, 0);
    let mut square_png = Vec::new();
    square.write_to(&mut Cursor::new(&mut square_png), ImageFormat::Png)?;
    Ok(square_png)
}

fn capture_failed(error: CaptureError) -> CommandError {
    let failed = CommandError::from(error);
    let (hint, recovery) = match failed.hint {
        Hint::Install => (Hint::Install, failed.recovery),
        _ => (Hint::Try, "ui look again".to_owned()),
    };
    CommandError {
        what: format!("look: {}", failed.what),
        hint,
        recovery,
        ..failed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_position_in_the_image_is_a_pixel_of_the_window_or_of_none() {
        let placement = Placement {
            content: Rect {
                x: 1282,
                y: 30,
                width: 1276,
                height: 768,
            },
            layout: Rect {
                x: 0,
                y: 0,
                width: 2560,
                height: 800,
            },
        };
        let pixel = |x: &str, y: &str| {
            let at = ImagePoint::parse(x, y)
                .expect("in the image")
                .in_layout(placement)?;
            assert_eq!(at.layout, placement.layout);
            Some((at.x, at.y))
        };

        assert_eq!(pixel("0", "0"), Some((1282, 30)));
        assert_eq!(pixel("500", "500"), Some((1920, 668)));
        assert_eq!(
            ContentSize::of(placement).end_in_image().to_string(),
            "1000 602"
        );
        assert_eq!(
            pixel("1000", "602"),
            Some((2557, 797)),
            "the far corner is the window's last pixel, not its neighbour's first"
        );
        assert_eq!(pixel("500", "603"), None, "below the window");
        for outside in [("1001", "0"), ("-1", "5"), ("12.5", "5"), ("640px", "5")] {
            assert_eq!(ImagePoint::parse(outside.0, outside.1), None, "{outside:?}");
        }
    }
}
