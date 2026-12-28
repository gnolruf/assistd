//! How a window shows on the X server: whether it is mapped, and what lies over it in
//! the server's stacking order, which holds the menus and notifications that a window
//! manager's tree does not.

use x11rb::connection::Connection;
use x11rb::cookie::Cookie;
use x11rb::errors::ReplyError;
use x11rb::protocol::xproto::{ConnectionExt as _, MapState, Window};
use x11rb::rust_connection::RustConnection;
use x11rb::x11_utils::TryParse;

use super::server::{Server, X11Failure, on_x_thread};
use crate::{Rect, WmResult};

const STACKING: &str = "ask the X server what lies over a window";

/// How the X server shows a window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shown {
    /// No window of another program is over any part of it.
    Whole,
    /// It is not mapped, or a window it is inside is not.
    Unmapped,
    /// A window of another program is over part of it: the one of the windows asked
    /// about that it holds, or `None` when it holds none, as a menu or a notification.
    Under(Option<Window>),
}

/// A child of the root window.
#[derive(Debug, Clone, Copy)]
struct TopLevel {
    window: Window,
    /// Where it is on the root window, border and all.
    frame: Rect,
    is_viewable: bool,
}

impl Server {
    fn shown(&self, window: Window, content: Rect, listed: &[Window]) -> Result<Shown, X11Failure> {
        let attributes = answered(self.connection.get_window_attributes(window)?)?;
        if attributes.is_none_or(|attributes| attributes.map_state != MapState::VIEWABLE) {
            return Ok(Shown::Unmapped);
        }
        let Some(above) = self.stacked_above(window)? else {
            return Ok(Shown::Unmapped);
        };
        let client_bits = !self.connection.setup().resource_id_mask;
        let is_own = |other: Window| other & client_bits == window & client_bits;
        let Some(over) = first_over(&above, content, is_own) else {
            return Ok(Shown::Whole);
        };
        let held =
            answered(self.connection.query_tree(over)?)?.map_or_default(|tree| tree.children);
        let is_listed = |inside: &&Window| listed.contains(inside);
        Ok(Shown::Under(
            std::iter::once(&over).chain(&held).find(is_listed).copied(),
        ))
    }

    /// The children of the root window that the server stacks over the one `window` is
    /// inside, bottom to top; `None` when `window` is inside none.
    fn stacked_above(&self, window: Window) -> Result<Option<Vec<TopLevel>>, X11Failure> {
        let Some(own) = self.top_level_of(window)? else {
            return Ok(None);
        };
        let stack = self.connection.query_tree(self.root)?.reply()?.children;
        let Some(own_position) = stack.iter().position(|child| *child == own) else {
            return Ok(None);
        };
        let asked: Vec<_> = stack[own_position + 1..]
            .iter()
            .map(|above| {
                let attributes = self.connection.get_window_attributes(*above)?;
                Ok((*above, attributes, self.connection.get_geometry(*above)?))
            })
            .collect::<Result<_, X11Failure>>()?;
        let mut above = Vec::with_capacity(asked.len());
        for (window, attributes, geometry) in asked {
            let (Some(attributes), Some(geometry)) = (answered(attributes)?, answered(geometry)?)
            else {
                continue;
            };
            let border = 2 * u32::from(geometry.border_width);
            above.push(TopLevel {
                window,
                frame: Rect {
                    x: geometry.x.into(),
                    y: geometry.y.into(),
                    width: u32::from(geometry.width) + border,
                    height: u32::from(geometry.height) + border,
                },
                is_viewable: attributes.map_state == MapState::VIEWABLE,
            });
        }
        Ok(Some(above))
    }

    /// The child of the root window that `window` is or is inside; `None` for a window
    /// that is gone.
    fn top_level_of(&self, window: Window) -> Result<Option<Window>, X11Failure> {
        let mut inside = window;
        loop {
            match answered(self.connection.query_tree(inside)?)? {
                Some(tree) if tree.parent == self.root => return Ok(Some(inside)),
                Some(tree) if tree.parent != x11rb::NONE => inside = tree.parent,
                _ => return Ok(None),
            }
        }
    }
}

/// How the X server the environment names shows `window`, whose content is at `content`
/// on the root window. A window over it is named by the one of `listed` it holds.
pub(crate) async fn shown(window: Window, content: Rect, listed: Vec<Window>) -> WmResult<Shown> {
    on_x_thread(STACKING, move || {
        Server::connect()?.shown(window, content, &listed)
    })
    .await
}

/// The first of `above` that shows over some of `content` and is not the program's own:
/// a menu the program opened is part of what it shows, and any other window is not.
fn first_over(
    above: &[TopLevel],
    content: Rect,
    is_own: impl Fn(Window) -> bool,
) -> Option<Window> {
    above
        .iter()
        .find(|other| other.is_viewable && overlap(other.frame, content) && !is_own(other.window))
        .map(|other| other.window)
}

fn overlap(one: Rect, other: Rect) -> bool {
    let end = |from: i32, length: u32| i64::from(from) + i64::from(length);
    i64::from(one.x) < end(other.x, other.width)
        && i64::from(other.x) < end(one.x, one.width)
        && i64::from(one.y) < end(other.y, other.height)
        && i64::from(other.y) < end(one.y, one.height)
}

/// The server's answer, or `None` when it answered with an error, as it does for a
/// window that has gone since it was named.
fn answered<R: TryParse>(asked: Cookie<'_, RustConnection, R>) -> Result<Option<R>, X11Failure> {
    match asked.reply() {
        Ok(answer) => Ok(Some(answer)),
        Err(ReplyError::X11Error(_)) => Ok(None),
        Err(ReplyError::ConnectionError(error)) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const APP: Window = 0x0060_0000;
    const WINDOW_MANAGER: Window = 0x0020_0000;
    const OTHER_APP: Window = 0x00e0_0000;

    fn top_level(window: Window, [x, y, width, height]: [i32; 4], is_viewable: bool) -> TopLevel {
        TopLevel {
            window,
            frame: Rect {
                x,
                y,
                width: width.unsigned_abs(),
                height: height.unsigned_abs(),
            },
            is_viewable,
        }
    }

    #[test]
    fn only_a_shown_window_of_another_program_over_the_content_covers_it() {
        let content = Rect {
            x: 2,
            y: 2,
            width: 636,
            height: 796,
        };
        let is_own = |window: Window| window & 0xffe0_0000 == APP;
        let over = |above: &[TopLevel]| first_over(above, content, is_own);
        let inside = [100, 100, 200, 200];

        let beside = top_level(WINDOW_MANAGER + 1, [640, 0, 640, 800], true);
        let unmapped = top_level(WINDOW_MANAGER + 2, inside, false);
        let own_menu = top_level(APP + 0xdd, inside, true);
        assert_eq!(over(&[beside, unmapped, own_menu]), None);

        let touching_corner = top_level(OTHER_APP + 1, [637, 797, 50, 50], true);
        assert_eq!(over(&[beside, touching_corner]), Some(OTHER_APP + 1));
        let past_corner = top_level(OTHER_APP + 1, [638, 798, 50, 50], true);
        assert_eq!(over(&[past_corner]), None);

        let front_tab = top_level(WINDOW_MANAGER + 3, [0, 0, 640, 800], true);
        let notification = top_level(OTHER_APP + 2, [400, 0, 300, 60], true);
        assert_eq!(over(&[own_menu, front_tab]), Some(WINDOW_MANAGER + 3));
        assert_eq!(over(&[notification]), Some(OTHER_APP + 2));
    }
}
