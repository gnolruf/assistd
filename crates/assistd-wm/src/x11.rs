//! Any X11 session: the focus report `xdotool` reads from the active window every window
//! manager publishes, and with the `x11` feature a keyboard and a pointer over XTEST, the
//! process behind a window, and what the server stacks over one.

use std::sync::Arc;

use async_trait::async_trait;

use crate::{
    Abilities, Ability, DisplayServer, FocusReport, FocusedWindowContext, Rect, WindowId, WmResult,
    query,
};

#[cfg(feature = "x11")]
mod keyboard;
#[cfg(feature = "x11")]
mod keys;
#[cfg(feature = "i3")]
mod owners;
#[cfg(feature = "x11")]
mod pointer;
#[cfg(feature = "x11")]
mod server;
#[cfg(feature = "i3")]
mod stacking;

#[cfg(feature = "x11")]
pub(crate) use keyboard::keyboards;
#[cfg(feature = "i3")]
pub(crate) use owners::window_owners;
#[cfg(feature = "x11")]
pub(crate) use pointer::pointers;
#[cfg(feature = "x11")]
pub use server::X11Failure;
#[cfg(feature = "i3")]
pub(crate) use stacking::{Shown, shown};

const XDOTOOL: &str = "xdotool";

/// The `KEY=value` lines `getwindowgeometry --shell` prints, in its order.
const GEOMETRY_KEYS: [&str; 6] = ["WINDOW", "X", "Y", "WIDTH", "HEIGHT", "SCREEN"];

#[derive(Debug)]
struct XdotoolFocus;

#[async_trait]
impl FocusReport for XdotoolFocus {
    async fn focused_context(&self) -> WmResult<Option<FocusedWindowContext>> {
        Ok(active_window().await?.map(|window| window.context))
    }

    async fn keyboard_focus(&self) -> WmResult<Option<FocusedWindowContext>> {
        self.focused_context().await
    }

    async fn focused_rect(&self) -> WmResult<Option<Rect>> {
        Ok(active_window().await?.map(|window| window.rect))
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ActiveWindow {
    context: FocusedWindowContext,
    rect: Rect,
}

pub(crate) fn abilities() -> Abilities {
    let focus: Option<Arc<dyn FocusReport>> =
        query::installed(XDOTOOL, Ability::FocusReport).then(|| Arc::new(XdotoolFocus) as _);
    Abilities {
        focus,
        ..Abilities::bare("this X11 session", Some(DisplayServer::X11))
    }
}

async fn active_window() -> WmResult<Option<ActiveWindow>> {
    let report = query::run(
        XDOTOOL,
        &[
            "getactivewindow",
            "getwindowgeometry",
            "--shell",
            "getwindowclassname",
            "getwindowname",
        ],
    )
    .await?;
    Ok(parse_active_window(&String::from_utf8_lossy(&report)))
}

/// Reads the geometry lines, then the class on one line, then the title.
fn parse_active_window(report: &str) -> Option<ActiveWindow> {
    let mut lines = report.lines();
    let mut geometry = [0_i64; GEOMETRY_KEYS.len()];
    for (key, value) in GEOMETRY_KEYS.iter().zip(&mut geometry) {
        *value = lines
            .next()?
            .strip_prefix(key)?
            .strip_prefix('=')?
            .parse()
            .ok()?;
    }
    let [window, x, y, width, height, _screen] = geometry;
    let class = lines.next().filter(|class| !class.is_empty());
    let title = lines.collect::<Vec<_>>().join(" ");
    Some(ActiveWindow {
        context: FocusedWindowContext {
            id: u64::try_from(window).ok().and_then(WindowId::new),
            class: class.map(str::to_string),
            title: (!title.is_empty()).then_some(title),
            workspace: None,
            pid: None,
        },
        rect: Rect {
            x: i32::try_from(x).ok()?,
            y: i32::try_from(y).ok()?,
            width: u32::try_from(width).ok()?,
            height: u32::try_from(height).ok()?,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_window_is_read_from_the_xdotool_report() {
        let report = "WINDOW=44040195\nX=-1910\nY=40\nWIDTH=1900\nHEIGHT=1020\nSCREEN=0\n\
                      firefox\nIssues - Mozilla Firefox\n";
        assert_eq!(
            parse_active_window(report),
            Some(ActiveWindow {
                context: FocusedWindowContext {
                    id: WindowId::new(44_040_195),
                    class: Some("firefox".into()),
                    title: Some("Issues - Mozilla Firefox".into()),
                    workspace: None,
                    pid: None,
                },
                rect: Rect {
                    x: -1910,
                    y: 40,
                    width: 1900,
                    height: 1020,
                },
            })
        );
        assert_eq!(parse_active_window("44040195\n"), None);
    }
}
