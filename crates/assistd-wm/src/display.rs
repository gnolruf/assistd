//! The display server a session runs on, read from its environment.

/// The display server a session runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayServer {
    X11,
    Wayland,
}

impl DisplayServer {
    /// The one the process environment names; `None` when it sets neither
    /// `WAYLAND_DISPLAY` nor `DISPLAY`.
    pub(crate) fn detect() -> Option<Self> {
        let session_type = std::env::var("XDG_SESSION_TYPE").ok();
        detect_in(DisplayEnv {
            session_type: session_type.as_deref(),
            wayland_display: std::env::var_os("WAYLAND_DISPLAY").is_some(),
            x_display: std::env::var_os("DISPLAY").is_some(),
        })
    }
}

/// The environment variables a display server advertises itself with.
#[derive(Clone, Copy)]
struct DisplayEnv<'a> {
    session_type: Option<&'a str>,
    wayland_display: bool,
    x_display: bool,
}

/// Trusts `XDG_SESSION_TYPE`, then prefers Wayland when both displays are
/// set: under XWayland a Wayland capture still shows X clients, but not
/// the inverse.
fn detect_in(env: DisplayEnv<'_>) -> Option<DisplayServer> {
    match env.session_type {
        Some("wayland") => return Some(DisplayServer::Wayland),
        Some("x11") => return Some(DisplayServer::X11),
        _ => {}
    }
    match (env.wayland_display, env.x_display) {
        (true, _) => Some(DisplayServer::Wayland),
        (false, true) => Some(DisplayServer::X11),
        (false, false) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_prefers_session_type_then_wayland() {
        let cases = [
            (Some("wayland"), false, false, Some(DisplayServer::Wayland)),
            (Some("x11"), false, false, Some(DisplayServer::X11)),
            (None, false, false, None),
            (Some("tty"), false, false, None),
            (Some("tty"), false, true, Some(DisplayServer::X11)),
            (None, true, true, Some(DisplayServer::Wayland)),
            (None, false, true, Some(DisplayServer::X11)),
        ];
        for (session_type, wayland_display, x_display, expected) in cases {
            assert_eq!(
                detect_in(DisplayEnv {
                    session_type,
                    wayland_display,
                    x_display,
                }),
                expected,
                "session={session_type:?} wayland={wayland_display} x={x_display}"
            );
        }
    }
}
