//! A pointer over the XTEST extension. It is the server's core pointer, the user's own:
//! a button or a modifier they hold is held for its clicks too.

use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::Mutex;
use tokio::time::{Instant, sleep};
use x11rb::protocol::xkb::{self, ConnectionExt as _};
use x11rb::protocol::xproto::{BUTTON_PRESS_EVENT, BUTTON_RELEASE_EVENT, MOTION_NOTIFY_EVENT};
use x11rb::protocol::xtest::ConnectionExt as _;
use x11rb::wrapper::ConnectionExt as _;

use super::server::{IN_USE_POLL, IN_USE_WAIT, Server, X11Failure, core_modifiers, on_x_thread};
use crate::input::{LayoutPoint, Pointer, PointerAction, Pointers, Scroll, ScrollDirection};
use crate::{WmError, WmResult};

const LEFT_BUTTON: u8 = 1;

/// The wait before each notch of the wheel, in milliseconds, which the server keeps: an
/// app reads notches sent with none between them as fewer.
const NOTCH_PAUSE_MS: u32 = 4;

const PROBE: &str = "ask the X server for its extensions";
const CREATE: &str = "open a pointer on the X server";
const POINT: &str = "move the X server's pointer";

#[derive(Debug)]
struct XtestPointers;

#[async_trait]
impl Pointers for XtestPointers {
    async fn pointer(&self) -> WmResult<Box<dyn Pointer>> {
        let server = on_x_thread(CREATE, Server::with_keyboard_state).await?;
        Ok(Box::new(XtestPointer {
            server: Arc::new(server),
            acting: Mutex::new(()),
        }))
    }
}

#[derive(Debug)]
struct XtestPointer {
    server: Arc<Server>,
    /// Held for the whole of a call, so the moves of two calls never mix.
    acting: Mutex<()>,
}

#[async_trait]
impl Pointer for XtestPointer {
    async fn act(&self, at: LayoutPoint, action: PointerAction) -> WmResult<()> {
        let at = root_position(at)?;
        let _acting = self.acting.lock().await;
        let deadline = Instant::now() + IN_USE_WAIT;
        loop {
            let server = Arc::clone(&self.server);
            match on_x_thread(POINT, move || server.act_if_free(at, action)).await? {
                true => return Ok(()),
                false if Instant::now() >= deadline => return Err(WmError::PointerInUse),
                false => sleep(IN_USE_POLL).await,
            }
        }
    }
}

impl Server {
    /// Whether a click sent now would be the agent's alone: the user holds no button,
    /// which its release would let go of, and no modifier key, which it would be
    /// struck with.
    fn pointer_is_free(&self) -> Result<bool, X11Failure> {
        let state = self
            .connection
            .xkb_get_state(xkb::ID::USE_CORE_KBD.into())?
            .reply()?;
        Ok(u16::from(state.ptr_btn_state) == 0
            && core_modifiers(state.base_mods | state.latched_mods) == 0)
    }

    /// Put the pointer at `at` on the root window and do `action` there, if the pointer
    /// is free. Whether it was. Each press goes out with its release behind it and no
    /// wait between the two, so no button stays down when the call is cut off.
    fn act_if_free(&self, at: (i16, i16), action: PointerAction) -> Result<bool, X11Failure> {
        if !self.pointer_is_free()? {
            return Ok(false);
        }
        let (x, y) = at;
        self.connection
            .xtest_fake_input(MOTION_NOTIFY_EVENT, 0, 0, self.root, x, y, 0)?;
        match action {
            PointerAction::Click => self.press_and_release(LEFT_BUTTON, 0)?,
            PointerAction::Scroll(Scroll { direction, notches }) => {
                for _ in 0..notches {
                    self.press_and_release(wheel_button(direction), NOTCH_PAUSE_MS)?;
                }
            }
        }
        self.connection.sync()?;
        Ok(true)
    }

    /// Press `button` once the server has waited `pause_ms`, and release it at once.
    fn press_and_release(&self, button: u8, pause_ms: u32) -> Result<(), X11Failure> {
        self.connection.xtest_fake_input(
            BUTTON_PRESS_EVENT,
            button,
            pause_ms,
            self.root,
            0,
            0,
            0,
        )?;
        self.connection
            .xtest_fake_input(BUTTON_RELEASE_EVENT, button, 0, self.root, 0, 0, 0)?;
        Ok(())
    }
}

/// What makes pointers, when the X server the environment names takes XTEST input and
/// answers for the buttons and modifiers held on it.
pub(crate) async fn pointers() -> Option<Arc<dyn Pointers>> {
    let probed = on_x_thread(PROBE, || Server::connect()?.takes_test_input());
    match probed.await {
        Ok(true) => Some(Arc::new(XtestPointers)),
        Ok(false) => None,
        Err(error) => {
            tracing::warn!(target: "assistd::wm", "no pointer on the X server: {error}");
            None
        }
    }
}

/// `at` as the X protocol carries a position on the root window, whose origin is the
/// layout's.
fn root_position(at: LayoutPoint) -> WmResult<(i16, i16)> {
    let coordinate = |position: i32| {
        i16::try_from(position).map_err(|_| {
            WmError::Rejected(format!("{},{} is no position on the X screen", at.x, at.y))
        })
    };
    Ok((coordinate(at.x)?, coordinate(at.y)?))
}

/// The button an X server takes one notch of the wheel as.
fn wheel_button(direction: ScrollDirection) -> u8 {
    match direction {
        ScrollDirection::Up => 4,
        ScrollDirection::Down => 5,
        ScrollDirection::Left => 6,
        ScrollDirection::Right => 7,
    }
}
