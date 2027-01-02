//! A virtual pointer on a seat of the compositor, alone or beside a virtual keyboard.

use std::time::{Duration, Instant};

use async_trait::async_trait;
#[cfg(feature = "sway")]
use tokio::sync::Mutex;
use wayland_client::protocol::wl_pointer::{Axis, AxisSource, ButtonState};
use wayland_client::{Connection, delegate_noop};
use wayland_protocols_wlr::virtual_pointer::v1::client::zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1;
use wayland_protocols_wlr::virtual_pointer::v1::client::zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1;

#[cfg(feature = "sway")]
use crate::input::Keyboard;
use crate::input::{LayoutPoint, Pointer, PointerAction, Scroll, ScrollDirection};
use crate::{Rect, WmError, WmResult};

#[cfg(feature = "sway")]
use super::VirtualKeyboard;
use super::{SeatSetup, SeenSeat, Session, WaylandFailure, flush, on_setup_thread};

/// The evdev code of the left pointer button.
const LEFT_BUTTON: u32 = 0x110;

/// What one notch of a wheel is in a pointer's axis units.
const NOTCH_LENGTH: f64 = 15.0;

/// How long the pointer rests where it was moved before it acts, so that the client
/// under it has seen it enter.
const SETTLE: Duration = Duration::from_millis(20);

/// How long a click holds the button, for a client that reads the button's state once
/// a frame and not its events.
const HOLD: Duration = Duration::from_millis(40);

/// The wait after each notch, so that a slow client is never sent more than it reads.
const NOTCH_PAUSE: Duration = Duration::from_millis(4);

const CREATE: &str = "create a virtual pointer";
#[cfg(feature = "sway")]
const CREATE_ON_SEAT: &str = "create a virtual keyboard and pointer";
const POINT: &str = "move the virtual pointer";

delegate_noop!(SeatSetup: ZwlrVirtualPointerManagerV1);
delegate_noop!(SeatSetup: ZwlrVirtualPointerV1);

/// A virtual pointer on a seat, placed by positions in the compositor's layout.
/// Dropping it removes it from the seat.
#[derive(Debug)]
pub(crate) struct VirtualPointer {
    connection: Connection,
    pointer: ZwlrVirtualPointerV1,
    created: Instant,
}

impl VirtualPointer {
    /// Put the pointer at `(x, y)` in `layout`, the rectangle that holds every output.
    pub(crate) fn move_to(&self, (x, y): (i32, i32), layout: Rect) -> WmResult<()> {
        let across = u32::try_from(x.saturating_sub(layout.x)).unwrap_or(0);
        let down = u32::try_from(y.saturating_sub(layout.y)).unwrap_or(0);
        self.pointer
            .motion_absolute(self.time(), across, down, layout.width, layout.height);
        self.pointer.frame();
        self.flushed()
    }

    /// Press and release the left button where the pointer is.
    #[cfg(feature = "sway")]
    pub(crate) fn click(&self) -> WmResult<()> {
        HeldButton::press(self)?.release()
    }

    fn send_button(&self, state: ButtonState) -> WmResult<()> {
        self.pointer.button(self.time(), LEFT_BUTTON, state);
        self.pointer.frame();
        self.flushed()
    }

    fn turn_wheel(&self, direction: ScrollDirection) -> WmResult<()> {
        let (axis, steps) = match direction {
            ScrollDirection::Up => (Axis::VerticalScroll, -1),
            ScrollDirection::Down => (Axis::VerticalScroll, 1),
            ScrollDirection::Left => (Axis::HorizontalScroll, -1),
            ScrollDirection::Right => (Axis::HorizontalScroll, 1),
        };
        self.pointer.axis_source(AxisSource::Wheel);
        self.pointer
            .axis_discrete(self.time(), axis, NOTCH_LENGTH * f64::from(steps), steps);
        self.pointer.frame();
        self.flushed()
    }

    fn time(&self) -> u32 {
        u32::try_from(self.created.elapsed().as_millis()).unwrap_or(u32::MAX)
    }

    fn flushed(&self) -> WmResult<()> {
        flush(&self.connection).map_err(|failure| WmError::ipc(POINT, failure))
    }
}

#[async_trait]
impl Pointer for VirtualPointer {
    async fn act(&self, at: LayoutPoint, action: PointerAction) -> WmResult<()> {
        self.move_to((at.x, at.y), at.layout)?;
        tokio::time::sleep(SETTLE).await;
        match action {
            PointerAction::Click => {
                let button = HeldButton::press(self)?;
                tokio::time::sleep(HOLD).await;
                button.release()
            }
            PointerAction::Scroll(Scroll { direction, notches }) => {
                for _ in 0..notches {
                    self.turn_wheel(direction)?;
                    tokio::time::sleep(NOTCH_PAUSE).await;
                }
                Ok(())
            }
        }
    }
}

impl Drop for VirtualPointer {
    fn drop(&mut self) {
        self.pointer.destroy();
        if let Err(error) = flush(&self.connection) {
            tracing::debug!(target: "assistd::wm", "virtual pointer not destroyed: {error}");
        }
    }
}

/// The left button held down. Dropping it lets go of the button, so a click cut off
/// while it holds still ends.
#[derive(Debug)]
struct HeldButton<'pointer> {
    pointer: &'pointer VirtualPointer,
    released: bool,
}

impl<'pointer> HeldButton<'pointer> {
    fn press(pointer: &'pointer VirtualPointer) -> WmResult<Self> {
        let held = Self {
            pointer,
            released: false,
        };
        pointer.send_button(ButtonState::Pressed)?;
        Ok(held)
    }

    fn release(mut self) -> WmResult<()> {
        self.released = true;
        self.pointer.send_button(ButtonState::Released)
    }
}

impl Drop for HeldButton<'_> {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        if let Err(error) = self.pointer.send_button(ButtonState::Released) {
            tracing::debug!(target: "assistd::wm", "pointer button not released: {error}");
        }
    }
}

/// A pointer on the seat the compositor lists first, which is the user's.
pub(super) async fn on_user_seat() -> WmResult<VirtualPointer> {
    on_setup_thread(CREATE, || {
        let mut session = Session::open()?;
        let seat = session.seat(None)?;
        pointer(&mut session, &seat)
    })
    .await
}

/// A keyboard and a pointer on the seat the compositor names `seat`.
#[cfg(feature = "sway")]
pub(crate) async fn seat_devices(
    seat: &'static str,
) -> WmResult<(Box<dyn Keyboard>, VirtualPointer)> {
    let (device, pointer) = on_setup_thread(CREATE_ON_SEAT, move || {
        let mut session = Session::open()?;
        let seat = session.seat(Some(seat))?;
        Ok((session.keyboard(&seat)?, pointer(&mut session, &seat)?))
    })
    .await?;
    let keyboard = VirtualKeyboard {
        device: Mutex::new(device),
    };
    Ok((Box::new(keyboard), pointer))
}

fn pointer(session: &mut Session, on: &SeenSeat) -> Result<VirtualPointer, WaylandFailure> {
    let handle = session.queue.handle();
    let manager: ZwlrVirtualPointerManagerV1 = session.globals.bind(&handle, 1..=2, ())?;
    let pointer = manager.create_virtual_pointer(Some(&on.seat), &handle, ());
    session.queue.roundtrip(&mut session.setup)?;
    Ok(VirtualPointer {
        connection: session.connection.clone(),
        pointer,
        created: Instant::now(),
    })
}
