//! A virtual pointer beside the virtual keyboard, both on a seat the compositor names.

use std::time::Instant;

use tokio::sync::Mutex;
use wayland_client::protocol::wl_pointer::ButtonState;
use wayland_client::{Connection, delegate_noop};
use wayland_protocols_wlr::virtual_pointer::v1::client::zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1;
use wayland_protocols_wlr::virtual_pointer::v1::client::zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1;

use crate::input::Keyboard;
use crate::{Rect, WmError, WmResult};

use super::{
    SeatSetup, SeenSeat, Session, VirtualKeyboard, WaylandFailure, flush, on_setup_thread,
};

/// The evdev code of the left pointer button.
const LEFT_BUTTON: u32 = 0x110;

const CREATE_ON_SEAT: &str = "create a virtual keyboard and pointer";
const POINT: &str = "move the virtual pointer";

delegate_noop!(SeatSetup: ZwlrVirtualPointerManagerV1);
delegate_noop!(SeatSetup: ZwlrVirtualPointerV1);

/// A virtual pointer on the agent's seat, placed by positions in the compositor's
/// layout. Dropping it removes it from the seat.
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
    pub(crate) fn click(&self) -> WmResult<()> {
        for state in [ButtonState::Pressed, ButtonState::Released] {
            self.pointer.button(self.time(), LEFT_BUTTON, state);
            self.pointer.frame();
        }
        self.flushed()
    }

    fn time(&self) -> u32 {
        u32::try_from(self.created.elapsed().as_millis()).unwrap_or(u32::MAX)
    }

    fn flushed(&self) -> WmResult<()> {
        flush(&self.connection).map_err(|failure| WmError::ipc(POINT, failure))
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

/// A keyboard and a pointer on the seat the compositor names `seat`.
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
