//! The agent's own seat on Sway: a seat that takes no device by default, a virtual
//! keyboard and pointer bound to it, and the check before every send that no device
//! has changed seat since.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use swayipc_async::{Node, Seat};
use tokio::sync::{Mutex, OwnedSemaphorePermit, Semaphore};
use tokio::time::{Instant, sleep};

use super::{SwayIpc, is_view, sway_id};
use crate::ipc_backend::{IpcBackend, IpcProtocol};
use crate::wayland::{self, VirtualPointer};
use crate::{
    Chord, Keyboard, OwnSeat, Rect, SeatDevices, SeatError, SendCheck, WindowId, WmResult,
};

/// The seat's name in Sway. It stays, empty, until Sway restarts.
const SEAT: &str = "assistd";

const GET_SEATS: &str = "sway GET_SEATS";

const FOCUS_POLL: Duration = Duration::from_millis(20);

/// How long a window has to take the seat's focus once the pointer has moved or clicked.
const FOCUS_SETTLE: Duration = Duration::from_millis(500);

/// The input devices each seat holds, by identifier.
#[derive(Debug, PartialEq, Eq)]
struct Placement(BTreeMap<String, Vec<String>>);

impl Placement {
    fn of(seats: &[Seat]) -> Self {
        let held = seats.iter().map(|seat| {
            let mut devices: Vec<String> = seat
                .devices
                .iter()
                .map(|device| device.identifier.clone())
                .collect();
            devices.sort_unstable();
            (seat.name.clone(), devices)
        });
        Self(held.collect())
    }
}

/// Where the seat's pointer goes to give a window the focus.
#[derive(Debug, PartialEq, Eq)]
struct Aim {
    /// The rectangle that holds every output, in which a pointer is placed.
    layout: Rect,
    /// The middle of the window's content. A pointer that enters there gives the window
    /// the focus where focus follows the pointer, as it does unless the user's config
    /// says otherwise.
    inside: (i32, i32),
    /// A point on the window's left border, where a click focuses the window and
    /// reaches nothing its app shows. `None` when it has no border there, or another
    /// window that is shown lies over the point.
    border: Option<(i32, i32)>,
}

impl Aim {
    fn at(tree: &Node, window: WindowId) -> Result<Self, SeatError> {
        let mut views = Vec::new();
        collect_views(tree, &mut views);
        let target = views
            .iter()
            .copied()
            .find(|view| sway_id(view.id) == Some(window))
            .ok_or(SeatError::NoWindow)?;
        if target.visible != Some(true) {
            return Err(SeatError::Hidden);
        }
        let layout = SwayIpc::rect(tree).ok_or(SeatError::NoWindow)?;
        let (frame, content) = (&target.rect, &target.window_rect);
        let inside = (
            frame.x + content.x + content.width / 2,
            frame.y + content.y + content.height / 2,
        );
        let on_border = (frame.x + content.x / 2, frame.y + frame.height / 2);
        let is_covered = views.iter().any(|view| {
            view.id != target.id && view.visible == Some(true) && holds(view, on_border)
        });
        Ok(Self {
            layout,
            inside,
            border: (content.x > 0 && !is_covered).then_some(on_border),
        })
    }
}

#[derive(Debug)]
pub(super) struct SwaySeat {
    backend: Arc<IpcBackend<SwayIpc>>,
    /// One permit: whoever has the seat's devices holds it.
    holder: Arc<Semaphore>,
    /// Held while the seat is looked for and made, so that it is made once.
    making: Mutex<()>,
}

impl SwaySeat {
    pub(super) fn new(backend: Arc<IpcBackend<SwayIpc>>) -> Self {
        Self {
            backend,
            holder: Arc::new(Semaphore::new(1)),
            making: Mutex::new(()),
        }
    }
}

#[async_trait]
impl OwnSeat for SwaySeat {
    /// The one seat command the daemon ever sends: any later one would have Sway sort
    /// every device again, the virtual ones onto the user's seat.
    async fn make(&self) -> WmResult<()> {
        let _making = self.making.lock().await;
        let seats = seats(&self.backend).await?;
        if seats.iter().any(|seat| seat.name == SEAT) {
            return Ok(());
        }
        let make = format!("seat {SEAT} fallback false");
        self.backend.run_command(None, &make).await
    }

    async fn devices(&self) -> Result<Box<dyn SeatDevices>, SeatError> {
        let held = Arc::clone(&self.holder)
            .try_acquire_owned()
            .map_err(|_| SeatError::InUse)?;
        self.make().await?;
        let (keyboard, pointer) = wayland::seat_devices(SEAT).await?;
        let seats = seats(&self.backend).await?;
        if !holds_only_a_keyboard_and_a_pointer(&seats) {
            return Err(SeatError::DevicesMoved);
        }
        Ok(Box::new(SwayDevices {
            backend: Arc::clone(&self.backend),
            keyboard,
            pointer,
            placement: Placement::of(&seats),
            _held: held,
        }))
    }
}

#[derive(Debug)]
struct SwayDevices {
    backend: Arc<IpcBackend<SwayIpc>>,
    keyboard: Box<dyn Keyboard>,
    pointer: VirtualPointer,
    /// Where every device was once these two were on the seat.
    placement: Placement,
    _held: OwnedSemaphorePermit,
}

impl SwayDevices {
    /// The window that has the seat's focus, read once every device is seen to be
    /// where it was.
    async fn focused(&self) -> Result<Option<WindowId>, SeatError> {
        let seats = seats(&self.backend).await?;
        if Placement::of(&seats) != self.placement {
            return Err(SeatError::DevicesMoved);
        }
        let own = seats.iter().find(|seat| seat.name == SEAT);
        Ok(own.and_then(|seat| sway_id(seat.focus)))
    }

    async fn takes_focus(&self, window: WindowId) -> Result<bool, SeatError> {
        let deadline = Instant::now() + FOCUS_SETTLE;
        loop {
            if self.focused().await? == Some(window) {
                return Ok(true);
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            sleep(FOCUS_POLL).await;
        }
    }
}

#[async_trait]
impl SeatDevices for SwayDevices {
    async fn focus(&self, window: WindowId) -> Result<(), SeatError> {
        let tree = self
            .backend
            .with_conn(SwayIpc::OPS.get_tree, async |conn| conn.get_tree().await)
            .await?;
        let aim = Aim::at(&tree, window)?;
        if self.focused().await? == Some(window) {
            return Ok(());
        }
        self.pointer.move_to(aim.inside, aim.layout)?;
        if self.takes_focus(window).await? {
            return Ok(());
        }
        let border = aim.border.ok_or(SeatError::Unfocused)?;
        self.pointer.move_to(border, aim.layout)?;
        self.pointer.click()?;
        if self.takes_focus(window).await? {
            Ok(())
        } else {
            Err(SeatError::Unfocused)
        }
    }

    async fn type_text(&self, window: WindowId, text: &str) -> Result<(), SeatError> {
        let while_focused = WhileFocused::on(self, window);
        let typed = self.keyboard.type_text(text, &while_focused).await?;
        while_focused.sent(typed, text.chars().count())
    }

    async fn strike(&self, window: WindowId, chord: Chord) -> Result<(), SeatError> {
        let while_focused = WhileFocused::on(self, window);
        if !while_focused.may_send().await {
            return while_focused.sent(0, 1);
        }
        Ok(self.keyboard.strike(chord).await?)
    }
}

/// Lets a key go while every device is where it was and the window has the seat's
/// focus, and keeps why a key did not go.
struct WhileFocused<'a> {
    devices: &'a SwayDevices,
    window: WindowId,
    failure: parking_lot::Mutex<Option<SeatError>>,
}

impl<'a> WhileFocused<'a> {
    fn on(devices: &'a SwayDevices, window: WindowId) -> Self {
        Self {
            devices,
            window,
            failure: parking_lot::Mutex::new(None),
        }
    }

    /// What became of a send of `wanted` keys of which `typed` went.
    fn sent(self, typed: usize, wanted: usize) -> Result<(), SeatError> {
        match self.failure.into_inner() {
            Some(failure) => Err(failure),
            None if typed < wanted => Err(SeatError::LostFocus { typed }),
            None => Ok(()),
        }
    }
}

#[async_trait]
impl SendCheck for WhileFocused<'_> {
    async fn may_send(&self) -> bool {
        match self.devices.focused().await {
            Ok(focused) => focused == Some(self.window),
            Err(failure) => {
                *self.failure.lock() = Some(failure);
                false
            }
        }
    }
}

async fn seats(backend: &IpcBackend<SwayIpc>) -> WmResult<Vec<Seat>> {
    backend
        .with_conn(GET_SEATS, async |conn| conn.get_seats().await)
        .await
}

/// Whether the agent's seat holds one keyboard, one pointer, and nothing else.
fn holds_only_a_keyboard_and_a_pointer(seats: &[Seat]) -> bool {
    seats
        .iter()
        .find(|seat| seat.name == SEAT)
        .is_some_and(|seat| {
            let mut kinds: Vec<&str> = seat
                .devices
                .iter()
                .map(|device| device.input_type.as_str())
                .collect();
            kinds.sort_unstable();
            kinds == ["keyboard", "pointer"]
        })
}

fn collect_views<'a>(node: &'a Node, views: &mut Vec<&'a Node>) {
    if is_view(node) {
        views.push(node);
    }
    for child in SwayIpc::children(node) {
        collect_views(child, views);
    }
}

/// Whether the frame of `view`, borders and all, holds `point`.
fn holds(view: &Node, (x, y): (i32, i32)) -> bool {
    let frame = &view.rect;
    (frame.x..frame.x + frame.width).contains(&x) && (frame.y..frame.y + frame.height).contains(&y)
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::sway::fixture::{node, view};

    const KEYBOARD: (&str, &str) = ("0:0:wlr_virtual_keyboard_v1", "keyboard");
    const POINTER: (&str, &str) = ("0:0:wlr_virtual_pointer_v1", "pointer");
    const MOUSE: (&str, &str) = ("1133:49291:Logitech_Mouse", "pointer");

    fn seat(name: &str, devices: &[(&str, &str)]) -> Seat {
        let devices: Vec<Value> = devices
            .iter()
            .map(|(identifier, kind)| {
                json!({ "identifier": identifier, "name": identifier, "type": kind })
            })
            .collect();
        let seat = json!({ "name": name, "capabilities": 0, "focus": 0, "devices": devices });
        serde_json::from_value(seat).expect("seat fixture deserializes")
    }

    /// A window whose frame is `[x, y, width, height]`, with a border of `border` pixels.
    fn framed(id: i64, [x, y, width, height]: [i32; 4], border: i32, is_shown: bool) -> Value {
        let mut framed = view(id, "app", "window");
        framed["rect"] = json!({ "x": x, "y": y, "width": width, "height": height });
        framed["window_rect"] = json!({
            "x": border,
            "y": border,
            "width": width - 2 * border,
            "height": height - 2 * border,
        });
        framed["visible"] = json!(is_shown);
        framed
    }

    fn tree(views: &[Value]) -> Node {
        let mut root = node(1, "root", "root", &[node(2, "workspace", "1", views)]);
        root["rect"] = json!({ "x": 0, "y": 0, "width": 2560, "height": 800 });
        serde_json::from_value(root).expect("tree fixture deserializes")
    }

    fn id(raw: u64) -> WindowId {
        WindowId::new(raw).expect("test ids are non-zero")
    }

    #[test]
    fn a_device_on_another_seat_than_when_the_agents_were_made_is_seen() {
        let made = [seat("seat0", &[MOUSE]), seat(SEAT, &[POINTER, KEYBOARD])];
        assert!(holds_only_a_keyboard_and_a_pointer(&made));
        let placement = Placement::of(&made);
        let listed_otherwise = [seat(SEAT, &[KEYBOARD, POINTER]), seat("seat0", &[MOUSE])];
        assert_eq!(Placement::of(&listed_otherwise), placement);

        for changed in [
            [seat("seat0", &[MOUSE, KEYBOARD, POINTER]), seat(SEAT, &[])],
            [seat("seat0", &[MOUSE, KEYBOARD]), seat(SEAT, &[POINTER])],
            [
                seat("seat0", &[MOUSE, KEYBOARD]),
                seat(SEAT, &[POINTER, KEYBOARD]),
            ],
            [seat("seat0", &[]), seat(SEAT, &[POINTER, KEYBOARD])],
        ] {
            assert_ne!(Placement::of(&changed), placement, "{changed:?}");
        }
        for not_the_agents_alone in [
            vec![seat("seat0", &[MOUSE, KEYBOARD, POINTER])],
            vec![seat(SEAT, &[KEYBOARD])],
            vec![seat(SEAT, &[KEYBOARD, POINTER, MOUSE])],
        ] {
            assert!(
                !holds_only_a_keyboard_and_a_pointer(&not_the_agents_alone),
                "{not_the_agents_alone:?}"
            );
        }
    }

    #[test]
    fn the_pointer_clicks_only_a_border_that_no_other_shown_window_covers() {
        let on_second_output = [1280, 0, 1280, 800];
        let over_the_border = [1200, 300, 200, 200];
        let aim = |views: &[Value]| Aim::at(&tree(views), id(4));

        let alone = aim(&[framed(4, on_second_output, 2, true)]).expect("a shown window");
        assert_eq!(
            alone,
            Aim {
                layout: Rect {
                    x: 0,
                    y: 0,
                    width: 2560,
                    height: 800
                },
                inside: (1920, 400),
                border: Some((1281, 400)),
            }
        );
        for (views, border) in [
            (vec![framed(4, on_second_output, 0, true)], None),
            (
                vec![
                    framed(4, on_second_output, 2, true),
                    framed(5, over_the_border, 2, true),
                ],
                None,
            ),
            (
                vec![
                    framed(4, on_second_output, 2, true),
                    framed(5, over_the_border, 2, false),
                ],
                Some((1281, 400)),
            ),
        ] {
            let aimed = aim(&views).expect("a shown window");
            assert_eq!((aimed.inside, aimed.border), ((1920, 400), border));
        }
        assert!(matches!(
            aim(&[framed(4, on_second_output, 2, false)]),
            Err(SeatError::Hidden)
        ));
        assert!(matches!(
            aim(&[framed(5, on_second_output, 2, true)]),
            Err(SeatError::NoWindow)
        ));
    }
}
