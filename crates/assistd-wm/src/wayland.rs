//! A Wayland client that puts a virtual keyboard and a virtual pointer on a seat of a
//! compositor that advertises both protocols.

use std::fs::File;
use std::io::{self, Write};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::fs::FileExt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use rustix::fs::{MemfdFlags, memfd_create};
use tokio::sync::Mutex;
use wayland_client::backend::WaylandError;
use wayland_client::globals::{
    BindError, GlobalError, GlobalList, GlobalListContents, registry_queue_init,
};
use wayland_client::protocol::wl_keyboard::{self, KeyState, KeymapFormat, WlKeyboard};
use wayland_client::protocol::wl_registry::{self, WlRegistry};
use wayland_client::protocol::wl_seat::{self, Capability, WlSeat};
use wayland_client::{
    ConnectError, Connection, Dispatch, DispatchError, EventQueue, Proxy, QueueHandle, WEnum,
    delegate_noop,
};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1;
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1;
use wayland_protocols_wlr::virtual_pointer::v1::client::zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1;

use crate::input::{Chord, InputError, Keyboard, Keyboards, Pointer, Pointers, SendCheck};
use crate::keysym::{key_keysym, text_keysyms};
use crate::{WM_IPC_TIMEOUT, WmError, WmResult};

mod keymap;
mod pointer;

use keymap::{Layout, Stroke};
#[cfg(feature = "sway")]
pub(crate) use pointer::{VirtualPointer, seat_devices};

/// The `wl_seat` versions bound: from the first whose keyboard can be released.
const SEAT_VERSIONS: std::ops::RangeInclusive<u32> = 3..=5;

/// The wait after each key, so that a slow client is never sent more than it reads.
const KEY_PAUSE: Duration = Duration::from_millis(4);

const PROBE: &str = "read the Wayland registry";
const CREATE: &str = "create a virtual keyboard";
const SEND: &str = "send keys to the compositor";

/// Why the Wayland connection of a virtual keyboard failed.
#[derive(thiserror::Error, Debug)]
pub enum WaylandFailure {
    #[error(transparent)]
    Connect(#[from] ConnectError),
    #[error(transparent)]
    Globals(#[from] GlobalError),
    #[error(transparent)]
    Bind(#[from] BindError),
    #[error(transparent)]
    Dispatch(#[from] DispatchError),
    #[error(transparent)]
    Connection(#[from] WaylandError),
    #[error("keymap file: {0}")]
    KeymapFile(#[from] io::Error),
    #[error("the seat's keymap does not compile, and neither does the default layout")]
    NoKeymap,
    #[error("the compositor advertises no such seat")]
    NoSeat,
    #[error("the setup thread stopped")]
    SetupStopped,
}

/// One `wl_seat`, as the compositor described it.
#[derive(Debug, Clone)]
struct SeenSeat {
    seat: WlSeat,
    name: Option<String>,
    has_keyboard: bool,
}

#[derive(Debug, Default)]
struct SeatSetup {
    /// Every seat the compositor advertises, in its order.
    seats: Vec<SeenSeat>,
    /// The keymap of the keyboard last asked for; `None` until it is sent, and when it
    /// could not be read.
    keymap: Option<String>,
}

impl Dispatch<WlRegistry, GlobalListContents> for SeatSetup {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlSeat, ()> for SeatSetup {
    fn event(
        setup: &mut Self,
        seat: &WlSeat,
        event: wl_seat::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some(seen) = setup.seats.iter_mut().find(|seen| seen.seat == *seat) else {
            return;
        };
        match event {
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(capabilities),
            } => seen.has_keyboard = capabilities.contains(Capability::Keyboard),
            wl_seat::Event::Name { name } => seen.name = Some(name),
            _ => {}
        }
    }
}

impl Dispatch<WlKeyboard, ()> for SeatSetup {
    fn event(
        setup: &mut Self,
        _: &WlKeyboard,
        event: wl_keyboard::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_keyboard::Event::Keymap {
            format: WEnum::Value(KeymapFormat::XkbV1),
            fd,
            size,
        } = event
        {
            setup.keymap = read_keymap(fd, size)
                .inspect_err(|error| {
                    tracing::debug!(target: "assistd::wm", "seat keymap not read: {error}");
                })
                .ok();
        }
    }
}

delegate_noop!(SeatSetup: ZwpVirtualKeyboardManagerV1);
delegate_noop!(SeatSetup: ZwpVirtualKeyboardV1);

/// A connection on which every seat the compositor advertises is bound and described.
struct Session {
    connection: Connection,
    globals: GlobalList,
    queue: EventQueue<SeatSetup>,
    setup: SeatSetup,
}

impl Session {
    fn open() -> Result<Self, WaylandFailure> {
        let connection = Connection::connect_to_env()?;
        let (globals, mut queue) = registry_queue_init::<SeatSetup>(&connection)?;
        let handle = queue.handle();
        let seats = globals
            .contents()
            .clone_list()
            .into_iter()
            .filter(|global| {
                global.interface == WlSeat::interface().name
                    && global.version >= *SEAT_VERSIONS.start()
            })
            .map(|global| SeenSeat {
                seat: globals.registry().bind(
                    global.name,
                    global.version.min(*SEAT_VERSIONS.end()),
                    &handle,
                    (),
                ),
                name: None,
                has_keyboard: false,
            })
            .collect();
        let mut setup = SeatSetup {
            seats,
            keymap: None,
        };
        queue.roundtrip(&mut setup)?;
        Ok(Self {
            connection,
            globals,
            queue,
            setup,
        })
    }

    /// The seat the compositor names `name`, or with `None` the first it lists, which
    /// is the user's.
    fn seat(&self, name: Option<&str>) -> Result<SeenSeat, WaylandFailure> {
        let mut seats = self.setup.seats.iter();
        let seat = match name {
            Some(name) => seats.find(|seen| seen.name.as_deref() == Some(name)),
            None => seats.next(),
        };
        seat.cloned().ok_or(WaylandFailure::NoSeat)
    }

    /// A virtual keyboard on `on`, in the layout of the keyboard the seat has, or in
    /// the default layout where it has none.
    fn keyboard(&mut self, on: &SeenSeat) -> Result<Device, WaylandFailure> {
        let handle = self.queue.handle();
        let manager: ZwpVirtualKeyboardManagerV1 = self.globals.bind(&handle, 1..=1, ())?;
        if on.has_keyboard {
            let seat_keyboard = on.seat.get_keyboard(&handle, ());
            self.queue.roundtrip(&mut self.setup)?;
            seat_keyboard.release();
        }
        let (seat_keymap, layout) = seat_layout(self.setup.keymap.take())?;
        let mut device = Device {
            keyboard: manager.create_virtual_keyboard(&on.seat, &handle, ()),
            connection: self.connection.clone(),
            seat_keymap,
            layout,
            private_keysyms: Vec::new(),
            seat_keymap_loaded: false,
            created: Instant::now(),
        };
        device.load_seat_keymap()?;
        self.queue.roundtrip(&mut self.setup)?;
        Ok(device)
    }
}

#[derive(Debug)]
struct VirtualDevices;

#[async_trait]
impl Keyboards for VirtualDevices {
    async fn keyboard(&self) -> WmResult<Box<dyn Keyboard>> {
        let device = on_setup_thread(CREATE, Device::on_user_seat).await?;
        Ok(Box::new(VirtualKeyboard {
            device: Mutex::new(device),
        }))
    }
}

#[async_trait]
impl Pointers for VirtualDevices {
    async fn pointer(&self) -> WmResult<Box<dyn Pointer>> {
        Ok(Box::new(pointer::on_user_seat().await?))
    }
}

/// A virtual keyboard and the connection it lives on. Dropping it removes the keyboard
/// from its seat, which releases whatever it held.
#[derive(Debug)]
struct Device {
    connection: Connection,
    keyboard: ZwpVirtualKeyboardV1,
    /// The keymap of the seat's own keyboard, which this one types in.
    seat_keymap: String,
    layout: Layout,
    /// The keysyms of the last private keymap given to the keyboard; none before the first.
    private_keysyms: Vec<u32>,
    /// Which of the two the compositor holds for the keyboard now.
    seat_keymap_loaded: bool,
    created: Instant,
}

impl Device {
    fn on_user_seat() -> Result<Self, WaylandFailure> {
        let mut session = Session::open()?;
        let seat = session.seat(None)?;
        session.keyboard(&seat)
    }

    fn load_seat_keymap(&mut self) -> Result<(), WaylandFailure> {
        if !self.seat_keymap_loaded {
            self.load(&self.seat_keymap)?;
            self.seat_keymap_loaded = true;
        }
        Ok(())
    }

    fn load_private_keymap(&mut self, keysyms: Vec<u32>) -> Result<(), WaylandFailure> {
        if self.seat_keymap_loaded || self.private_keysyms != keysyms {
            self.load(&keymap::private_keymap(&keysyms))?;
            self.private_keysyms = keysyms;
            self.seat_keymap_loaded = false;
        }
        Ok(())
    }

    /// The key presses that type `keysyms` in the seat's layout. `None` when it lacks one
    /// of them, and while a private keymap is loaded, which typing then stays with: a
    /// client reads every keymap the keyboard is given.
    fn seat_strokes(&self, keysyms: &[u32]) -> Option<Vec<Stroke>> {
        if !self.seat_keymap_loaded {
            return None;
        }
        keysyms
            .iter()
            .map(|keysym| self.layout.stroke(*keysym))
            .collect()
    }

    /// Give the keyboard `keymap`, which the compositor reads as a C string from a file.
    fn load(&self, keymap: &str) -> Result<(), WaylandFailure> {
        let memory =
            memfd_create("assistd-keymap", MemfdFlags::CLOEXEC).map_err(io::Error::from)?;
        let mut file = File::from(memory);
        file.write_all(keymap.as_bytes())?;
        file.write_all(&[0])?;
        let size = u32::try_from(keymap.len() + 1).map_err(io::Error::other)?;
        self.keyboard
            .keymap(KeymapFormat::XkbV1.into(), file.as_fd(), size);
        self.flush()
    }

    /// Press and release the key of `stroke` with its modifiers held, which are let go
    /// again in the same write.
    fn strike(&self, stroke: Stroke) -> Result<(), WaylandFailure> {
        let time = u32::try_from(self.created.elapsed().as_millis()).unwrap_or(u32::MAX);
        let shifted = stroke.modifiers != 0 || stroke.layout != 0;
        if shifted {
            self.keyboard
                .modifiers(stroke.modifiers, 0, 0, stroke.layout);
        }
        self.keyboard
            .key(time, stroke.key, KeyState::Pressed.into());
        self.keyboard
            .key(time, stroke.key, KeyState::Released.into());
        if shifted {
            self.keyboard.modifiers(0, 0, 0, 0);
        }
        self.flush()
    }

    /// Strike `strokes` in turn until `check` says no, and return how many were struck.
    async fn strike_while(
        &self,
        strokes: &[Stroke],
        check: &dyn SendCheck,
    ) -> Result<usize, WaylandFailure> {
        for (struck, stroke) in strokes.iter().enumerate() {
            if !check.may_send().await {
                return Ok(struck);
            }
            self.strike(*stroke)?;
            tokio::time::sleep(KEY_PAUSE).await;
        }
        Ok(strokes.len())
    }

    fn flush(&self) -> Result<(), WaylandFailure> {
        flush(&self.connection)
    }

    /// The key press for `chord` in the seat's layout: the chord's own modifiers with
    /// those its key needs.
    fn chord_stroke(&self, chord: Chord) -> Option<Stroke> {
        let held = [
            (chord.ctrl, self.layout.ctrl),
            (chord.alt, self.layout.alt),
            (chord.shift, self.layout.shift),
        ];
        let stroke = self.layout.stroke(key_keysym(chord.key))?;
        Some(Stroke {
            modifiers: held
                .into_iter()
                .filter(|(is_held, _)| *is_held)
                .fold(stroke.modifiers, |modifiers, (_, mask)| modifiers | mask),
            ..stroke
        })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        self.keyboard.destroy();
        if let Err(error) = self.flush() {
            tracing::debug!(target: "assistd::wm", "virtual keyboard not destroyed: {error}");
        }
    }
}

#[derive(Debug)]
struct VirtualKeyboard {
    /// Held for the whole of a call, so the keys of two calls never mix.
    device: Mutex<Device>,
}

#[async_trait]
impl Keyboard for VirtualKeyboard {
    async fn type_text(&self, text: &str, check: &dyn SendCheck) -> Result<usize, InputError> {
        let keysyms = text_keysyms(text).map_err(InputError::Untypable)?;
        let mut device = self.device.lock().await;
        let typed = match device.seat_strokes(&keysyms) {
            Some(strokes) => device.strike_while(&strokes, check).await,
            None => type_in_private_keymaps(&mut device, &keysyms, check).await,
        };
        Ok(typed.map_err(|failure| WmError::ipc(SEND, failure))?)
    }

    async fn strike(&self, chord: Chord) -> Result<(), InputError> {
        let mut device = self.device.lock().await;
        let stroke = device.chord_stroke(chord).ok_or(InputError::NoKey(chord))?;
        let struck = device
            .load_seat_keymap()
            .and_then(|()| device.strike(stroke));
        Ok(struck.map_err(|failure| WmError::ipc(SEND, failure))?)
    }
}

/// Type `keysyms` through keymaps made for them, going on from the one last loaded, until
/// `check` says no, and return how many were typed.
async fn type_in_private_keymaps(
    device: &mut Device,
    keysyms: &[u32],
    check: &dyn SendCheck,
) -> Result<usize, WaylandFailure> {
    let mut typed = 0;
    for run in keymap::private_runs(keysyms, &device.private_keysyms) {
        device.load_private_keymap(run.keysyms)?;
        let struck = device.strike_while(&run.strokes, check).await?;
        typed += struck;
        if struck < run.strokes.len() {
            break;
        }
    }
    Ok(typed)
}

/// What makes keyboards and what makes pointers, when the compositor the environment
/// names advertises a virtual keyboard and a virtual pointer.
pub(crate) async fn input() -> Option<(Arc<dyn Keyboards>, Arc<dyn Pointers>)> {
    match on_setup_thread(PROBE, advertises_both_devices).await {
        Ok(true) => Some((Arc::new(VirtualDevices), Arc::new(VirtualDevices))),
        Ok(false) => None,
        Err(error) => {
            tracing::warn!(target: "assistd::wm", "no input devices: {error}");
            None
        }
    }
}

fn advertises_both_devices() -> Result<bool, WaylandFailure> {
    let connection = Connection::connect_to_env()?;
    let (globals, _queue) = registry_queue_init::<SeatSetup>(&connection)?;
    Ok(globals.contents().with_list(|advertised| {
        [
            ZwpVirtualKeyboardManagerV1::interface().name,
            ZwlrVirtualPointerManagerV1::interface().name,
        ]
        .iter()
        .all(|manager| advertised.iter().any(|global| global.interface == *manager))
    }))
}

/// Run `setup`, which waits on the compositor's answers, off the async threads and for
/// no longer than a compositor call may take.
async fn on_setup_thread<T: Send + 'static>(
    op: &'static str,
    setup: impl FnOnce() -> Result<T, WaylandFailure> + Send + 'static,
) -> WmResult<T> {
    let done = tokio::time::timeout(WM_IPC_TIMEOUT, tokio::task::spawn_blocking(setup))
        .await
        .map_err(|_| WmError::Timeout(WM_IPC_TIMEOUT))?;
    done.unwrap_or(Err(WaylandFailure::SetupStopped))
        .map_err(|failure| WmError::ipc(op, failure))
}

/// Write what is queued on `connection`. What the socket does not take now goes with
/// the next write.
fn flush(connection: &Connection) -> Result<(), WaylandFailure> {
    match connection.flush() {
        Err(WaylandError::Io(error)) if error.kind() == io::ErrorKind::WouldBlock => Ok(()),
        flushed => Ok(flushed?),
    }
}

/// The seat's keymap with its layout, or the default layout's when the seat sent none
/// that compiles.
fn seat_layout(sent: Option<String>) -> Result<(String, Layout), WaylandFailure> {
    let compiled = |keymap: String| Layout::compile(&keymap).map(|layout| (keymap, layout));
    sent.and_then(compiled)
        .or_else(|| {
            tracing::debug!(target: "assistd::wm", "seat sent no keymap; using the default layout");
            keymap::default_keymap().and_then(compiled)
        })
        .ok_or(WaylandFailure::NoKeymap)
}

/// The keymap text in the `size` bytes of `file`, which end in a NUL.
fn read_keymap(file: OwnedFd, size: u32) -> io::Result<String> {
    let mut text = vec![0; usize::try_from(size).map_err(io::Error::other)?];
    File::from(file).read_exact_at(&mut text, 0)?;
    while text.last() == Some(&0) {
        text.pop();
    }
    String::from_utf8(text).map_err(io::Error::other)
}
