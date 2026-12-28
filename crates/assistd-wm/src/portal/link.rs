//! The libei connection of a `RemoteDesktop` session: its handshake, the keyboard and the
//! text device of the compositor's seat, the state the compositor reports of the user's
//! keyboard, which the session's keys share, and the keys sent.

use std::fs::File;
use std::io::{self, ErrorKind};
use std::mem;
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileExt;
use std::os::unix::net::UnixStream as StdUnixStream;
use std::time::Duration;

use reis::PendingRequestResult;
use reis::ei::{self, connection, device, keyboard, seat};
use reis::handshake::EiHandshaker;
use tokio::io::Interest;
use tokio::net::UnixStream;
use tokio::time::{Instant, sleep, timeout};

use super::PortalFailure;
use crate::strokes::{self, Settled, Stroke};
use crate::{WM_IPC_TIMEOUT, WmError, WmResult};

/// The name the compositor knows the connection by.
const CLIENT_NAME: &str = "assistd";

const KEYBOARD_INTERFACE: &str = "ei_keyboard";
const TEXT_INTERFACE: &str = "ei_text";

/// What an evdev key code is short of the code a keymap gives the same key.
const EVDEV_OFFSET: u8 = 8;

const IN_USE_POLL: Duration = Duration::from_millis(20);

/// How long the user's keyboard may stay in use before a send gives up.
const IN_USE_WAIT: Duration = Duration::from_secs(2);

const CONNECT: &str = "connect to the session's input socket";
const SEND: &str = "send keys over the session's input socket";

/// One key press of a send: a key of the layout, or a character through the text device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Press {
    Key(Stroke),
    Character(char),
}

/// The modifiers of the user's keyboard as the compositor last reported them: nothing
/// held or locked, in the first layout, until it reports.
#[derive(Debug, Clone, Copy, Default)]
struct Modifiers {
    /// The modifiers held down or latched, as a mask.
    held: u32,
    locked: u32,
    layout: u32,
}

impl Modifiers {
    /// The locks and the layout, when no modifier is held, which a key sent now would be
    /// struck with.
    fn settled(self) -> Option<Settled> {
        (self.held == 0).then(|| Settled {
            locked: self.locked.to_le_bytes()[0],
            layout: self.layout.to_le_bytes()[0],
        })
    }
}

/// A device of the compositor's seat, and what it was announced with.
#[derive(Debug)]
struct Device {
    device: ei::Device,
    keyboard: Option<ei::Keyboard>,
    text: Option<ei::Text>,
    /// The text of the keyboard's XKB keymap.
    keymap: Option<String>,
    /// Whether the compositor takes events from the device now.
    resumed: bool,
    /// Whether the compositor has been told that events follow.
    emulating: bool,
}

impl Device {
    fn announced(device: ei::Device) -> Self {
        Self {
            device,
            keyboard: None,
            text: None,
            keymap: None,
            resumed: false,
            emulating: false,
        }
    }

    fn takes_keys(&self) -> bool {
        self.resumed && self.keyboard.is_some() && self.keymap.is_some()
    }

    fn takes_text(&self) -> bool {
        self.resumed && self.text.is_some()
    }
}

pub(super) struct Link {
    context: ei::Context,
    /// The socket `context` reads, a second time, for the runtime to wait on.
    socket: UnixStream,
    /// The serial of the compositor's last event, which every request names.
    serial: u32,
    /// The capabilities to bind on the seat being announced.
    wanted: u64,
    /// Whether a seat has announced a text device.
    seat_has_text: bool,
    devices: Vec<Device>,
    modifiers: Modifiers,
    /// How many times a device has been told that events follow.
    emulations: u32,
    opened: Instant,
    ended: bool,
}

impl std::fmt::Debug for Link {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Link")
            .field("devices", &self.devices)
            .field("modifiers", &self.modifiers)
            .field("ended", &self.ended)
            .finish_non_exhaustive()
    }
}

impl Link {
    /// Shake hands on `socket` as a sender of input, and wait for the seat's keyboard to
    /// take keys, and its text device where the seat has one.
    pub(super) async fn connect(socket: OwnedFd) -> WmResult<Self> {
        let connecting = async {
            let mut link = Self::shake_hands(socket).await?;
            link.take_in_events()?;
            while !link.is_ready() {
                link.read_more().await?;
            }
            Ok::<_, PortalFailure>(link)
        };
        match timeout(WM_IPC_TIMEOUT, connecting).await {
            Ok(connected) => connected.map_err(|failure| WmError::ipc(CONNECT, failure)),
            Err(_) => Err(WmError::Timeout(WM_IPC_TIMEOUT)),
        }
    }

    async fn shake_hands(socket: OwnedFd) -> Result<Self, PortalFailure> {
        let socket = StdUnixStream::from(socket);
        let context = ei::Context::new(socket.try_clone()?)?;
        socket.set_nonblocking(true)?;
        let socket = UnixStream::from_std(socket)?;
        let mut handshaker = EiHandshaker::new(CLIENT_NAME, ei::handshake::ContextType::Sender);
        let shaken = loop {
            let Some(event) = next_event(&context)? else {
                wait_for_more(&context, &socket).await?;
                continue;
            };
            let handled = handshaker.handle_event(event);
            if let Some(shaken) = handled.map_err(PortalFailure::protocol)? {
                break shaken;
            }
        };
        Ok(Self {
            context,
            socket,
            serial: shaken.serial,
            wanted: 0,
            seat_has_text: false,
            devices: Vec::new(),
            modifiers: Modifiers::default(),
            emulations: 0,
            opened: Instant::now(),
            ended: false,
        })
    }

    fn is_ready(&self) -> bool {
        self.devices.iter().any(Device::takes_keys)
            && (!self.seat_has_text || self.devices.iter().any(Device::takes_text))
    }

    /// The process at the other end of the socket.
    pub(super) fn peer_process(&self) -> Option<u32> {
        u32::try_from(self.socket.peer_cred().ok()?.pid()?).ok()
    }

    /// Whether characters can be sent as text, whatever the layout holds.
    pub(super) fn takes_text(&self) -> bool {
        self.devices.iter().any(Device::takes_text)
    }

    /// The state of the user's keyboard, waited for until no modifier is held on it.
    pub(super) async fn at_rest(&mut self) -> WmResult<Settled> {
        let deadline = Instant::now() + IN_USE_WAIT;
        loop {
            self.catch_up().map_err(send_failed)?;
            match self.modifiers.settled() {
                Some(settled) => return Ok(settled),
                None if Instant::now() >= deadline => return Err(WmError::KeyboardInUse),
                None => sleep(IN_USE_POLL).await,
            }
        }
    }

    /// For each of `keysyms` the press that types it on a keyboard `settled`, with
    /// `also_held` held as well; `None` for one the layout has no key for.
    pub(super) fn strokes(
        &self,
        keysyms: &[u32],
        settled: Settled,
        also_held: u8,
    ) -> WmResult<Vec<Option<Stroke>>> {
        let keymap = self.devices.iter().find_map(|device| {
            device
                .takes_keys()
                .then_some(device.keymap.as_deref())
                .flatten()
        });
        let keymap = keymap
            .ok_or(PortalFailure::NoKeyboard)
            .map_err(send_failed)?;
        strokes::strokes(keymap, settled, keysyms, also_held)
            .ok_or(PortalFailure::NoKeymap)
            .map_err(send_failed)
    }

    /// Send `press` once the user's keyboard is at rest as `settled`, which the press was
    /// chosen for.
    pub(super) async fn send_at_rest(&mut self, press: &Press, settled: Settled) -> WmResult<()> {
        let deadline = Instant::now() + IN_USE_WAIT;
        loop {
            self.catch_up().map_err(send_failed)?;
            if self.modifiers.settled() == Some(settled) {
                return self.send(press).map_err(send_failed);
            }
            if Instant::now() >= deadline {
                return Err(WmError::KeyboardInUse);
            }
            sleep(IN_USE_POLL).await;
        }
    }

    fn send(&mut self, press: &Press) -> Result<(), PortalFailure> {
        let serial = self.serial;
        let time = u64::try_from(self.opened.elapsed().as_micros()).unwrap_or(u64::MAX);
        let takes = match press {
            Press::Key(_) => Device::takes_keys,
            Press::Character(_) => Device::takes_text,
        };
        let device = self.devices.iter_mut().find(|device| takes(device));
        let device = device.ok_or(PortalFailure::NoKeyboard)?;
        if !device.emulating {
            device.device.start_emulating(serial, self.emulations);
            device.emulating = true;
            self.emulations = self.emulations.wrapping_add(1);
        }
        match (press, &device.keyboard, &device.text) {
            (Press::Key(stroke), Some(keyboard), _) => {
                let down = stroke.held.iter().chain([&stroke.key]);
                let up = [&stroke.key].into_iter().chain(stroke.held.iter().rev());
                let keys = down
                    .map(|key| (key, keyboard::KeyState::Press))
                    .chain(up.map(|key| (key, keyboard::KeyState::Released)));
                for (key, state) in keys {
                    keyboard.key(u32::from(key.saturating_sub(EVDEV_OFFSET)), state);
                    device.device.frame(serial, time);
                }
            }
            (Press::Character(character), _, Some(text)) => {
                text.utf8(character.encode_utf8(&mut [0; 4]));
                device.device.frame(serial, time);
            }
            _ => return Err(PortalFailure::NoKeyboard),
        }
        self.flush()
    }

    /// Take in what the compositor has sent since the last look, without waiting for more.
    fn catch_up(&mut self) -> Result<(), PortalFailure> {
        match self.context.read() {
            Ok(_) => {}
            Err(error) if error.kind() == ErrorKind::UnexpectedEof => self.ended = true,
            Err(error) => return Err(error.into()),
        }
        self.take_in_events()
    }

    async fn read_more(&mut self) -> Result<(), PortalFailure> {
        wait_for_more(&self.context, &self.socket).await?;
        self.take_in_events()
    }

    fn take_in_events(&mut self) -> Result<(), PortalFailure> {
        while let Some(event) = next_event(&self.context)? {
            self.take_in(event);
        }
        if self.ended {
            return Err(PortalFailure::Ended);
        }
        self.flush()
    }

    fn flush(&self) -> Result<(), PortalFailure> {
        let flushed = self.context.flush();
        flushed.map_err(|errno| PortalFailure::Io(errno.into()))
    }

    fn take_in(&mut self, event: ei::Event) {
        match event {
            ei::Event::Connection(_, connection::Event::Ping { ping }) => ping.done(0),
            ei::Event::Connection(_, connection::Event::Disconnected { explanation, .. }) => {
                tracing::debug!(target: "assistd::wm", "input socket closed: {explanation:?}");
                self.ended = true;
            }
            ei::Event::Seat(_, seat::Event::Capability { mask, interface }) => {
                let is_text = interface == TEXT_INTERFACE;
                if is_text || interface == KEYBOARD_INTERFACE {
                    self.wanted |= mask;
                    self.seat_has_text |= is_text;
                }
            }
            ei::Event::Seat(seat, seat::Event::Done) => seat.bind(mem::take(&mut self.wanted)),
            ei::Event::Seat(_, seat::Event::Device { device }) => {
                self.devices.push(Device::announced(device));
            }
            ei::Event::Device(device, event) => self.take_in_device(&device, event),
            ei::Event::Keyboard(keyboard, event) => self.take_in_keyboard(&keyboard, event),
            _ => {}
        }
    }

    fn take_in_device(&mut self, of: &ei::Device, event: device::Event) {
        let Some(at) = self.devices.iter().position(|known| known.device == *of) else {
            return;
        };
        let device = &mut self.devices[at];
        match event {
            device::Event::Interface { object } => {
                device.keyboard = device.keyboard.take().or(object.clone().downcast());
                device.text = device.text.take().or(object.downcast());
            }
            device::Event::Resumed { serial } => {
                self.serial = serial;
                device.resumed = true;
            }
            device::Event::Paused { serial } => {
                self.serial = serial;
                device.resumed = false;
                device.emulating = false;
            }
            device::Event::Destroyed { serial } => {
                self.serial = serial;
                self.devices.swap_remove(at);
            }
            _ => {}
        }
    }

    fn take_in_keyboard(&mut self, of: &ei::Keyboard, event: keyboard::Event) {
        match event {
            keyboard::Event::Keymap {
                keymap_type: keyboard::KeymapType::Xkb,
                size,
                keymap,
            } => {
                let device = self
                    .devices
                    .iter_mut()
                    .find(|known| known.keyboard.as_ref() == Some(of));
                if let Some(device) = device {
                    device.keymap = read_keymap(keymap, size);
                }
            }
            keyboard::Event::Modifiers {
                serial,
                depressed,
                locked,
                latched,
                group,
            } => {
                self.serial = serial;
                self.modifiers = Modifiers {
                    held: depressed | latched,
                    locked,
                    layout: group,
                };
            }
            _ => {}
        }
    }
}

/// The next event `context` has already read; `None` when more has to be read first.
fn next_event(context: &ei::Context) -> Result<Option<ei::Event>, PortalFailure> {
    loop {
        match context.pending_event() {
            Some(PendingRequestResult::Request(event)) => return Ok(Some(event)),
            Some(PendingRequestResult::ParseError(error)) => {
                return Err(PortalFailure::protocol(error));
            }
            Some(PendingRequestResult::InvalidObject(_)) => {}
            None => return Ok(None),
        }
    }
}

/// Wait until `socket` holds something `context` has not read, and have it read.
async fn wait_for_more(context: &ei::Context, socket: &UnixStream) -> Result<(), PortalFailure> {
    loop {
        socket.readable().await?;
        let read = socket.try_io(Interest::READABLE, || match context.read() {
            Ok(0) => Err(ErrorKind::WouldBlock.into()),
            read => read,
        });
        match read {
            Ok(_) => return Ok(()),
            Err(error) if error.kind() == ErrorKind::WouldBlock => {}
            Err(error) if error.kind() == ErrorKind::UnexpectedEof => {
                return Err(PortalFailure::Ended);
            }
            Err(error) => return Err(error.into()),
        }
    }
}

/// The keymap text of `size` bytes in `file`; `None` when it cannot be read as text.
fn read_keymap(file: OwnedFd, size: u32) -> Option<String> {
    let mut text = vec![0; usize::try_from(size).ok()?];
    let read: io::Result<()> = File::from(file).read_exact_at(&mut text, 0);
    read.ok()?;
    let end = text
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(text.len());
    text.truncate(end);
    String::from_utf8(text).ok()
}

fn send_failed(failure: PortalFailure) -> WmError {
    WmError::ipc(SEND, failure)
}
