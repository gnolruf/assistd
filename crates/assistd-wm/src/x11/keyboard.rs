//! A keyboard over the XTEST extension. Its keys go through the server's core keyboard,
//! whose modifiers, locks and layout are the user's own.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::Mutex;
use tokio::time::{Instant, sleep};
use x11rb::connection::{Connection, RequestConnection};
use x11rb::protocol::xkb::{self, ConnectionExt as _};
use x11rb::protocol::xproto::{ConnectionExt as _, KEY_PRESS_EVENT, KEY_RELEASE_EVENT, ModMask};
use x11rb::protocol::xtest::{self, ConnectionExt as _};

use super::keys::{self, Settled, Stroke};
use super::server::{Server, X11Failure, on_x_thread};
use crate::input::{Chord, InputError, Keyboard, Keyboards, SendCheck};
use crate::keysym::{key_keysym, text_keysyms};
use crate::{Ability, WmError, WmResult, query};

const XKBCOMP: &str = "xkbcomp";

/// The wait after each key, so that a slow client is never sent more than it reads.
const KEY_PAUSE: Duration = Duration::from_millis(4);

const IN_USE_POLL: Duration = Duration::from_millis(20);

/// How long the user's keyboard may stay in use before a send gives up.
const IN_USE_WAIT: Duration = Duration::from_secs(2);

const PROBE: &str = "ask the X server for its extensions";
const CREATE: &str = "open a keyboard on the X server";
const STATE: &str = "read the X server's keyboard state";
const KEYMAP: &str = "read the X server's keymap";
const SEND: &str = "send keys to the X server";

#[derive(Debug)]
struct XtestKeyboards;

#[async_trait]
impl Keyboards for XtestKeyboards {
    async fn keyboard(&self) -> WmResult<Box<dyn Keyboard>> {
        let server = on_x_thread(CREATE, Server::with_keyboard_state).await?;
        Ok(Box::new(XtestKeyboard {
            server: Arc::new(server),
            sending: Mutex::new(()),
        }))
    }
}

#[derive(Debug)]
struct XtestKeyboard {
    server: Arc<Server>,
    /// Held for the whole of a call, so the keys of two calls never mix.
    sending: Mutex<()>,
}

impl XtestKeyboard {
    /// The state of the user's keyboard once it is at rest, and for each of `keysyms` the
    /// press that types it there with `also_held` held; `None` for one no key types.
    async fn settled_strokes(
        &self,
        keysyms: Vec<u32>,
        also_held: u8,
    ) -> WmResult<(Settled, Vec<Option<Stroke>>)> {
        let display = std::env::var("DISPLAY").unwrap_or_default();
        let keymap = query::run(XKBCOMP, &[&display, "-"]).await?;
        let settled = self.at_rest().await?;
        let found = on_x_thread(KEYMAP, move || {
            let keymap = String::from_utf8_lossy(&keymap);
            keys::strokes(&keymap, settled, &keysyms, also_held).ok_or(X11Failure::NoKeymap)
        });
        Ok((settled, found.await?))
    }

    /// The state of the user's keyboard, waited for until no key is down on it.
    async fn at_rest(&self) -> WmResult<Settled> {
        let deadline = Instant::now() + IN_USE_WAIT;
        loop {
            let server = Arc::clone(&self.server);
            match on_x_thread(STATE, move || server.keyboard_at_rest()).await? {
                Some(settled) => return Ok(settled),
                None if Instant::now() >= deadline => return Err(WmError::KeyboardInUse),
                None => sleep(IN_USE_POLL).await,
            }
        }
    }

    /// Strike `stroke` once the user's keyboard is at rest as `settled`, which the stroke
    /// was chosen for.
    async fn strike_settled(&self, stroke: Stroke, settled: Settled) -> WmResult<()> {
        let deadline = Instant::now() + IN_USE_WAIT;
        let stroke = Arc::new(stroke);
        loop {
            let (server, stroke) = (Arc::clone(&self.server), Arc::clone(&stroke));
            let struck = on_x_thread(SEND, move || server.strike_at_rest(settled, &stroke));
            match struck.await? {
                true => return Ok(()),
                false if Instant::now() >= deadline => return Err(WmError::KeyboardInUse),
                false => sleep(IN_USE_POLL).await,
            }
        }
    }
}

#[async_trait]
impl Keyboard for XtestKeyboard {
    async fn type_text(&self, text: &str, check: &dyn SendCheck) -> Result<usize, InputError> {
        let keysyms = text_keysyms(text).map_err(InputError::Untypable)?;
        let _sending = self.sending.lock().await;
        let (settled, strokes) = self.settled_strokes(keysyms, 0).await?;
        let strokes: Vec<Stroke> = text
            .chars()
            .zip(strokes)
            .map(|(character, stroke)| stroke.ok_or(InputError::Untypable(character)))
            .collect::<Result<_, _>>()?;
        let wanted = strokes.len();
        for (typed, stroke) in strokes.into_iter().enumerate() {
            if !check.may_send().await {
                return Ok(typed);
            }
            self.strike_settled(stroke, settled).await?;
            sleep(KEY_PAUSE).await;
        }
        Ok(wanted)
    }

    async fn strike(&self, chord: Chord) -> Result<(), InputError> {
        let _sending = self.sending.lock().await;
        let held = keys::chord_modifiers(chord);
        let (settled, strokes) = self
            .settled_strokes(vec![key_keysym(chord.key)], held)
            .await?;
        let stroke = strokes
            .into_iter()
            .next()
            .flatten()
            .ok_or(InputError::NoKey(chord))?;
        Ok(self.strike_settled(stroke, settled).await?)
    }
}

impl Server {
    /// A connection on which the keyboard's state can be asked for.
    fn with_keyboard_state() -> Result<Self, X11Failure> {
        let server = Self::connect()?;
        server.connection.xkb_use_extension(1, 0)?.reply()?;
        Ok(server)
    }

    fn sends_and_reads_keys(&self) -> Result<bool, X11Failure> {
        let has = |extension| self.connection.extension_information(extension);
        Ok(has(xtest::X11_EXTENSION_NAME)?.is_some() && has(xkb::X11_EXTENSION_NAME)?.is_some())
    }

    /// The keyboard's locked modifiers and its layout; `None` while a key is down on it
    /// or a modifier is latched, either of which a key sent now would be struck with.
    fn keyboard_at_rest(&self) -> Result<Option<Settled>, X11Failure> {
        let down = self.connection.query_keymap()?.reply()?.keys;
        let state = self
            .connection
            .xkb_get_state(xkb::ID::USE_CORE_KBD.into())?
            .reply()?;
        let nothing_held = down.iter().all(|keys| *keys == 0)
            && core_modifiers(state.base_mods | state.latched_mods) == 0
            && state.base_group == 0
            && state.latched_group == 0;
        Ok(nothing_held.then(|| Settled {
            locked: core_modifiers(state.locked_mods),
            layout: state.group.into(),
        }))
    }

    /// Press and release the key of `stroke` with its modifier keys held, all in one
    /// write, if the keyboard is at rest as `settled`. Whether it was.
    fn strike_at_rest(&self, settled: Settled, stroke: &Stroke) -> Result<bool, X11Failure> {
        if self.keyboard_at_rest()? != Some(settled) {
            return Ok(false);
        }
        let presses = stroke.held.iter().chain([&stroke.key]);
        let releases = [&stroke.key].into_iter().chain(stroke.held.iter().rev());
        let sent = presses
            .map(|key| (KEY_PRESS_EVENT, *key))
            .chain(releases.map(|key| (KEY_RELEASE_EVENT, *key)));
        for (event, key) in sent {
            self.connection
                .xtest_fake_input(event, key, 0, self.root, 0, 0, 0)?;
        }
        self.connection.flush()?;
        Ok(true)
    }
}

/// What makes keyboards, when the X server the environment names takes XTEST keys and
/// answers for its keyboard's state, and `xkbcomp` is there to read its keymap.
pub(crate) async fn keyboards() -> Option<Arc<dyn Keyboards>> {
    if !query::installed(XKBCOMP, Ability::Keyboards) {
        return None;
    }
    let probed = on_x_thread(PROBE, || Server::connect()?.sends_and_reads_keys());
    match probed.await {
        Ok(true) => Some(Arc::new(XtestKeyboards)),
        Ok(false) => None,
        Err(error) => {
            tracing::warn!(target: "assistd::wm", "no keyboard on the X server: {error}");
            None
        }
    }
}

/// The core modifiers of `mask`, without the pointer buttons a state mask also holds.
fn core_modifiers(mask: ModMask) -> u8 {
    u16::from(mask).to_le_bytes()[0]
}
