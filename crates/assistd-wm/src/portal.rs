//! A keyboard through the desktop portal's `RemoteDesktop` interface, for a Wayland
//! compositor that takes input over libei alone: the user allows the session in the
//! desktop's own dialog, and its keys go to whichever window the user's seat has focused.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::Mutex;
use tokio::time::sleep;

use self::link::{Link, Press};
use self::session::Session;
use self::token::TokenFile;
use crate::input::{Chord, InputError, Keyboard, Keyboards, SendCheck};
use crate::keysym::{key_keysym, text_keysyms};
use crate::strokes;
use crate::{WmError, WmResult};

mod link;
mod session;
mod token;

/// The wait after each key, so that a slow client is never sent more than it reads.
const KEY_PAUSE: Duration = Duration::from_millis(4);

/// Why an exchange with the desktop portal, or over the input socket of its session, failed.
#[derive(Debug, thiserror::Error)]
pub enum PortalFailure {
    #[error(transparent)]
    Bus(#[from] zbus::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The portal's answer lacks the field named, which every answer of its kind holds.
    #[error("the portal's answer holds no {0}")]
    Answer(&'static str),
    #[error("the portal could not do what it was asked")]
    Failed,
    #[error("the input socket broke its protocol: {0}")]
    Protocol(String),
    /// The session was closed from the desktop's side, as its sharing indicator lets the
    /// user do.
    #[error("the desktop ended the session")]
    Ended,
    /// The session has no keyboard, or the compositor has paused it.
    #[error("the session has no keyboard that takes keys")]
    NoKeyboard,
    #[error("the session's keymap is not an XKB keymap")]
    NoKeymap,
}

impl PortalFailure {
    fn protocol(error: impl std::fmt::Display) -> Self {
        Self::Protocol(error.to_string())
    }
}

#[derive(Debug)]
struct PortalKeyboards {
    token: TokenFile,
    /// Held while a session is opened, so the desktop asks about one at a time, and the
    /// next is opened with the token the last was given.
    opening: Mutex<()>,
}

#[async_trait]
impl Keyboards for PortalKeyboards {
    async fn keyboard(&self) -> WmResult<Box<dyn Keyboard>> {
        let _opening = self.opening.lock().await;
        let kept = self.token.read().await;
        let mut opened = session::open(kept.as_deref()).await;
        if kept.is_some() && opened.as_ref().is_err_and(session::is_invalid_argument) {
            opened = session::open(None).await;
        }
        match &opened {
            Ok(session) if session.restore_token != kept => {
                self.token.replace(session.restore_token.clone()).await;
            }
            Err(WmError::Declined) if kept.is_some() => self.token.replace(None).await,
            Ok(_) | Err(_) => {}
        }
        let Session { bus, socket, .. } = opened?;
        let link = Link::connect(socket).await?;
        Ok(Box::new(PortalKeyboard {
            compositor: link.peer_process(),
            link: Mutex::new(link),
            _session: bus,
        }))
    }
}

#[derive(Debug)]
struct PortalKeyboard {
    /// The process at the other end of the input socket.
    compositor: Option<u32>,
    /// Held for the whole of a call, so the keys of two calls never mix.
    link: Mutex<Link>,
    /// The portal ends the session when this connection closes, as it does on drop.
    _session: zbus::Connection,
}

#[async_trait]
impl Keyboard for PortalKeyboard {
    /// A character goes through the session's text device where it has one, which types
    /// it whatever the layout and the locks, and by a key of the layout otherwise.
    async fn type_text(&self, text: &str, check: &dyn SendCheck) -> Result<usize, InputError> {
        let keysyms = text_keysyms(text).map_err(InputError::Untypable)?;
        let mut link = self.link.lock().await;
        let settled = link.at_rest().await?;
        let as_text = link.takes_text();
        let presses: Vec<Press> = text
            .chars()
            .zip(link.strokes(&keysyms, settled, 0)?)
            .map(|(character, stroke)| match stroke {
                _ if as_text && !is_key(character) => Ok(Press::Character(character)),
                Some(stroke) => Ok(Press::Key(stroke)),
                None => Err(InputError::Untypable(character)),
            })
            .collect::<Result<_, _>>()?;
        let wanted = presses.len();
        for (typed, press) in presses.iter().enumerate() {
            if !check.may_send().await {
                return Ok(typed);
            }
            link.send_at_rest(press, settled).await?;
            sleep(KEY_PAUSE).await;
        }
        Ok(wanted)
    }

    async fn strike(&self, chord: Chord) -> Result<(), InputError> {
        let mut link = self.link.lock().await;
        let settled = link.at_rest().await?;
        let held = strokes::chord_modifiers(chord);
        let stroke = link
            .strokes(&[key_keysym(chord.key)], settled, held)?
            .into_iter()
            .next()
            .flatten()
            .ok_or(InputError::NoKey(chord))?;
        Ok(link.send_at_rest(&Press::Key(stroke), settled).await?)
    }

    fn compositor_process(&self) -> Option<u32> {
        self.compositor
    }
}

/// Whether `character` is typed as a key of its own, Enter or Tab, where text is not.
fn is_key(character: char) -> bool {
    matches!(character, '\n' | '\t')
}

/// What makes keyboards, when the session's portal hands one out over an input socket and
/// there is a state directory to keep the user's answer in.
pub(crate) async fn keyboards() -> Option<Arc<dyn Keyboards>> {
    match session::offers_keyboard().await {
        Ok(true) => {}
        Ok(false) => return None,
        Err(error) => {
            tracing::debug!(target: "assistd::wm", "no keyboard through the portal: {error}");
            return None;
        }
    }
    let Some(token) = TokenFile::in_state_dir() else {
        tracing::warn!(target: "assistd::wm", "no state directory to keep the portal's answer in");
        return None;
    };
    Some(Arc::new(PortalKeyboards {
        token,
        opening: Mutex::new(()),
    }))
}
