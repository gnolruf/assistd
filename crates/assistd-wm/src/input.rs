//! Keyboard and pointer input on the session's seat: the two abilities, the devices they
//! make, the chords a keyboard takes, and what a pointer does at a position.

use std::fmt;
use std::str::FromStr;

use async_trait::async_trait;

use crate::{Rect, WmError, WmResult};

const F1: u32 = 0xffbe;
const F12: u32 = 0xffc9;

/// The names a chord may give each key that has no character, with the key's keysym.
const NAMED_KEYS: &[(&[&str], u32)] = &[
    (&["enter", "return"], 0xff0d),
    (&["tab"], 0xff09),
    (&["escape", "esc"], 0xff1b),
    (&["backspace"], 0xff08),
    (&["delete", "del"], 0xffff),
    (&["insert"], 0xff63),
    (&["home"], 0xff50),
    (&["end"], 0xff57),
    (&["pageup"], 0xff55),
    (&["pagedown"], 0xff56),
    (&["left"], 0xff51),
    (&["up"], 0xff52),
    (&["right"], 0xff53),
    (&["down"], 0xff54),
    (&["space"], 0x0020),
    (&["f1"], F1),
    (&["f2"], 0xffbf),
    (&["f3"], 0xffc0),
    (&["f4"], 0xffc1),
    (&["f5"], 0xffc2),
    (&["f6"], 0xffc3),
    (&["f7"], 0xffc4),
    (&["f8"], 0xffc5),
    (&["f9"], 0xffc6),
    (&["f10"], 0xffc7),
    (&["f11"], 0xffc8),
    (&["f12"], F12),
];

/// A key a chord names by what it does, such as `enter` or `f5`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NamedKey {
    name: &'static str,
    keysym: u32,
}

impl NamedKey {
    fn named(name: &str) -> Option<Self> {
        NAMED_KEYS
            .iter()
            .find(|(names, _)| names.iter().any(|known| known.eq_ignore_ascii_case(name)))
            .map(|&(names, keysym)| Self {
                name: names[0],
                keysym,
            })
    }

    /// The key's X11 keysym, which XKB keymaps use too.
    pub fn keysym(self) -> u32 {
        self.keysym
    }
}

/// The key a chord strikes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    /// The key that types this character.
    Character(char),
    Named(NamedKey),
}

/// One key struck while any of ctrl, alt and shift are held, written as `ctrl+shift+t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chord {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub key: Key,
}

impl Chord {
    /// Whether the chord is one a compositor or a desktop binds commands to: it holds
    /// ctrl or alt, or strikes a function key. A key typing strikes, shift held or
    /// not, is not one.
    pub fn is_shortcut(self) -> bool {
        let function_key = matches!(self.key, Key::Named(key) if (F1..=F12).contains(&key.keysym));
        self.ctrl || self.alt || function_key
    }
}

impl fmt::Display for Chord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let held = [
            (self.ctrl, "ctrl"),
            (self.alt, "alt"),
            (self.shift, "shift"),
        ];
        for (_, modifier) in held.iter().filter(|(is_held, _)| *is_held) {
            write!(f, "{modifier}+")?;
        }
        match self.key {
            Key::Character(character) => write!(f, "{character}"),
            Key::Named(key) => f.write_str(key.name),
        }
    }
}

/// Why a string is not a [`Chord`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ParseChordError {
    #[error("'{0}' is not a modifier a chord can hold")]
    UnknownModifier(String),
    #[error("'{0}' is not a key")]
    UnknownKey(String),
}

impl FromStr for Chord {
    type Err = ParseChordError;

    /// Modifiers and the key joined by `+`, the key last: one character, or a name such
    /// as `enter`. Names are matched without regard to case, and so is a letter held
    /// with ctrl or alt: `Ctrl+L` is `ctrl+l`, and only `shift` adds shift.
    fn from_str(chord: &str) -> Result<Self, Self::Err> {
        let (modifiers, key) = split_key(chord);
        let key = parse_key(key).ok_or_else(|| ParseChordError::UnknownKey(key.to_owned()))?;
        let mut parsed = Self {
            ctrl: false,
            alt: false,
            shift: false,
            key,
        };
        for modifier in modifiers.split('+').filter(|name| !name.is_empty()) {
            match modifier.to_ascii_lowercase().as_str() {
                "ctrl" | "control" => parsed.ctrl = true,
                "alt" => parsed.alt = true,
                "shift" => parsed.shift = true,
                _ => return Err(ParseChordError::UnknownModifier(modifier.to_owned())),
            }
        }
        if let (Key::Character(letter), true) = (parsed.key, parsed.ctrl || parsed.alt) {
            parsed.key = Key::Character(lowercase(letter));
        }
        Ok(parsed)
    }
}

/// The modifiers of `chord`, still joined, and its key, which may itself be `+`.
fn split_key(chord: &str) -> (&str, &str) {
    let before_key = match chord.strip_suffix('+') {
        Some(before_plus) => before_plus.len(),
        None => chord.rfind('+').map_or(0, |joint| joint + 1),
    };
    chord.split_at(before_key)
}

/// `letter` in lower case when that is one character, else unchanged.
fn lowercase(letter: char) -> char {
    let mut lowered = letter.to_lowercase();
    match (lowered.next(), lowered.next()) {
        (Some(lower), None) => lower,
        _ => letter,
    }
}

fn parse_key(key: &str) -> Option<Key> {
    let mut characters = key.chars();
    match (characters.next(), characters.next()) {
        (Some(character), None) if !character.is_control() => Some(Key::Character(character)),
        _ => NamedKey::named(key).map(Key::Named),
    }
}

/// Why a keyboard did not type what it was given.
#[derive(Debug, thiserror::Error)]
pub enum InputError {
    /// The text holds a character no key types; nothing was sent.
    #[error("{0:?} is a character no key types")]
    Untypable(char),
    /// The keyboard's layout has no key for this chord; nothing was sent.
    #[error("the keyboard layout has no key for {0}")]
    NoKey(Chord),
    #[error(transparent)]
    Compositor(#[from] WmError),
}

/// Which way a pointer's wheel turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScrollDirection {
    Up,
    Down,
    Left,
    Right,
}

/// A turn of a pointer's wheel by `notches` steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Scroll {
    pub direction: ScrollDirection,
    pub notches: u32,
}

/// What a pointer does once it is where it was sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointerAction {
    /// Press and release the left button.
    Click,
    Scroll(Scroll),
}

/// A position for a pointer, in the coordinates of `layout`, the rectangle that holds
/// every output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutPoint {
    pub x: i32,
    pub y: i32,
    pub layout: Rect,
}

/// Making keyboards on the session's default seat, where keys go to whichever window
/// has the focus.
#[async_trait]
pub trait Keyboards: fmt::Debug + Send + Sync + 'static {
    /// A new keyboard on the seat, in the layout the seat's own keyboard has. Dropping
    /// it removes it from the seat.
    async fn keyboard(&self) -> WmResult<Box<dyn Keyboard>>;
}

/// Making pointers on the session's default seat, where the user's own pointer is the
/// one moved.
#[async_trait]
pub trait Pointers: fmt::Debug + Send + Sync + 'static {
    /// A new pointer on the seat. Dropping it removes it from the seat.
    async fn pointer(&self) -> WmResult<Box<dyn Pointer>>;
}

/// Asked before each key of a text whether it may still be sent, as it may not once
/// the window it is meant for has lost the focus.
#[async_trait]
pub trait SendCheck: Send + Sync {
    async fn may_send(&self) -> bool;
}

/// The process that takes a keyboard's keys before any window does: a compositor, while one
/// of its own windows is active, whatever an app's window says of its focus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompositorProcess {
    /// No compositor takes the keys unseen by the session's focus reports.
    NotFirst,
    /// The process with this id may take the keys.
    Known(u32),
    /// A compositor may take the keys, and which process it is could not be read.
    Unidentified,
}

/// A keyboard on a seat. Each call releases every key it pressed before it returns or
/// is dropped.
#[async_trait]
pub trait Keyboard: fmt::Debug + Send + Sync + 'static {
    /// Type `text` key by key, asking `check` before each; a line feed is Enter and a
    /// tab is Tab, and any other control character is [`InputError::Untypable`]. Returns
    /// how many characters were typed: all, or those before `check` said no.
    async fn type_text(&self, text: &str, check: &dyn SendCheck) -> Result<usize, InputError>;

    async fn strike(&self, chord: Chord) -> Result<(), InputError>;

    /// The process the keyboard's keys reach before any window.
    fn compositor_process(&self) -> CompositorProcess {
        CompositorProcess::NotFirst
    }
}

/// A pointer on a seat. A button it presses is released before the call returns.
#[async_trait]
pub trait Pointer: fmt::Debug + Send + Sync + 'static {
    /// Move the seat's pointer to `at`, then do `action` there.
    async fn act(&self, at: LayoutPoint, action: PointerAction) -> WmResult<()>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chord_is_modifiers_then_one_key_which_may_be_a_plus() {
        let chord = |text: &str| text.parse::<Chord>();
        let enter = NamedKey::named("enter").expect("a named key");
        for (written, ctrl, alt, shift, key, shown) in [
            ("a", false, false, false, Key::Character('a'), "a"),
            ("Ctrl+L", true, false, false, Key::Character('l'), "ctrl+l"),
            ("L", false, false, false, Key::Character('L'), "L"),
            (
                "ctrl+shift+t",
                true,
                false,
                true,
                Key::Character('t'),
                "ctrl+shift+t",
            ),
            (
                "alt+Return",
                false,
                true,
                false,
                Key::Named(enter),
                "alt+enter",
            ),
            ("+", false, false, false, Key::Character('+'), "+"),
            ("ctrl++", true, false, false, Key::Character('+'), "ctrl++"),
            ("ctrl+", true, false, false, Key::Character('+'), "ctrl++"),
            ("é", false, false, false, Key::Character('é'), "é"),
        ] {
            let parsed = chord(written).unwrap_or_else(|error| panic!("{written}: {error}"));
            assert_eq!(
                parsed,
                Chord {
                    ctrl,
                    alt,
                    shift,
                    key
                },
                "{written}"
            );
            assert_eq!(parsed.to_string(), shown);
        }
        assert_eq!(
            chord("super+l"),
            Err(ParseChordError::UnknownModifier("super".into()))
        );
        for not_a_key in ["", "ctrl+launch", "ab", "\n"] {
            assert!(
                matches!(chord(not_a_key), Err(ParseChordError::UnknownKey(_))),
                "{not_a_key:?}"
            );
        }
    }

    #[test]
    fn a_chord_is_a_shortcut_with_ctrl_or_alt_held_or_on_a_function_key() {
        for (written, is_shortcut) in [
            ("enter", false),
            ("shift+tab", false),
            ("A", false),
            ("shift+left", false),
            ("ctrl+a", true),
            ("alt+d", true),
            ("ctrl+shift+enter", true),
            ("f1", true),
            ("shift+F12", true),
        ] {
            let chord: Chord = written.parse().expect(written);
            assert_eq!(chord.is_shortcut(), is_shortcut, "{written}");
        }
    }
}
