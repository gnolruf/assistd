//! The keysym a character or a chord's key is sent as.

use xkbcommon::xkb;

use crate::input::Key;

const RETURN: u32 = 0xff0d;
const TAB: u32 = 0xff09;

/// The keysym each character of `text` is typed as: Enter for a line feed, Tab for a tab.
/// Fails with the first character no key types, as any other control character is.
pub(crate) fn text_keysyms(text: &str) -> Result<Vec<u32>, char> {
    text.chars()
        .map(|character| match character {
            '\n' => Ok(RETURN),
            '\t' => Ok(TAB),
            control if control.is_control() => Err(control),
            character => Some(character_keysym(character))
                .filter(|keysym| *keysym != 0)
                .ok_or(character),
        })
        .collect()
}

/// The keysym that types `character`; zero when there is none.
pub(crate) fn character_keysym(character: char) -> u32 {
    xkb::utf32_to_keysym(u32::from(character)).raw()
}

/// The keysym of the key a chord strikes; zero for a character that has none.
pub(crate) fn key_keysym(key: Key) -> u32 {
    match key {
        Key::Character(character) => character_keysym(character),
        Key::Named(key) => key.keysym(),
    }
}
