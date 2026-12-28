//! The key press that types a keysym on the server's keyboard as it stands: its keymap
//! tried against the modifiers locked on it and the layout it is in.

use std::collections::HashMap;

use xkbcommon::xkb;

use crate::input::Chord;

const SHIFT: u8 = 1;
const LOCK: u8 = 1 << 1;
const CONTROL: u8 = 1 << 2;

/// Mod1, which an X keymap gives the Alt keys.
const ALT: u8 = 1 << 3;

const CORE_MODIFIERS: usize = 8;

/// How many of the modifier masks that reach one level of a key are looked at.
const MASKS_PER_LEVEL: usize = 16;

/// A keyboard no key is down on: the core modifiers locked on it, as a mask, and the
/// layout it is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Settled {
    pub(super) locked: u8,
    pub(super) layout: u8,
}

/// A key to press and release while the modifier keys of `held` are down, as keycodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Stroke {
    pub(super) key: u8,
    pub(super) held: Vec<u8>,
}

/// The keymap of a settled keyboard, read backwards.
struct Board<'a> {
    keymap: &'a xkb::Keymap,
    settled: Settled,
    /// For each keysym the active layout has, its keys, each with a modifier mask to try.
    reach: HashMap<u32, Vec<(xkb::Keycode, u8)>>,
    /// For each core modifier, a key that holds it while down and leaves nothing behind.
    modifier_keys: [Option<u8>; CORE_MODIFIERS],
}

impl<'a> Board<'a> {
    fn new(keymap: &'a xkb::Keymap, settled: Settled) -> Self {
        let at_rest = state_holding(keymap, settled, 0);
        let mut reach: HashMap<u32, Vec<(xkb::Keycode, u8)>> = HashMap::new();
        let mut modifier_keys = [None; CORE_MODIFIERS];
        keymap.key_for_each(|keymap, keycode| {
            let Ok(key) = u8::try_from(keycode.raw()) else {
                return;
            };
            if let Some(modifier) = modifier_held_by(keymap, settled, keycode) {
                modifier_keys[modifier].get_or_insert(key);
            }
            let layout = at_rest.key_get_layout(keycode);
            for level in 0..keymap.num_levels_for_key(keycode, layout) {
                let &[keysym] = keymap.key_get_syms_by_level(keycode, layout, level) else {
                    continue;
                };
                let tried = level_modifiers(keymap, keycode, layout, level);
                reach
                    .entry(keysym.raw())
                    .or_default()
                    .extend(tried.map(|modifiers| (keycode, modifiers)));
            }
        });
        Self {
            keymap,
            settled,
            reach,
            modifier_keys,
        }
    }

    /// The press that types `keysym` with the fewest modifiers, and `also_held` held too.
    fn stroke(&self, keysym: u32, also_held: u8) -> Option<Stroke> {
        let wanted = xkb::Keysym::new(keysym);
        let (keycode, modifiers) = self
            .reach
            .get(&keysym)?
            .iter()
            .copied()
            .filter(|(keycode, modifiers)| self.types(*keycode, *modifiers, wanted))
            .min_by_key(|(_, modifiers)| modifiers.count_ones())?;
        Some(Stroke {
            key: u8::try_from(keycode.raw()).ok()?,
            held: self.keys_holding(modifiers | also_held)?,
        })
    }

    /// Whether `keycode` gives `wanted` while `modifiers` are held, and each has a key.
    fn types(&self, keycode: xkb::Keycode, modifiers: u8, wanted: xkb::Keysym) -> bool {
        self.keys_holding(modifiers).is_some()
            && state_holding(self.keymap, self.settled, modifiers).key_get_one_sym(keycode)
                == wanted
    }

    /// One key for each modifier of `modifiers`; `None` when one of them has no key.
    fn keys_holding(&self, modifiers: u8) -> Option<Vec<u8>> {
        self.modifier_keys
            .iter()
            .enumerate()
            .filter(|(modifier, _)| modifiers & (1 << modifier) != 0)
            .map(|(_, key)| *key)
            .collect()
    }
}

/// The core modifiers `chord` holds beside those its key needs.
pub(super) fn chord_modifiers(chord: Chord) -> u8 {
    [
        (chord.ctrl, CONTROL),
        (chord.alt, ALT),
        (chord.shift, SHIFT),
    ]
    .into_iter()
    .filter(|(is_held, _)| *is_held)
    .fold(0, |modifiers, (_, modifier)| modifiers | modifier)
}

/// The press for each of `keysyms` on a keyboard that is `settled`, with `also_held` held
/// as well; `None` for a keysym the active layout has no key for. Fails when `keymap` is
/// not the text of an XKB keymap.
pub(super) fn strokes(
    keymap: &str,
    settled: Settled,
    keysyms: &[u32],
    also_held: u8,
) -> Option<Vec<Option<Stroke>>> {
    let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
    let keymap = xkb::Keymap::new_from_string(
        &context,
        keymap.to_owned(),
        xkb::KEYMAP_FORMAT_TEXT_V1,
        xkb::KEYMAP_COMPILE_NO_FLAGS,
    )?;
    let board = Board::new(&keymap, as_struck(settled, also_held));
    let stroke = |keysym: &u32| board.stroke(*keysym, also_held);
    Some(keysyms.iter().map(stroke).collect())
}

/// `settled` without Caps Lock when ctrl or alt is held: an app matches a shortcut by
/// its key, and shift held to undo the lock would make it another shortcut.
fn as_struck(settled: Settled, also_held: u8) -> Settled {
    if also_held & (CONTROL | ALT) == 0 {
        return settled;
    }
    Settled {
        locked: settled.locked & !LOCK,
        ..settled
    }
}

fn state_holding(keymap: &xkb::Keymap, settled: Settled, modifiers: u8) -> xkb::State {
    let mut state = xkb::State::new(keymap);
    state.update_mask(
        modifiers.into(),
        0,
        settled.locked.into(),
        0,
        0,
        settled.layout.into(),
    );
    state
}

/// The core modifier `keycode` holds while it is down, when it holds one alone and its
/// release leaves the keyboard as `settled`: a lock key and a latch key do not.
fn modifier_held_by(
    keymap: &xkb::Keymap,
    settled: Settled,
    keycode: xkb::Keycode,
) -> Option<usize> {
    let mut state = state_holding(keymap, settled, 0);
    state.update_key(keycode, xkb::KeyDirection::Down);
    let held = state.serialize_mods(xkb::STATE_MODS_DEPRESSED);
    state.update_key(keycode, xkb::KeyDirection::Up);
    let settled_again = state.serialize_mods(xkb::STATE_MODS_EFFECTIVE)
        == u32::from(settled.locked)
        && state.serialize_layout(xkb::STATE_LAYOUT_EFFECTIVE) == u32::from(settled.layout);
    let modifier = usize::try_from(held.trailing_zeros()).ok()?;
    (settled_again && held.is_power_of_two() && modifier < CORE_MODIFIERS).then_some(modifier)
}

/// The modifier masks to try for one level of a key: each mask the keymap names for it
/// without Caps Lock, which is never held, and the same with shift the other way, which
/// is what undoes a lock.
fn level_modifiers(
    keymap: &xkb::Keymap,
    keycode: xkb::Keycode,
    layout: u32,
    level: u32,
) -> impl Iterator<Item = u8> {
    let mut masks = [0; MASKS_PER_LEVEL];
    let found = keymap.key_get_mods_for_level(keycode, layout, level, &mut masks);
    masks.into_iter().take(found).flat_map(|mask| {
        let unlocked = mask.to_le_bytes()[0] & !LOCK;
        [unlocked, unlocked ^ SHIFT]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keysym::character_keysym;

    const TWO_LAYOUTS: &str = r#"xkb_keymap {
        xkb_keycodes {
            minimum = 8; maximum = 255;
            <AE02> = 11; <AD01> = 24; <LCTL> = 37; <AC01> = 38;
            <LFSH> = 50; <CAPS> = 66; <RALT> = 108;
        };
        xkb_types {
            type "ONE_LEVEL" { modifiers = none; level_name[Level1] = "Any"; };
            type "TWO_LEVEL" {
                modifiers = Shift;
                map[Shift] = Level2;
                level_name[Level1] = "Base";
                level_name[Level2] = "Shift";
            };
            type "ALPHABETIC" {
                modifiers = Shift+Lock;
                map[Shift] = Level2;
                map[Lock] = Level2;
                level_name[Level1] = "Base";
                level_name[Level2] = "Caps";
            };
            type "THREE_LEVEL" {
                modifiers = Shift+Mod5;
                map[Shift] = Level2;
                map[Mod5] = Level3;
                map[Shift+Mod5] = Level3;
                level_name[Level1] = "Base";
                level_name[Level2] = "Shift";
                level_name[Level3] = "Level3";
            };
        };
        xkb_compatibility {
            interpret Shift_L { action = SetMods(modifiers = Shift); };
            interpret Control_L { action = SetMods(modifiers = Control); };
            interpret Caps_Lock { action = LockMods(modifiers = Lock); };
            interpret ISO_Level3_Shift { action = SetMods(modifiers = Mod5); };
        };
        xkb_symbols {
            key <LFSH> { [ Shift_L ] };
            key <LCTL> { [ Control_L ] };
            key <CAPS> { [ Caps_Lock ] };
            key <RALT> { [ ISO_Level3_Shift ] };
            key <AC01> {
                type = "ALPHABETIC",
                symbols[Group1] = [ a, A ],
                symbols[Group2] = [ a, A ]
            };
            key <AE02> {
                type = "TWO_LEVEL",
                symbols[Group1] = [ 2, at ],
                symbols[Group2] = [ 2, quotedbl ]
            };
            key <AD01> {
                type[Group1] = "ALPHABETIC",
                type[Group2] = "THREE_LEVEL",
                symbols[Group1] = [ q, Q ],
                symbols[Group2] = [ q, Q, at ]
            };
        };
    };"#;

    const SHIFT_KEY: u8 = 50;
    const CONTROL_KEY: u8 = 37;
    const LEVEL_THREE_KEY: u8 = 108;

    fn typed(settled: Settled, character: char, also_held: u8) -> Option<(u8, Vec<u8>)> {
        let [stroke] = strokes(
            TWO_LAYOUTS,
            settled,
            &[character_keysym(character)],
            also_held,
        )
        .expect("the keymap compiles")
        .try_into()
        .expect("one stroke for one keysym");
        stroke.map(|stroke| (stroke.key, stroke.held))
    }

    #[test]
    fn a_key_is_chosen_for_the_locks_and_the_layout_the_keyboard_is_in() {
        let first_layout = Settled {
            locked: 0,
            layout: 0,
        };
        let caps_locked = Settled {
            locked: LOCK,
            layout: 0,
        };
        let second_layout = Settled {
            locked: 0,
            layout: 1,
        };
        for (settled, character, also_held, expected) in [
            (first_layout, 'a', 0, Some((38, vec![]))),
            (first_layout, 'A', 0, Some((38, vec![SHIFT_KEY]))),
            (first_layout, '@', 0, Some((11, vec![SHIFT_KEY]))),
            (first_layout, '"', 0, None),
            (caps_locked, 'a', 0, Some((38, vec![SHIFT_KEY]))),
            (caps_locked, 'A', 0, Some((38, vec![]))),
            (caps_locked, '@', 0, Some((11, vec![SHIFT_KEY]))),
            (caps_locked, 'a', CONTROL, Some((38, vec![CONTROL_KEY]))),
            (second_layout, '@', 0, Some((24, vec![LEVEL_THREE_KEY]))),
            (second_layout, '"', 0, Some((11, vec![SHIFT_KEY]))),
            (second_layout, 'q', SHIFT, Some((24, vec![SHIFT_KEY]))),
        ] {
            assert_eq!(
                typed(settled, character, also_held),
                expected,
                "{character:?} with {also_held:#b} held on {settled:?}"
            );
        }
    }
}
