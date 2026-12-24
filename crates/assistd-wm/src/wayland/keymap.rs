//! An XKB keymap read backwards, from a keysym to the key press that produces it, and
//! the text of a keymap made for the keysyms a layout lacks.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt::Write;

use xkbcommon::xkb;

/// The evdev codes of a private keymap's keys, in key order: the keys that type a
/// character on a keyboard, so a client that looks at the key itself sees none that
/// means more, as Escape or Enter would.
const PRIVATE_KEY_CODES: [u32; 47] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 30, 31,
    32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53,
];

/// An XKB keycode is the key's evdev code plus this.
const EVDEV_OFFSET: u32 = 8;

const RETURN: u32 = 0xff0d;
const TAB: u32 = 0xff09;

/// How many of the modifier masks that reach one level of a key are looked at.
const MASKS_PER_LEVEL: usize = 16;

/// One key press that produces a keysym: the key's evdev code, and the modifier mask and
/// layout it is pressed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Stroke {
    pub(super) key: u32,
    pub(super) modifiers: u32,
    pub(super) layout: u32,
}

/// How a stroke compares with another for the same keysym; the lowest is kept.
type Rank = (u32, u32, u32);

/// For each keysym a keymap can produce, the simplest key press that does, with the
/// keymap's masks for the modifiers a chord holds.
#[derive(Debug)]
pub(super) struct Layout {
    strokes: HashMap<u32, Stroke>,
    pub(super) ctrl: u32,
    pub(super) alt: u32,
    pub(super) shift: u32,
}

impl Layout {
    /// `None` when `keymap` is not the text of an XKB keymap.
    pub(super) fn compile(keymap: &str) -> Option<Self> {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        let keymap = xkb::Keymap::new_from_string(
            &context,
            keymap.to_owned(),
            xkb::KEYMAP_FORMAT_TEXT_V1,
            xkb::KEYMAP_COMPILE_NO_FLAGS,
        )?;
        Some(Self::of(&keymap))
    }

    fn of(keymap: &xkb::Keymap) -> Self {
        let locks = mask(keymap, xkb::MOD_NAME_CAPS) | mask(keymap, xkb::MOD_NAME_NUM);
        let mut ranked: HashMap<u32, (Rank, Stroke)> = HashMap::new();
        keymap.key_for_each(|keymap, keycode| {
            let Some(key) = keycode.raw().checked_sub(EVDEV_OFFSET) else {
                return;
            };
            for layout in 0..keymap.num_layouts_for_key(keycode) {
                for level in 0..keymap.num_levels_for_key(keycode, layout) {
                    let &[keysym] = keymap.key_get_syms_by_level(keycode, layout, level) else {
                        continue;
                    };
                    let Some(modifiers) = level_modifiers(keymap, keycode, layout, level, locks)
                    else {
                        continue;
                    };
                    let rank = (layout, modifiers.count_ones(), level);
                    let stroke = Stroke {
                        key,
                        modifiers,
                        layout,
                    };
                    match ranked.entry(keysym.raw()) {
                        Entry::Vacant(first) => {
                            first.insert((rank, stroke));
                        }
                        Entry::Occupied(mut kept) if rank < kept.get().0 => {
                            kept.insert((rank, stroke));
                        }
                        Entry::Occupied(_) => {}
                    }
                }
            }
        });
        Self {
            strokes: ranked
                .into_iter()
                .map(|(keysym, (_, stroke))| (keysym, stroke))
                .collect(),
            ctrl: mask(keymap, xkb::MOD_NAME_CTRL),
            alt: mask(keymap, xkb::MOD_NAME_ALT),
            shift: mask(keymap, xkb::MOD_NAME_SHIFT),
        }
    }

    pub(super) fn stroke(&self, keysym: u32) -> Option<Stroke> {
        self.strokes.get(&keysym).copied()
    }
}

/// The mask of the modifier `name`; no bit when the keymap has none of that name.
fn mask(keymap: &xkb::Keymap, name: &str) -> u32 {
    1_u32
        .checked_shl(keymap.mod_get_index(name))
        .unwrap_or_default()
}

/// The modifier mask with the fewest modifiers that brings `keycode` to `level`, one
/// without a lock when there is one; `None` when no mask does.
fn level_modifiers(
    keymap: &xkb::Keymap,
    keycode: xkb::Keycode,
    layout: u32,
    level: u32,
    locks: u32,
) -> Option<u32> {
    let mut masks = [0; MASKS_PER_LEVEL];
    let found = keymap.key_get_mods_for_level(keycode, layout, level, &mut masks);
    masks
        .into_iter()
        .take(found)
        .min_by_key(|mask| (mask & locks != 0, mask.count_ones()))
}

/// The text of the keymap the environment's layout names compile to, as a compositor
/// that is given no layout uses it; `None` when they do not compile.
pub(super) fn default_keymap() -> Option<String> {
    let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
    let keymap =
        xkb::Keymap::new_from_names(&context, "", "", "", "", None, xkb::KEYMAP_COMPILE_NO_FLAGS)?;
    Some(keymap.get_as_string(xkb::KEYMAP_FORMAT_TEXT_V1))
}

/// The keysym each character of `text` is typed as: Enter for a line feed, Tab for a tab.
///
/// # Errors
/// The first character no key types, as another control character.
pub(super) fn text_keysyms(text: &str) -> Result<Vec<u32>, char> {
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
pub(super) fn character_keysym(character: char) -> u32 {
    xkb::utf32_to_keysym(u32::from(character)).raw()
}

/// A stretch of text typed through one private keymap: the keysyms its keys produce, in
/// key order, and the key pressed for each character in turn.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct PrivateRun {
    pub(super) keysyms: Vec<u32>,
    pub(super) strokes: Vec<Stroke>,
}

/// `keysyms` as runs that each fit one private keymap. The first goes on from `loaded`,
/// the keysyms of the keymap a keyboard already holds, whose keys keep their keysyms.
pub(super) fn private_runs(keysyms: &[u32], loaded: &[u32]) -> Vec<PrivateRun> {
    let mut runs = Vec::new();
    let mut run = PrivateRun {
        keysyms: loaded.to_vec(),
        strokes: Vec::new(),
    };
    for &keysym in keysyms {
        let held = run.keysyms.iter().position(|held| *held == keysym);
        let index = held.unwrap_or_else(|| {
            if run.keysyms.len() >= PRIVATE_KEY_CODES.len() {
                let full = std::mem::take(&mut run);
                runs.extend(Some(full).filter(|full| !full.strokes.is_empty()));
            }
            run.keysyms.push(keysym);
            run.keysyms.len() - 1
        });
        run.strokes.push(Stroke {
            key: PRIVATE_KEY_CODES[index],
            modifiers: 0,
            layout: 0,
        });
    }
    runs.extend(Some(run).filter(|last| !last.strokes.is_empty()));
    runs
}

/// The text of a keymap whose first keys of [`PRIVATE_KEY_CODES`] each produce one of
/// `keysyms` at every modifier state. It names nothing outside itself, so a client
/// compiles it without the system's keyboard data.
pub(super) fn private_keymap(keysyms: &[u32]) -> String {
    let mut keycodes = String::new();
    let mut symbols = String::new();
    for (index, (keysym, code)) in keysyms.iter().zip(PRIVATE_KEY_CODES).enumerate() {
        let keycode = code + EVDEV_OFFSET;
        let _ = writeln!(keycodes, "<K{index}> = {keycode};");
        let _ = writeln!(symbols, "key <K{index}> {{ [ {keysym:#x} ] }};");
    }
    format!(
        "xkb_keymap {{\n\
         xkb_keycodes \"assistd\" {{\nminimum = 8;\nmaximum = 255;\n{keycodes}}};\n\
         xkb_types \"assistd\" {{\n\
         type \"ONE_LEVEL\" {{ modifiers = none; level_name[Level1] = \"Any\"; }};\n}};\n\
         xkb_compatibility \"assistd\" {{ }};\n\
         xkb_symbols \"assistd\" {{\n{symbols}}};\n\
         }};\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO_KEYS: &str = r#"xkb_keymap {
        xkb_keycodes { minimum = 8; maximum = 255; <AE01> = 10; <AC01> = 38; <AC02> = 39; };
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
                map[Lock] = Level2;
                map[Shift] = Level2;
                level_name[Level1] = "Base";
                level_name[Level2] = "Caps";
            };
        };
        xkb_compatibility { };
        xkb_symbols {
            key <AE01> { type = "TWO_LEVEL", symbols[Group1] = [ 1, exclam ] };
            key <AC01> { type = "ALPHABETIC", symbols[Group1] = [ a, A ] };
            key <AC02> { type = "TWO_LEVEL", symbols[Group1] = [ s, exclam ] };
        };
    };"#;

    fn stroke_for(layout: &Layout, character: char) -> Option<Stroke> {
        layout.stroke(character_keysym(character))
    }

    #[test]
    fn a_keysym_is_typed_by_its_first_key_with_the_fewest_modifiers_and_no_lock() {
        let layout = Layout::compile(TWO_KEYS).expect("the keymap compiles");
        let pressed = |key, modifiers| {
            Some(Stroke {
                key,
                modifiers,
                layout: 0,
            })
        };
        assert_eq!((layout.shift, layout.ctrl, layout.alt), (1, 4, 8));
        assert_eq!(stroke_for(&layout, 'a'), pressed(30, 0));
        assert_eq!(stroke_for(&layout, 'A'), pressed(30, layout.shift));
        assert_eq!(stroke_for(&layout, '!'), pressed(2, layout.shift));
        assert_eq!(stroke_for(&layout, 'é'), None);
        assert!(Layout::compile("not a keymap").is_none());
    }

    #[test]
    fn a_private_keymap_compiles_alone_and_types_each_keysym_with_no_modifier() {
        let keysyms = text_keysyms("é😀\nя\té").expect("typable text");
        let [run] = private_runs(&keysyms, &[])
            .try_into()
            .expect("one run for five keysyms");
        assert_eq!(run.keysyms.len(), 5, "é is one key");
        assert_eq!(run.strokes.first(), run.strokes.last());

        let layout = Layout::compile(&private_keymap(&run.keysyms)).expect("the keymap compiles");
        for (keysym, stroke) in keysyms.iter().zip(&run.strokes) {
            assert_eq!(layout.stroke(*keysym), Some(*stroke), "{keysym:#x}");
            assert_eq!(stroke.modifiers, 0);
        }
        assert_eq!(layout.stroke(RETURN).map(|stroke| stroke.key), Some(4));
        assert_eq!(text_keysyms("a\u{7}b"), Err('\u{7}'));
    }

    #[test]
    fn a_run_goes_on_from_the_loaded_keymap_until_its_keys_run_out() {
        let keys = PRIVATE_KEY_CODES.len();
        let loaded = [0x2000, 0x2001];
        let text: Vec<u32> = [0x2001]
            .into_iter()
            .chain(0x1000..)
            .take(keys + 1)
            .collect();

        let runs = private_runs(&text, &loaded);

        let sizes: Vec<usize> = runs.iter().map(|run| run.keysyms.len()).collect();
        assert_eq!(
            sizes,
            [keys, 2],
            "two keys were taken, so two of the 47 new keysyms overflow"
        );
        assert_eq!(
            runs[0].keysyms[..2],
            loaded,
            "a loaded key keeps its keysym"
        );
        assert_eq!(runs[0].strokes[0].key, PRIVATE_KEY_CODES[1]);
        assert_eq!(runs[1].strokes[0].key, PRIVATE_KEY_CODES[0]);
        assert!(Layout::compile(&private_keymap(&runs[0].keysyms)).is_some());

        let full: Vec<u32> = (0x3000..).take(keys).collect();
        let [fresh] = private_runs(&[0x4000], &full)
            .try_into()
            .expect("a full keymap that types nothing is no run");
        assert_eq!(fresh.keysyms, [0x4000]);
    }
}
