//! The numbers `ui tree` gives a window's elements, which the acting subcommands take.

use std::collections::HashMap;
use std::sync::Arc;

use assistd_accessibility::NodeRef;
use parking_lot::Mutex;

use super::windows::WindowTarget;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ViewedWindow {
    /// The id it was asked for by.
    pub(crate) target: WindowTarget,
    pub(crate) frame: NodeRef,
    /// The process it belongs to, where the compositor or its app says.
    pub(crate) pid: Option<u32>,
    pub(crate) app: String,
    pub(crate) title: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Shown {
    pub(crate) reference: NodeRef,
    /// Its role, and its name in quotes when it has one.
    pub(crate) label: String,
    /// What its line said after the label: the text it held when it is a field,
    /// after ` = ` and in quotes, then the states that held, in brackets.
    pub(crate) held: String,
    /// The index of the action that presses it; `None` when it has none.
    pub(crate) press: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Element {
    pub(crate) shown: Shown,
    pub(crate) window: Arc<ViewedWindow>,
}

/// What a number stands for.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Numbered {
    /// An element of the latest listing of its window.
    Listed(Element),
    /// An element the latest listing of its window no longer holds.
    Outdated(Arc<ViewedWindow>),
    /// Nothing: no listing gave the number out.
    Unused,
}

#[derive(Debug)]
struct Slot {
    element: Element,
    listed: bool,
}

#[derive(Debug, Default)]
struct Numbering {
    numbers: HashMap<NodeRef, u32>,
    /// The element numbered `n` is at `n - 1`.
    slots: Vec<Slot>,
}

/// The elements `ui tree` has numbered for one agent in one turn, from 1. An element
/// keeps its number for as long as it is listed. Clones share the numbers.
#[derive(Debug, Clone, Default)]
pub(crate) struct ListedElements(Arc<Mutex<Numbering>>);

impl ListedElements {
    /// Take `elements` as the latest listing of `window` in place of any earlier
    /// one, and return their numbers in order.
    pub(crate) fn relist(&self, window: &Arc<ViewedWindow>, elements: Vec<Shown>) -> Vec<u32> {
        let mut numbering = self.0.lock();
        let Numbering { numbers, slots } = &mut *numbering;
        for slot in slots.iter_mut() {
            slot.listed &= slot.element.window.frame != window.frame;
        }
        elements
            .into_iter()
            .map(|shown| {
                let next = u32::try_from(slots.len() + 1).unwrap_or(u32::MAX);
                let number = *numbers.entry(shown.reference.clone()).or_insert(next);
                let slot = Slot {
                    element: Element {
                        shown,
                        window: Arc::clone(window),
                    },
                    listed: true,
                };
                match slots.get_mut(number as usize - 1) {
                    Some(numbered) => *numbered = slot,
                    None => slots.push(slot),
                }
                number
            })
            .collect()
    }

    pub(crate) fn numbered(&self, number: u32) -> Numbered {
        let numbering = self.0.lock();
        let slot = (number as usize)
            .checked_sub(1)
            .and_then(|index| numbering.slots.get(index));
        match slot {
            Some(slot) if slot.listed => Numbered::Listed(slot.element.clone()),
            Some(slot) => Numbered::Outdated(Arc::clone(&slot.element.window)),
            None => Numbered::Unused,
        }
    }
}

#[cfg(test)]
mod tests {
    use assistd_accessibility::test_support::node_ref;

    use super::*;

    fn window(id: &str, frame: &str) -> Arc<ViewedWindow> {
        Arc::new(ViewedWindow {
            target: id.parse().expect("a window id"),
            frame: node_ref(":1.7", frame),
            pid: None,
            app: "firefox".into(),
            title: "Example".into(),
        })
    }

    fn element(path: &str) -> Shown {
        Shown {
            reference: node_ref(":1.7", path),
            label: format!("button \"{path}\""),
            held: String::new(),
            press: Some(0),
        }
    }

    #[test]
    fn a_number_is_good_only_while_its_element_is_in_the_latest_listing_of_its_window() {
        let listed = ListedElements::default();
        let browser = window("11", "/frame/1");
        let dialog = window("12", "/frame/2");

        let first = listed.relist(&browser, vec![element("/reload"), element("/back")]);
        assert_eq!(first, [1, 2]);
        assert_eq!(listed.relist(&dialog, vec![element("/ok")]), [3]);

        let reread = listed.relist(&browser, vec![element("/forward"), element("/reload")]);
        assert_eq!(reread, [4, 1], "an element still shown keeps its number");

        let Numbered::Listed(reload) = listed.numbered(1) else {
            panic!("still listed");
        };
        assert_eq!(reload.shown.reference, node_ref(":1.7", "/reload"));
        assert_eq!(listed.numbered(2), Numbered::Outdated(browser));
        assert!(
            matches!(listed.numbered(3), Numbered::Listed(_)),
            "another window's listing stands"
        );
        assert_eq!(listed.numbered(0), Numbered::Unused);
        assert_eq!(listed.numbered(5), Numbered::Unused);
    }
}
