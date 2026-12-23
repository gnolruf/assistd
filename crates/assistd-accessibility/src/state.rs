//! The states of a node, in AT-SPI's numbering, and the set a node reports.

use crate::named::named_enum;

named_enum! {
    /// One thing that can be true of a node. Its number is its bit in a
    /// [`StateSet`].
    pub enum State {
        Active = 1, "active";
        Armed = 2, "armed";
        Busy = 3, "busy";
        Checked = 4, "checked";
        Collapsed = 5, "collapsed";
        Defunct = 6, "defunct";
        Editable = 7, "editable";
        Enabled = 8, "enabled";
        Expandable = 9, "expandable";
        Expanded = 10, "expanded";
        Focusable = 11, "focusable";
        Focused = 12, "focused";
        HasTooltip = 13, "has tooltip";
        Horizontal = 14, "horizontal";
        Iconified = 15, "iconified";
        Modal = 16, "modal";
        MultiLine = 17, "multi line";
        Multiselectable = 18, "multiselectable";
        Opaque = 19, "opaque";
        Pressed = 20, "pressed";
        Resizable = 21, "resizable";
        Selectable = 22, "selectable";
        Selected = 23, "selected";
        Sensitive = 24, "sensitive";
        Showing = 25, "showing";
        SingleLine = 26, "single line";
        Stale = 27, "stale";
        Transient = 28, "transient";
        Vertical = 29, "vertical";
        Visible = 30, "visible";
        ManagesDescendants = 31, "manages descendants";
        Indeterminate = 32, "indeterminate";
        Required = 33, "required";
        Truncated = 34, "truncated";
        Animated = 35, "animated";
        InvalidEntry = 36, "invalid entry";
        SupportsAutocompletion = 37, "supports autocompletion";
        SelectableText = 38, "selectable text";
        IsDefault = 39, "is default";
        Visited = 40, "visited";
        Checkable = 41, "checkable";
        HasPopup = 42, "has popup";
        ReadOnly = 43, "read only";
    }
}

/// The states that hold for a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct StateSet(u64);

impl StateSet {
    pub fn contains(self, state: State) -> bool {
        self.0 & bit(state) != 0
    }

    /// The states in the set, in AT-SPI's order.
    pub fn iter(self) -> impl Iterator<Item = State> {
        State::ALL
            .iter()
            .copied()
            .filter(move |state| self.contains(*state))
    }

    /// The set `GetState` answers with: 32-bit words, lowest bits first.
    /// Words past the second are ignored.
    pub(crate) fn from_wire(words: &[u32]) -> Self {
        let word = |index: usize| words.get(index).copied().map_or(0, u64::from);
        Self(word(0) | word(1) << 32)
    }
}

impl FromIterator<State> for StateSet {
    fn from_iter<I: IntoIterator<Item = State>>(states: I) -> Self {
        Self(states.into_iter().fold(0, |bits, state| bits | bit(state)))
    }
}

fn bit(state: State) -> u64 {
    1 << (state as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_words_decode_to_the_states_whose_bits_are_set() {
        let dialog = StateSet::from_wire(&[1_124_139_008, 1 << 9]);
        assert_eq!(
            dialog.iter().collect::<Vec<_>>(),
            [
                State::Modal,
                State::Sensitive,
                State::Showing,
                State::Visible,
                State::Checkable
            ]
        );
        assert_eq!(StateSet::from_wire(&[]), StateSet::default());
    }
}
