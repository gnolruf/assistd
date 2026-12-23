//! The text an element holds, as it names an element that has no name and as
//! `ui text` prints it.

use std::collections::HashMap;

use assistd_accessibility::{EMBEDDED_PLACEHOLDER, Embedded, Node, NodeRef, State, Tree};
use assistd_utils::text::collapse_whitespace;

use super::lines::is_named;

/// The text read of an element, with the elements the app says its placeholders
/// stand for; a placeholder the app names no element for stands for nothing.
#[derive(Debug, Clone, Default)]
pub(super) struct HeldText {
    pub(super) text: String,
    pub(super) embedded: Vec<Embedded>,
}

impl HeldText {
    /// How many placeholders `text` has.
    pub(super) fn placeholders(text: &str) -> usize {
        text.chars()
            .filter(|character| *character == EMBEDDED_PLACEHOLDER)
            .count()
    }
}

/// Whether `node`'s text is read to stand where a name would: it has no name, and
/// its text is not a field's content. Firefox names no paragraph.
pub(super) fn is_read_for_text(node: &Node) -> bool {
    !is_named(node) && node.offers.text && !node.states.contains(State::Editable)
}

/// Whether `node` is one a listing names by its text.
pub(super) fn is_named_by_text(node: &Node) -> bool {
    node.states.contains(State::Showing) && is_read_for_text(node)
}

/// The text of each element of `tree` that `held` has the text of, on one line, with
/// the text of each element embedded in it, or else that element's name, in place
/// of its placeholder.
pub(super) fn whole_texts(tree: &Tree, held: &[Option<HeldText>]) -> Vec<Option<String>> {
    let index_of: HashMap<&NodeRef, usize> = tree
        .nodes
        .iter()
        .enumerate()
        .map(|(index, element)| (&element.node.reference, index))
        .collect();
    let mut whole: Vec<Option<String>> = vec![None; tree.nodes.len()];
    for (index, held) in held.iter().enumerate().rev() {
        let Some(held) = held else { continue };
        let filled = with_embedded(held, |embedded| {
            let element = *index_of.get(&embedded.node)?;
            let text = whole[element].as_deref();
            Some(text.unwrap_or(&tree.nodes[element].node.name))
        });
        whole[index] = Some(filled);
    }
    whole
}

/// Name each element of `tree` that `held` has the text of by its whole text, when
/// some of that text is its own and neither the element around it nor one inside it
/// already has it as its name.
pub(super) fn name_by_text(tree: &mut Tree, held: &[Option<HeldText>]) {
    let embedded = embedded_elements(tree);
    let whole = whole_texts(tree, held);
    let is_name_of =
        |text: &str, element: usize| collapse_whitespace(&tree.nodes[element].node.name) == text;
    let names: Vec<(usize, String)> = whole
        .into_iter()
        .enumerate()
        .filter_map(|(index, text)| Some((index, text?)))
        .filter(|(index, text)| {
            let around = tree.nodes[*index].parent;
            held[*index].as_ref().is_some_and(has_text_of_its_own)
                && !around.is_some_and(|around| is_name_of(text, around))
                && !embedded[*index]
                    .iter()
                    .any(|&inside| is_name_of(text, inside))
        })
        .collect();
    for (index, name) in names {
        tree.nodes[index].node.name = name;
    }
}

/// The elements directly inside each element of `tree`, in document order.
fn embedded_elements(tree: &Tree) -> Vec<Vec<usize>> {
    let mut embedded = vec![Vec::new(); tree.nodes.len()];
    for (index, element) in tree.nodes.iter().enumerate() {
        if let Some(parent) = element.parent {
            embedded[parent].push(index);
        }
    }
    embedded
}

/// The text of `held` on one line, each placeholder replaced by what `text_of` gives
/// for the element embedded there, or by nothing; two placeholders with nothing
/// between them are set a space apart.
fn with_embedded<'a>(held: &HeldText, text_of: impl Fn(&Embedded) -> Option<&'a str>) -> String {
    let mut filled = String::with_capacity(held.text.len());
    let mut follows_placeholder = false;
    for (at, character) in held.text.chars().enumerate() {
        let is_placeholder = character == EMBEDDED_PLACEHOLDER;
        if is_placeholder && follows_placeholder {
            filled.push(' ');
        }
        if is_placeholder {
            let embedded = held.embedded.iter().find(|embedded| embedded.at == at);
            filled.push_str(embedded.and_then(&text_of).unwrap_or_default());
        } else {
            filled.push(character);
        }
        follows_placeholder = is_placeholder;
    }
    collapse_whitespace(&filled)
}

/// Whether `held` says something beside the elements embedded in it; a separator
/// such as `|` or `·` between two links says nothing.
fn has_text_of_its_own(held: &HeldText) -> bool {
    held.text.chars().any(char::is_alphanumeric)
}

#[cfg(test)]
mod tests {
    use assistd_accessibility::test_support::node_ref;
    use assistd_accessibility::{Offers, Role, StateSet, TreeNode};

    use super::*;

    fn reference(index: usize) -> NodeRef {
        node_ref(":1.7", &format!("/org/a11y/atspi/accessible/{index}"))
    }

    fn page(elements: &[(Role, &str, Option<usize>)]) -> Tree {
        let nodes = elements.iter().enumerate().map(|(index, element)| {
            let &(role, name, parent) = element;
            let node = Node {
                reference: reference(index),
                role,
                name: name.into(),
                states: StateSet::from_iter([State::Showing]),
                actions: Vec::new(),
                offers: Offers {
                    text: true,
                    ..Offers::default()
                },
            };
            TreeNode { node, parent }
        });
        Tree {
            nodes: nodes.collect(),
            stopped: None,
            unreadable: 0,
        }
    }

    fn held(text: &str, embedded: &[(usize, usize)]) -> Option<HeldText> {
        let embedded = embedded.iter().map(|&(at, element)| Embedded {
            node: reference(element),
            at,
        });
        Some(HeldText {
            text: text.into(),
            embedded: embedded.collect(),
        })
    }

    #[test]
    fn an_element_without_a_name_is_named_by_its_text_with_what_is_embedded_in_it() {
        let mut page = page(&[
            (Role::DocumentWeb, "Order form", None),
            (Role::Section, "", Some(0)),
            (Role::Paragraph, "", Some(1)),
            (Role::Section, "", Some(2)),
            (Role::Link, "terms", Some(3)),
            (Role::Paragraph, "", Some(1)),
            (Role::Link, "Help", Some(5)),
            (Role::Link, "Contact", Some(5)),
            (Role::Link, "History", Some(0)),
            (Role::Section, "", Some(8)),
            (Role::Paragraph, "", Some(0)),
            (Role::Static, "Ask for", Some(10)),
            (Role::Link, "help", Some(10)),
            (Role::Static, "first.", Some(10)),
            (Role::Paragraph, "", Some(0)),
            (Role::Static, "Sent.", Some(14)),
        ]);
        let held = [
            None,
            held("\u{FFFC}\u{FFFC}", &[(0, 2), (1, 5)]),
            held("Read the \u{FFFC}\nbefore \u{FFFC}you order.", &[(9, 3)]),
            held("\u{FFFC}", &[(0, 4)]),
            None,
            held("\u{FFFC} | \u{FFFC}", &[(0, 6), (4, 7)]),
            None,
            None,
            None,
            held("History", &[]),
            held("Ask for \u{FFFC} first.", &[(8, 12)]),
            None,
            None,
            None,
            held("Sent.", &[]),
            None,
        ];

        let whole = whole_texts(&page, &held);
        name_by_text(&mut page, &held);
        let names: Vec<&str> = page
            .nodes
            .iter()
            .map(|element| element.node.name.as_str())
            .collect();

        assert_eq!(
            whole[1].as_deref(),
            Some("Read the terms before you order. Help | Contact")
        );
        assert_eq!(
            names,
            [
                "Order form",
                "",
                "Read the terms before you order.",
                "",
                "terms",
                "",
                "Help",
                "Contact",
                "History",
                "",
                "Ask for help first.",
                "Ask for",
                "help",
                "first.",
                "",
                "Sent.",
            ]
        );
    }
}
