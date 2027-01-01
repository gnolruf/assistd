//! HTML parsing that stops at a page too complex to render.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::time::{Duration, Instant};

use html2text::{Element, Handle, RcDom};
use html5ever::interface::{ElementFlags, NodeOrText, QuirksMode, TreeSink};
use html5ever::tendril::{StrTendril, TendrilSink};
use html5ever::tree_builder::TreeBuilderOpts;
use html5ever::{Attribute, ExpandedName, ParseOpts, QualName, parse_document};

use super::grid::{MAX_TABLE_CELLS, TooManyCells};
use super::layout::MAX_RENDERED_BYTES;
use super::readable::node_key;

/// Elements and comments a page may hold.
const MAX_NODES: usize = 200_000;

/// Memory the attributes of a page may take. The parser copies a tag's attributes each time it
/// reopens the tag, so they can far outgrow the page.
const MAX_ATTRIBUTE_BYTES: usize = 64 * MIB;

const MIB: usize = 1024 * 1024;

/// Indented elements that may sit inside each other. Each one repeats its indent on every line
/// it holds, so nesting multiplies the rendered text.
const MAX_INDENTS: usize = 25;

/// Elements html2text renders indented or in columns.
const INDENTING_TAGS: [&str; 11] = [
    "blockquote",
    "ul",
    "ol",
    "dd",
    "table",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
];

const PARSE_TIMEOUT: Duration = Duration::from_secs(5);

/// Most bytes parsed between two checks of the limits.
const PIECE_MAX: usize = 1024;

/// A page was given up on before it was rendered.
#[derive(Debug, thiserror::Error)]
pub(in crate::commands::web) enum TooComplex {
    #[error("page holds more than {MAX_NODES} HTML elements")]
    Nodes,
    #[error("page nests more than {MAX_INDENTS} lists, quotes, headings or tables in each other")]
    Nesting,
    #[error("page's HTML attributes take more than {} MB", MAX_ATTRIBUTE_BYTES / MIB)]
    Attributes,
    #[error("page's tables hold more than {MAX_TABLE_CELLS} cells")]
    TableCells,
    #[error("page would render to more than {} MB of text", MAX_RENDERED_BYTES / MIB)]
    Rendered,
    #[error("page has too many blocks for its long runs of blank lines")]
    BlankLines,
    #[error("page took longer than {} s to parse", PARSE_TIMEOUT.as_secs())]
    Time,
}

impl From<TooManyCells> for TooComplex {
    fn from(_: TooManyCells) -> Self {
        Self::TableCells
    }
}

/// A text node, and a copy of its text. html2text does not export its `Text` variant.
struct TextNode {
    text: String,
    /// Keeps the node's address from being reused while the address is its key.
    _node: Handle,
}

/// The text of every text node, by node.
type Texts = HashMap<*const (), TextNode>;

/// A page's document tree, with its text within reach.
pub(super) struct ParsedPage {
    dom: RcDom,
    texts: Texts,
}

impl ParsedPage {
    pub(super) fn document(&self) -> &Handle {
        &self.dom.document
    }

    /// The text `node` holds, or `None` when it is not a text node.
    pub(super) fn text_of(&self, node: &Handle) -> Option<&str> {
        let found = self.texts.get(&node_key(node))?;
        Some(&found.text)
    }
}

/// `html` as a document tree, or why it is too complex to be one.
pub(super) fn parse(html: &str) -> Result<ParsedPage, TooComplex> {
    let options = ParseOpts {
        tree_builder: TreeBuilderOpts {
            scripting_enabled: false,
            ..TreeBuilderOpts::default()
        },
        ..ParseOpts::default()
    };
    let mut parser = parse_document(CountingDom::default(), options);
    let started = Instant::now();
    let mut rest = html;
    while !rest.is_empty() {
        let (piece, after) = split_piece(rest);
        parser.process(StrTendril::from_slice(piece));
        parser.tokenizer.sink.sink.check_size()?;
        if started.elapsed() > PARSE_TIMEOUT {
            return Err(TooComplex::Time);
        }
        rest = after;
    }
    Ok(parser.finish())
}

/// Fails when elements that indent their text are nested too deeply below `root`.
pub(super) fn check_nesting(root: &Handle) -> Result<(), TooComplex> {
    let mut pending = vec![(root.clone(), 0)];
    while let Some((node, outer)) = pending.pop() {
        let indents = outer + usize::from(is_indenting(&node));
        if indents > MAX_INDENTS {
            return Err(TooComplex::Nesting);
        }
        let children = node.children.borrow();
        pending.extend(children.iter().map(|child| (child.clone(), indents)));
    }
    Ok(())
}

fn is_indenting(node: &Handle) -> bool {
    matches!(&node.data, Element { name, .. } if INDENTING_TAGS.contains(&&*name.local))
}

/// The start of `html` up to its first `>`, and what follows. A piece completes at most one
/// tag, since a single tag can reopen every formatting element before it.
fn split_piece(html: &str) -> (&str, &str) {
    let longest = &html[..html.floor_char_boundary(PIECE_MAX)];
    let end = longest.find('>').map_or(longest.len(), |at| at + 1);
    html.split_at(end)
}

fn appended_text(child: &NodeOrText<Handle>) -> Option<StrTendril> {
    match child {
        NodeOrText::AppendText(text) => Some(text.clone()),
        NodeOrText::AppendNode(_) => None,
    }
}

fn previous_sibling(node: &Handle) -> Option<Handle> {
    let parent = node.get_parent()?;
    let siblings = parent.children.borrow();
    let at = siblings
        .iter()
        .position(|sibling| Rc::ptr_eq(sibling, node))?;
    siblings.get(at.checked_sub(1)?).cloned()
}

fn attribute_bytes(attribute: &Attribute) -> usize {
    size_of::<Attribute>() + attribute.value.len()
}

/// An [`RcDom`] under construction that counts the elements, comments and attributes created for it.
#[derive(Default)]
struct CountingDom {
    dom: RcDom,
    created: Cell<usize>,
    attribute_bytes: Cell<usize>,
    texts: RefCell<Texts>,
}

impl CountingDom {
    fn check_size(&self) -> Result<(), TooComplex> {
        if self.created.get() > MAX_NODES {
            return Err(TooComplex::Nodes);
        }
        if self.attribute_bytes.get() > MAX_ATTRIBUTE_BYTES {
            return Err(TooComplex::Attributes);
        }
        Ok(())
    }

    /// Adds `text` to what is kept for `node`, which the same text was just added to.
    fn keep_text(&self, node: &Handle, text: &str) {
        self.texts
            .borrow_mut()
            .entry(node_key(node))
            .or_insert_with(|| TextNode {
                text: String::new(),
                _node: node.clone(),
            })
            .text
            .push_str(text);
    }

    fn count(&self, node: Handle) -> Handle {
        self.created.update(|created| created + 1);
        node
    }
}

impl TreeSink for CountingDom {
    type Handle = Handle;
    type Output = ParsedPage;
    type ElemName<'a> = ExpandedName<'a>;

    fn finish(self) -> ParsedPage {
        ParsedPage {
            dom: self.dom,
            texts: self.texts.into_inner(),
        }
    }

    fn parse_error(&self, _message: Cow<'static, str>) {}

    fn get_document(&self) -> Handle {
        self.dom.get_document()
    }

    fn elem_name<'a>(&'a self, target: &'a Handle) -> ExpandedName<'a> {
        self.dom.elem_name(target)
    }

    fn create_element(&self, name: QualName, attrs: Vec<Attribute>, flags: ElementFlags) -> Handle {
        let bytes: usize = attrs.iter().map(attribute_bytes).sum();
        self.attribute_bytes.update(|total| total + bytes);
        self.count(self.dom.create_element(name, attrs, flags))
    }

    fn create_comment(&self, text: StrTendril) -> Handle {
        self.count(self.dom.create_comment(text))
    }

    fn create_pi(&self, target: StrTendril, data: StrTendril) -> Handle {
        self.count(self.dom.create_pi(target, data))
    }

    fn append(&self, parent: &Handle, child: NodeOrText<Handle>) {
        let text = appended_text(&child);
        self.dom.append(parent, child);
        if let (Some(text), Some(node)) = (text, parent.children.borrow().last()) {
            self.keep_text(node, &text);
        }
    }

    fn append_based_on_parent_node(
        &self,
        element: &Handle,
        prev_element: &Handle,
        child: NodeOrText<Handle>,
    ) {
        if element.get_parent().is_some() {
            self.append_before_sibling(element, child);
        } else {
            self.append(prev_element, child);
        }
    }

    fn append_doctype_to_document(
        &self,
        name: StrTendril,
        public_id: StrTendril,
        system_id: StrTendril,
    ) {
        self.dom
            .append_doctype_to_document(name, public_id, system_id);
    }

    fn get_template_contents(&self, target: &Handle) -> Handle {
        self.dom.get_template_contents(target)
    }

    fn same_node(&self, left: &Handle, right: &Handle) -> bool {
        self.dom.same_node(left, right)
    }

    fn set_quirks_mode(&self, mode: QuirksMode) {
        self.dom.set_quirks_mode(mode);
    }

    fn append_before_sibling(&self, sibling: &Handle, new_node: NodeOrText<Handle>) {
        let text = appended_text(&new_node);
        self.dom.append_before_sibling(sibling, new_node);
        if let (Some(text), Some(node)) = (text, previous_sibling(sibling)) {
            self.keep_text(&node, &text);
        }
    }

    fn add_attrs_if_missing(&self, target: &Handle, attrs: Vec<Attribute>) {
        self.dom.add_attrs_if_missing(target, attrs);
    }

    fn remove_from_parent(&self, target: &Handle) {
        self.dom.remove_from_parent(target);
    }

    fn reparent_children(&self, node: &Handle, new_parent: &Handle) {
        self.dom.reparent_children(node, new_parent);
    }

    fn is_mathml_annotation_xml_integration_point(&self, target: &Handle) -> bool {
        self.dom.is_mathml_annotation_xml_integration_point(target)
    }
}
