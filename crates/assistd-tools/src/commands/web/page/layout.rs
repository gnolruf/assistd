//! Estimates the text html2text would lay a page out as, without laying it out.

use std::ops::Range;

use html2text::{Comment, Handle};
use unicode_width::UnicodeWidthStr;

use super::bounded::{ParsedPage, TooComplex};
use super::grid::{CellBudget, Grid, Span, TooManyCells};
use super::readable::{attribute, tag};
use super::{LinkDecorator, TEXT_WIDTH};

/// Text a page may render to, its padding and [`LINE_COST`] included.
pub(super) const MAX_RENDERED_BYTES: usize = 32 * 1024 * 1024;

/// Bytes each rendered line counts for besides its text, for what html2text keeps per line.
const LINE_COST: usize = 32;

/// Steps html2text may take over blank lines. Each block it starts looks through all the blank
/// lines that open the text around it.
const MAX_BLANK_LINE_STEPS: usize = 1_000_000_000;

/// Elements html2text leaves out with everything in them.
const UNRENDERED_TAGS: [&str; 6] = ["head", "script", "style", "link", "meta", "hr"];

/// Columns a tab in preformatted text can take.
const TAB_WIDTH: usize = 8;

/// Columns html2text keeps free for text, however narrow its place is.
const MIN_TEXT_WIDTH: usize = 3;

/// Columns html2text reserves for a link besides its text.
const LINK_WIDTH: usize = 5;

/// Fails when laying out `root`, a node of `page`, with the links `links` prints would take too
/// much time or memory.
pub(super) fn check_rendered_size(
    page: &ParsedPage,
    root: &Handle,
    links: &LinkDecorator,
) -> Result<(), TooComplex> {
    let mut layout = Layout::of(page, root, links);
    if layout.blank_lines.steps() > MAX_BLANK_LINE_STEPS {
        return Err(TooComplex::BlankLines);
    }
    layout.measure()?;
    layout.set_widths();
    if layout.rendered_bytes() > MAX_RENDERED_BYTES {
        return Err(TooComplex::Rendered);
    }
    Ok(())
}

/// What html2text bases a column's width on.
#[derive(Clone, Copy, Debug, Default)]
struct Needs {
    /// Columns the text takes on one line, links counted without their URLs.
    size: usize,
    min_width: usize,
}

impl Needs {
    fn add(&mut self, below: Self) {
        self.size += below.size;
        self.min_width = self.min_width.max(below.min_width);
    }

    fn widen(&mut self, other: Self) {
        self.size = self.size.max(other.size);
        self.min_width = self.min_width.max(other.min_width);
    }

    fn per_column(self, columns: usize) -> Self {
        Self {
            size: self.size / columns,
            min_width: self.min_width / columns,
        }
    }
}

/// Text that flows between the edges of one area.
#[derive(Debug, Default)]
struct Flow {
    bytes: usize,
    columns: usize,
    breaks: usize,
}

/// Rendered lines, and the bytes of text and of padding on them.
#[derive(Clone, Copy, Debug, Default)]
struct Rendered {
    lines: usize,
    text: usize,
    padding: usize,
}

impl Rendered {
    fn add(&mut self, other: Self) {
        self.lines += other.lines;
        self.text += other.text;
        self.padding += other.padding;
    }
}

#[derive(Debug)]
enum AreaKind {
    Indented(usize),
    Table {
        rows: Vec<usize>,
        columns: Vec<Needs>,
    },
    Row {
        cells: Vec<usize>,
        side_by_side: bool,
    },
    Cell {
        span: Span,
        columns: Range<usize>,
    },
}

/// A part of the page with a width of its own.
#[derive(Debug)]
struct Area {
    kind: AreaKind,
    parent: usize,
    flow: Flow,
    needs: Needs,
    width: usize,
}

impl Area {
    fn new(kind: AreaKind, parent: usize) -> Self {
        Self {
            kind,
            parent,
            flow: Flow::default(),
            needs: Needs::default(),
            width: TEXT_WIDTH,
        }
    }

    fn indent(&self) -> usize {
        match self.kind {
            AreaKind::Indented(indent) => indent,
            _ => 0,
        }
    }

    /// Adds `text`, struck out `strikes` times over.
    fn add_text(&mut self, text: &str, strikes: usize, preformatted: bool) {
        let size = collapsed_width(text);
        self.needs.add(Needs {
            size,
            min_width: size.min(MIN_TEXT_WIDTH),
        });
        let strike_bytes = '\u{336}'.len_utf8() * strikes * text.chars().count();
        self.flow.bytes += text.len() + strike_bytes;
        if preformatted {
            let tab_columns = TAB_WIDTH * text.matches('\t').count();
            self.flow.bytes += tab_columns;
            self.flow.columns += text.width() + tab_columns;
            self.flow.breaks += text.matches('\n').count();
        } else {
            self.flow.columns += size;
        }
    }

    /// Adds the URL printed after a link, when it has one.
    fn add_link(&mut self, url: Option<&str>) {
        self.needs.add(Needs {
            size: LINK_WIDTH,
            min_width: LINK_WIDTH,
        });
        let printed = url.map_or(0, |url| url.len() + " ()".len());
        self.flow.bytes += printed;
        self.flow.columns += printed;
    }

    /// The area's own text, wrapped. A word too long for the rest of its line starts a new one,
    /// so lines can be half empty.
    fn own_lines(&self) -> Rendered {
        let in_cell = usize::from(matches!(self.kind, AreaKind::Cell { .. }));
        Rendered {
            lines: in_cell + self.flow.breaks + 2 * self.flow.columns / self.width.max(1),
            text: self.flow.bytes,
            padding: 0,
        }
    }
}

/// The blank lines of a page, and the blocks that may have to look through them.
#[derive(Debug, Default)]
struct BlankLines {
    run: usize,
    longest_run: usize,
    blocks: usize,
}

impl BlankLines {
    fn add(&mut self, lines: usize) {
        self.run += lines;
        self.longest_run = self.longest_run.max(self.run);
    }

    /// Ends the run at `text` unless that is blank too.
    fn pass_text(&mut self, text: &str, preformatted: bool) {
        if !text.trim().is_empty() {
            self.run = 0;
        }
        if preformatted {
            self.add(text.matches('\n').count());
        }
    }

    fn steps(&self) -> usize {
        self.longest_run.saturating_mul(self.blocks)
    }
}

/// A node still to be added to a [`Layout`], and what applies to the text in it.
struct Unplaced {
    node: Handle,
    area: usize,
    strikes: usize,
    preformatted: bool,
}

/// The areas of a page, each after the one it lies in.
#[derive(Debug)]
struct Layout {
    areas: Vec<Area>,
    blank_lines: BlankLines,
}

impl Layout {
    fn of(page: &ParsedPage, root: &Handle, links: &LinkDecorator) -> Self {
        let mut layout = Self {
            areas: vec![Area::new(AreaKind::Indented(0), 0)],
            blank_lines: BlankLines::default(),
        };
        let mut pending = vec![Unplaced {
            node: root.clone(),
            area: 0,
            strikes: 0,
            preformatted: false,
        }];
        while let Some(mut next) = pending.pop() {
            if let Some(text) = page.text_of(&next.node) {
                layout.areas[next.area].add_text(text, next.strikes, next.preformatted);
                layout.blank_lines.pass_text(text, next.preformatted);
                continue;
            }
            if matches!(next.node.data, Comment { .. })
                || tag(&next.node).is_some_and(|tag| UNRENDERED_TAGS.contains(&tag))
            {
                continue;
            }
            layout.place_element(&mut next, links);
            let children = next.node.children.borrow();
            pending.extend(children.iter().rev().map(|child| Unplaced {
                node: child.clone(),
                ..next
            }));
        }
        layout
    }

    /// Adds what `element` itself prints, and moves `element.area` to the area it opens.
    fn place_element(&mut self, element: &mut Unplaced, links: &LinkDecorator) {
        let node = &element.node;
        let Some(tag) = tag(node) else {
            return;
        };
        let around = &mut self.areas[element.area];
        let breaks = line_breaks(tag);
        around.flow.breaks += breaks;
        self.blank_lines.blocks += usize::from(breaks > 0);
        self.blank_lines.add(usize::from(tag == "br"));
        match tag {
            "s" | "del" => element.strikes += 1,
            "pre" => element.preformatted = true,
            "a" => {
                if let Some(href) = attribute(node, "href") {
                    let url = links.followable(&href);
                    around.add_link(url.as_ref().map(reqwest::Url::as_str));
                }
            }
            "img" => {
                if let Some(alt) = attribute(node, "alt") {
                    around.add_text(&format!("[{alt}]"), element.strikes, false);
                }
            }
            _ => {}
        }
        if let Some(kind) = area_kind(node, tag, &around.kind) {
            element.area = self.open_area(kind, element.area);
        }
    }

    fn open_area(&mut self, kind: AreaKind, parent: usize) -> usize {
        let opened = self.areas.len();
        match (&mut self.areas[parent].kind, &kind) {
            (AreaKind::Table { rows, .. }, AreaKind::Row { .. }) => rows.push(opened),
            (AreaKind::Row { cells, .. }, AreaKind::Cell { .. }) => cells.push(opened),
            _ => {}
        }
        self.areas.push(Area::new(kind, parent));
        opened
    }

    /// Works out every area's needs, innermost first, and places the cells of every table.
    fn measure(&mut self) -> Result<(), TooManyCells> {
        let mut budget = CellBudget::default();
        for at in (1..self.areas.len()).rev() {
            if matches!(self.areas[at].kind, AreaKind::Table { .. }) {
                self.measure_table(at, &mut budget)?;
            }
            let area = &self.areas[at];
            let (parent, mut needs) = (area.parent, area.needs);
            needs.size += area.indent();
            needs.min_width += area.indent();
            self.areas[parent].needs.add(needs);
        }
        Ok(())
    }

    fn measure_table(&mut self, table: usize, budget: &mut CellBudget) -> Result<(), TooManyCells> {
        let rows = self.table_cells(table);
        let spans: Vec<Vec<Span>> = rows
            .iter()
            .map(|cells| cells.iter().filter_map(|&cell| self.span(cell)).collect())
            .collect();
        let grid = Grid::of(&spans, budget)?;
        let mut column_needs = vec![Needs::default(); grid.column_count];
        for (cell, covered) in rows
            .into_iter()
            .flatten()
            .zip(grid.rows.into_iter().flatten())
        {
            let needs = self.areas[cell].needs.per_column(covered.len().max(1));
            for column in &mut column_needs[covered.clone()] {
                column.widen(needs);
            }
            if let AreaKind::Cell { columns, .. } = &mut self.areas[cell].kind {
                *columns = covered;
            }
        }
        let min_width = column_needs.iter().map(|column| column.min_width).sum();
        self.areas[table].needs.min_width = with_separators(min_width, grid.column_count);
        if let AreaKind::Table { columns, .. } = &mut self.areas[table].kind {
            *columns = column_needs;
        }
        Ok(())
    }

    /// The cells of each row of `table`.
    fn table_cells(&self, table: usize) -> Vec<Vec<usize>> {
        let AreaKind::Table { rows, .. } = &self.areas[table].kind else {
            return Vec::new();
        };
        rows.iter()
            .filter_map(|&row| match &self.areas[row].kind {
                AreaKind::Row { cells, .. } => Some(cells.clone()),
                _ => None,
            })
            .collect()
    }

    fn span(&self, cell: usize) -> Option<Span> {
        match self.areas[cell].kind {
            AreaKind::Cell { span, .. } => Some(span),
            _ => None,
        }
    }

    /// Gives every area the columns html2text would, outermost first.
    fn set_widths(&mut self) {
        for at in 1..self.areas.len() {
            let around = self.areas[self.areas[at].parent].width;
            match &self.areas[at].kind {
                AreaKind::Indented(indent) => {
                    let left = around.saturating_sub(*indent);
                    self.areas[at].width = left.max(self.areas[at].needs.min_width);
                }
                AreaKind::Table { columns, .. } => {
                    let widths = ColumnWidths::of(columns, self.areas[at].needs.min_width, around);
                    self.set_row_widths(at, &widths);
                }
                AreaKind::Row { .. } | AreaKind::Cell { .. } => {}
            }
        }
    }

    fn set_row_widths(&mut self, table: usize, widths: &ColumnWidths) {
        let AreaKind::Table { rows, .. } = &self.areas[table].kind else {
            return;
        };
        for row in rows.clone() {
            self.areas[row].width = widths.table_width();
            let AreaKind::Row {
                cells,
                side_by_side,
            } = &mut self.areas[row].kind
            else {
                continue;
            };
            *side_by_side = widths.side_by_side();
            for cell in cells.clone() {
                if let AreaKind::Cell { columns, .. } = &self.areas[cell].kind {
                    self.areas[cell].width = widths.across(columns);
                }
            }
        }
    }

    /// The memory the whole page's text would take, once every area has its width.
    fn rendered_bytes(&self) -> usize {
        let mut rendered: Vec<Rendered> = self.areas.iter().map(Area::own_lines).collect();
        for (at, area) in self.areas.iter().enumerate().skip(1).rev() {
            if let AreaKind::Row {
                cells,
                side_by_side: true,
            } = &area.kind
            {
                let tallest = cells.iter().map(|&cell| rendered[cell].lines).max();
                rendered[at].lines = tallest.unwrap_or(0);
                rendered[at].padding = rendered[at].lines * area.width;
            }
            rendered[at].padding += rendered[at].lines * area.indent();
            let below = rendered[at];
            rendered[area.parent].add(below);
        }
        let page = rendered[0];
        page.text + page.padding + page.lines * LINE_COST
    }
}

/// How html2text divides a table's width.
enum ColumnWidths {
    /// Each row's cells stand under each other, as wide as the table.
    Stacked(usize),
    /// Where each column starts, and where the last one ends, without separators.
    SideBySide(Vec<usize>),
}

impl ColumnWidths {
    fn of(columns: &[Needs], min_width: usize, available: usize) -> Self {
        if min_width > available {
            return Self::Stacked(available);
        }
        let size: usize = columns.iter().map(|column| column.size).sum();
        let starts = std::iter::once(0)
            .chain(columns.iter().scan(0, |end, column| {
                let share = column.size * available / size.max(1);
                *end += share.max(column.min_width).min(column.size);
                Some(*end)
            }))
            .collect();
        Self::SideBySide(starts)
    }

    fn side_by_side(&self) -> bool {
        matches!(self, Self::SideBySide(_))
    }

    fn table_width(&self) -> usize {
        match self {
            Self::Stacked(width) => *width,
            Self::SideBySide(starts) => with_separators(starts[starts.len() - 1], starts.len() - 1),
        }
    }

    fn across(&self, columns: &Range<usize>) -> usize {
        match self {
            Self::Stacked(width) => *width,
            Self::SideBySide(starts) => {
                with_separators(starts[columns.end] - starts[columns.start], columns.len())
            }
        }
    }
}

/// `width` with the column html2text leaves between each two of `columns`.
fn with_separators(width: usize, columns: usize) -> usize {
    width + columns.saturating_sub(1)
}

/// The area an element opens inside one of kind `around`. Table parts outside their table open
/// none.
fn area_kind(node: &Handle, tag: &str, around: &AreaKind) -> Option<AreaKind> {
    Some(match (tag, around) {
        ("blockquote" | "ul" | "dd", _) => AreaKind::Indented(2),
        ("h1" | "h2" | "h3" | "h4" | "h5" | "h6", _) => AreaKind::Indented(7),
        ("ol", _) => AreaKind::Indented(ordered_prefix_width(node)),
        ("table", _) => AreaKind::Table {
            rows: Vec::new(),
            columns: Vec::new(),
        },
        ("tr", AreaKind::Table { .. }) => AreaKind::Row {
            cells: Vec::new(),
            side_by_side: true,
        },
        ("td" | "th", AreaKind::Row { .. }) => AreaKind::Cell {
            span: Span::new(
                attribute(node, "colspan").as_deref(),
                attribute(node, "rowspan").as_deref(),
            ),
            columns: 0..0,
        },
        _ => return None,
    })
}

/// Columns the widest number of an `<ol>` takes, with the `. ` after it.
fn ordered_prefix_width(list: &Handle) -> usize {
    let first: i64 = attribute(list, "start")
        .and_then(|start| start.parse().ok())
        .unwrap_or(1);
    let items = i64::try_from(list.children.borrow().len()).unwrap_or(i64::MAX);
    let last = first.saturating_add(items);
    first.to_string().len().max(last.to_string().len()) + ". ".len()
}

/// Lines an element can end or leave blank around its content.
fn line_breaks(tag: &str) -> usize {
    match tag {
        "p" | "pre" | "blockquote" | "dl" | "table" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => 2,
        "br" | "div" | "li" | "dt" | "dd" => 1,
        _ => 0,
    }
}

/// The columns of `text` with each run of whitespace as one.
fn collapsed_width(text: &str) -> usize {
    text.split_ascii_whitespace()
        .map(|word| word.width() + 1)
        .sum::<usize>()
        .saturating_sub(1)
}
