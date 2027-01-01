//! The grid html2text lays a table's cells out on.

use std::ops::Range;

/// Cells every table of a page may hold together. The filler cells a `rowspan` leaves below
/// itself count, and so does each column of each row, which html2text stores a width for.
pub(super) const MAX_TABLE_CELLS: usize = 500_000;

/// Columns or rows html2text lets one cell span.
const MAX_SPAN: usize = 1_048_576;

/// How many columns and rows a cell covers.
#[derive(Clone, Copy, Debug)]
pub(super) struct Span {
    columns: usize,
    rows: usize,
}

impl Span {
    pub(super) fn new(colspan: Option<&str>, rowspan: Option<&str>) -> Self {
        let parse = |span: Option<&str>| {
            span.and_then(|span| span.parse().ok())
                .unwrap_or(1)
                .clamp(1, MAX_SPAN)
        };
        Self {
            columns: parse(colspan),
            rows: parse(rowspan),
        }
    }
}

/// A page's tables hold more than [`MAX_TABLE_CELLS`].
#[derive(Debug)]
pub(super) struct TooManyCells;

/// The cells a page's tables may still use.
#[derive(Debug)]
pub(super) struct CellBudget(usize);

impl Default for CellBudget {
    fn default() -> Self {
        Self(MAX_TABLE_CELLS)
    }
}

impl CellBudget {
    fn spend(&mut self, cells: usize) -> Result<(), TooManyCells> {
        self.0 = self.0.checked_sub(cells).ok_or(TooManyCells)?;
        Ok(())
    }
}

/// Where a table's cells lie, in columns no cell edge divides further.
#[derive(Debug)]
pub(super) struct Grid {
    pub(super) column_count: usize,
    /// The columns each cell covers, by row.
    pub(super) rows: Vec<Vec<Range<usize>>>,
}

impl Grid {
    pub(super) fn of(rows: &[Vec<Span>], budget: &mut CellBudget) -> Result<Self, TooManyCells> {
        let mut edges = vec![0];
        let mut overhangs = Vec::new();
        let mut placed = Vec::with_capacity(rows.len());
        for row in rows {
            let edges_before = edges.len();
            placed.push(place_row(row, &mut overhangs, &mut edges));
            budget.spend(edges.len() - edges_before)?;
        }
        let rows_below = spend_rows_below(overhangs, budget)?;
        edges.sort_unstable();
        edges.dedup();
        let column_count = edges.len() - 1;
        budget.spend(column_count.saturating_mul(rows.len() + rows_below))?;
        let column_at = |edge| edges.partition_point(|&other| other < edge);
        Ok(Self {
            column_count,
            rows: placed
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(|cell| column_at(cell.start)..column_at(cell.end))
                        .collect()
                })
                .collect(),
        })
    }
}

/// A cell of an earlier row that still covers rows below it.
#[derive(Clone, Copy, Debug)]
struct Overhang {
    rows_left: usize,
    start: usize,
    columns: usize,
}

impl Overhang {
    fn after(self, rows: usize) -> Option<Self> {
        (self.rows_left > rows).then(|| Self {
            rows_left: self.rows_left - rows,
            ..self
        })
    }
}

/// The unmerged columns each cell of `row` covers. Adds the right edge of every cell and filler
/// to `edges`, and leaves in `overhangs` what hangs into the next row.
fn place_row(
    row: &[Span],
    overhangs: &mut Vec<Overhang>,
    edges: &mut Vec<usize>,
) -> Vec<Range<usize>> {
    let mut above = std::mem::take(overhangs).into_iter().peekable();
    let mut column = 0;
    let mut placed = Vec::with_capacity(row.len());
    for cell in row {
        while let Some(filler) = above.next_if(|overhang| overhang.start <= column) {
            column += filler.columns;
            edges.push(column);
            overhangs.extend(filler.after(1));
        }
        let start = column;
        column += cell.columns;
        edges.push(column);
        placed.push(start..column);
        if cell.rows > 1 {
            overhangs.push(Overhang {
                rows_left: cell.rows - 1,
                start,
                columns: cell.columns,
            });
        }
    }
    for filler in above {
        column += filler.columns;
        edges.push(column);
        overhangs.extend(filler.after(1));
    }
    placed
}

/// Spends the fillers of the rows html2text adds under a table for cells hanging past its end,
/// one row for each distinct height, and returns how many rows those are.
fn spend_rows_below(
    mut overhangs: Vec<Overhang>,
    budget: &mut CellBudget,
) -> Result<usize, TooManyCells> {
    let mut rows = 0;
    while let Some(step) = overhangs.iter().map(|overhang| overhang.rows_left).min() {
        budget.spend(overhangs.len())?;
        rows += 1;
        overhangs = overhangs
            .into_iter()
            .filter_map(|overhang| overhang.after(step))
            .collect();
    }
    Ok(rows)
}
