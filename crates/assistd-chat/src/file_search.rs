//! The files and directories under the directory the chat was started in, and which of them
//! the text of an `@` mention could mean.

use std::path::Path;

use ignore::WalkBuilder;

/// Most paths one index holds; a tree with more is indexed only as deep as fits.
const MAX_INDEXED_PATHS: usize = 50_000;

/// How well a path matches what was typed; the least is the best match.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct MatchRank {
    /// Whether the match needs the path's directories, not only its file name.
    outside_name: bool,
    /// The bytes between the first and last matched ones that were not typed.
    spread: usize,
    /// The byte the match starts at.
    start: usize,
    path_len: usize,
}

/// The paths under `root`, relative to it and nearest first, a directory's ending in `/`.
/// Hidden and ignored entries are left out, and so is every level past the one that would
/// take the index over its limit.
pub(crate) fn indexed_paths(root: &Path) -> Vec<String> {
    let mut indexed = Vec::new();
    for depth in 1.. {
        match paths_at_depth(root, depth, MAX_INDEXED_PATHS - indexed.len()) {
            Some(level) if !level.is_empty() => indexed.extend(level),
            _ => break,
        }
    }
    indexed
}

/// The paths `depth` levels under `root`, by name; `None` when there are more than `limit`.
fn paths_at_depth(root: &Path, depth: usize, limit: usize) -> Option<Vec<String>> {
    let mut level = Vec::new();
    let entries = WalkBuilder::new(root).max_depth(Some(depth)).build();
    for entry in entries.filter_map(Result::ok) {
        let Ok(path) = entry.path().strip_prefix(root) else {
            continue;
        };
        if entry.depth() != depth {
            continue;
        }
        if level.len() == limit {
            return None;
        }
        let is_dir = entry.file_type().is_some_and(|kind| kind.is_dir());
        let ending = if is_dir { "/" } else { "" };
        level.push(format!("{}{ending}", path.display()));
    }
    level.sort_unstable();
    Some(level)
}

/// The `limit` paths of `indexed` that `typed` matches best, best first. A path matches when
/// it holds the typed characters in order, whatever their case. One that holds them in its
/// file name comes before one that needs its directories, then the match with the least
/// between its characters, then the earliest, then the shortest path.
pub(crate) fn best_matches<'a>(indexed: &'a [String], typed: &str, limit: usize) -> Vec<&'a str> {
    let mut ranked: Vec<(MatchRank, &str)> = indexed
        .iter()
        .filter_map(|path| Some((match_rank(path, typed)?, path.as_str())))
        .collect();
    ranked.sort_unstable();
    ranked.truncate(limit);
    ranked.into_iter().map(|(_, path)| path).collect()
}

fn match_rank(path: &str, typed: &str) -> Option<MatchRank> {
    let name_start = path
        .trim_end_matches('/')
        .rfind('/')
        .map_or(0, |slash| slash + 1);
    let (outside_name, (start, spread)) = match match_span(&path[name_start..], typed) {
        Some(span) => (false, span),
        None => (true, match_span(path, typed)?),
    };
    Some(MatchRank {
        outside_name,
        spread,
        start,
        path_len: path.len(),
    })
}

/// Where `typed` falls in `text`, ASCII case ignored: the byte its match starts at, and the
/// bytes inside the match that were not typed. A run that holds it whole is taken before
/// its characters scattered in order.
fn match_span(text: &str, typed: &str) -> Option<(usize, usize)> {
    let (text, typed) = (text.as_bytes(), typed.as_bytes());
    if typed.is_empty() {
        return Some((0, 0));
    }
    if let Some(start) = text
        .windows(typed.len())
        .position(|run| run.eq_ignore_ascii_case(typed))
    {
        return Some((start, 0));
    }
    let mut rest = text.iter().enumerate();
    let mut matched_at = typed.iter().map(|wanted| {
        rest.find(|(_, byte)| byte.eq_ignore_ascii_case(wanted))
            .map(|(at, _)| at)
    });
    let start = matched_at.next()??;
    let end = matched_at.try_fold(start, |_, at| at)?;
    Some((start, end + 1 - start - typed.len()))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn the_index_lists_nearest_paths_first_without_hidden_or_ignored_ones() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src/app")).unwrap();
        fs::create_dir(root.join("target")).unwrap();
        for file in [
            "README.md",
            ".ignore",
            ".env",
            "src/lib.rs",
            "src/app/completion.rs",
            "target/out.bin",
        ] {
            fs::write(root.join(file), "").unwrap();
        }
        fs::write(root.join(".ignore"), "target/\n").unwrap();

        assert_eq!(
            indexed_paths(root),
            [
                "README.md",
                "src/",
                "src/app/",
                "src/lib.rs",
                "src/app/completion.rs"
            ]
        );
    }

    #[test]
    fn a_match_in_the_file_name_and_in_one_run_comes_first() {
        let indexed = [
            "docs/assets/logo.svg",
            "src/catalog.rs",
            "src/login/mod.rs",
            "Logo.png",
            "notes/long_ago.md",
        ]
        .map(String::from);

        assert_eq!(
            best_matches(&indexed, "logo", 10),
            [
                "Logo.png",
                "docs/assets/logo.svg",
                "notes/long_ago.md",
                "src/login/mod.rs"
            ]
        );
        assert_eq!(
            best_matches(&indexed, "src/log", 10),
            ["src/login/mod.rs", "src/catalog.rs"]
        );
        assert_eq!(
            best_matches(&indexed, "srccat", 10),
            ["src/catalog.rs"],
            "characters scattered across directories still match"
        );
        assert_eq!(best_matches(&indexed, "o", 2).len(), 2);
    }
}
