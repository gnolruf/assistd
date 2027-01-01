//! Word expansion between parsing and dispatch: `~` to `$HOME` and globs
//! to the files they name.

use std::path::{Path, PathBuf};

use glob::{MatchOptions, Pattern};
use thiserror::Error;
use tokio::task::JoinError;

use super::Word;
use super::entry_budget::{EntriesSpent, EntryBudget};
use crate::policy::FileScope;

/// Most paths a single glob may expand to.
pub const MAX_GLOB_MATCHES: usize = 1_000;

/// Bash's glob defaults: a leading dot must be matched literally, so `cat *`
/// never pulls hidden files into the model's context.
const MATCH_OPTIONS: MatchOptions = MatchOptions {
    case_sensitive: true,
    require_literal_separator: false,
    require_literal_leading_dot: true,
};

/// A glob that outgrew a limit, or an expansion that never finished.
#[derive(Debug, Error)]
pub enum ExpandError {
    #[error("{pattern}: glob matches more than {MAX_GLOB_MATCHES} paths")]
    TooManyMatches { pattern: String },
    #[error("{pattern}: glob reads {spent}")]
    TooManyEntries {
        pattern: String,
        spent: EntriesSpent,
    },
    #[error("glob expansion stopped before finishing: {0}")]
    Interrupted(#[from] JoinError),
    #[error("'$' expansion inside double quotes is not supported")]
    QuotedDollar,
}

/// One `/`-separated piece of a glob pattern.
enum Component {
    Literal(String),
    Glob(Pattern),
}

impl Component {
    fn literal(&self) -> Option<&str> {
        match self {
            Self::Literal(name) => Some(name),
            Self::Glob(_) => None,
        }
    }
}

/// A glob expanded one component at a time, counting every directory entry
/// it reads against `entries`.
struct GlobWalk<'a> {
    pattern: &'a str,
    scope: &'a FileScope,
    entries: &'a EntryBudget,
}

impl GlobWalk<'_> {
    fn descend(
        &mut self,
        parents: &[PathBuf],
        component: &Component,
    ) -> Result<Vec<PathBuf>, ExpandError> {
        let mut children = Vec::new();
        for parent in parents {
            match component {
                Component::Literal(name) => {
                    let child = parent.join(name);
                    if self.scope.symlink_metadata(&child).is_ok() {
                        children.push(child);
                    }
                }
                Component::Glob(pattern) => {
                    children.extend(self.matching_children(parent, pattern)?);
                }
            }
        }
        Ok(children)
    }

    fn matching_children(
        &mut self,
        parent: &Path,
        pattern: &Pattern,
    ) -> Result<Vec<PathBuf>, ExpandError> {
        let dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let Ok(entries) = self.scope.read_dir(dir) else {
            return Ok(Vec::new());
        };
        let mut names = Vec::new();
        for entry in entries.flatten() {
            self.entries
                .spend_one()
                .map_err(|spent| ExpandError::TooManyEntries {
                    pattern: self.pattern.to_owned(),
                    spent,
                })?;
            if let Ok(name) = entry.file_name().into_string()
                && pattern.matches_with(&name, MATCH_OPTIONS)
            {
                names.push(name);
            }
        }
        names.sort_unstable();
        Ok(names.iter().map(|name| parent.join(name)).collect())
    }
}

/// Expand a `~` outside quotes and the globs of unquoted words into a command's arguments,
/// reading `scope`; an unmatched glob stays as written. Fails on a `$` that double quotes
/// would expand, and when a glob passes [`MAX_GLOB_MATCHES`] or spends `entries`.
pub async fn expand_args(
    words: &[Word],
    scope: &FileScope,
    entries: &EntryBudget,
) -> Result<Vec<Word>, ExpandError> {
    let words = words.to_vec();
    let scope = scope.clone();
    let entries = entries.clone();
    tokio::task::spawn_blocking(move || expand_words(&words, &scope, &entries)).await?
}

/// The paths the glob `pattern` names in `scope`, in name order: none when nothing
/// matches it or it holds no wildcard. Spends `entries` on the directories it reads, so
/// call it on the blocking pool.
pub fn glob_paths(
    pattern: &str,
    scope: &FileScope,
    entries: &EntryBudget,
) -> Result<Vec<PathBuf>, ExpandError> {
    let matched = expand_glob(pattern, scope, entries)?.unwrap_or_default();
    Ok(matched.into_iter().map(PathBuf::from).collect())
}

fn expand_words(
    words: &[Word],
    scope: &FileScope,
    entries: &EntryBudget,
) -> Result<Vec<Word>, ExpandError> {
    let mut args = Vec::with_capacity(words.len());
    for word in words {
        args.extend(expand_word(word, scope, entries)?);
    }
    Ok(args)
}

fn expand_word(
    word: &Word,
    scope: &FileScope,
    entries: &EntryBudget,
) -> Result<Vec<Word>, ExpandError> {
    if word.quoted_dollar {
        return Err(ExpandError::QuotedDollar);
    }
    let tilde = if word.home_prefixed {
        scope
            .expand_tilde(&word.text)
            .to_string_lossy()
            .into_owned()
    } else {
        word.text.clone()
    };
    if word.quoted {
        return Ok(vec![Word::quoted(tilde)]);
    }
    let expanded = expand_glob(&tilde, scope, entries)?.unwrap_or_else(|| vec![tilde]);
    Ok(expanded.into_iter().map(Word::bare).collect())
}

fn expand_glob(
    pattern: &str,
    scope: &FileScope,
    entries: &EntryBudget,
) -> Result<Option<Vec<String>>, ExpandError> {
    if !pattern.contains(['*', '?', '[']) {
        return Ok(None);
    }
    let Some(components) = parse_components(pattern) else {
        return Ok(None);
    };
    let mut walk = GlobWalk {
        pattern,
        scope,
        entries,
    };
    let (start, matched) = walk_start(pattern, &components);
    let mut paths = vec![start];
    for component in matched {
        paths = walk.descend(&paths, component)?;
    }
    if pattern.ends_with('/') {
        paths.retain(|path| scope.metadata(path).is_ok_and(|meta| meta.is_dir()));
    }
    if paths.len() > MAX_GLOB_MATCHES {
        return Err(ExpandError::TooManyMatches {
            pattern: pattern.to_owned(),
        });
    }
    let matches: Vec<String> = paths
        .into_iter()
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    Ok((!matches.is_empty()).then_some(matches))
}

/// Where the walk of `pattern` starts and the components it matches from there. The
/// names before the first wildcard are joined unread: a confined scope holds the
/// directory they name without holding the ones above it.
fn walk_start<'a>(pattern: &str, components: &'a [Component]) -> (PathBuf, &'a [Component]) {
    let named: Vec<&str> = components.iter().map_while(Component::literal).collect();
    let mut start = if pattern.starts_with('/') {
        PathBuf::from("/")
    } else {
        PathBuf::new()
    };
    start.extend(&named);
    (start, &components[named.len()..])
}

fn parse_components(pattern: &str) -> Option<Vec<Component>> {
    pattern
        .split('/')
        .filter(|piece| !piece.is_empty())
        .map(|piece| {
            if piece.contains(['*', '?', '[']) {
                Pattern::new(&collapse_stars(piece))
                    .ok()
                    .map(Component::Glob)
            } else {
                Some(Component::Literal(piece.to_owned()))
            }
        })
        .collect()
}

fn collapse_stars(piece: &str) -> String {
    let mut collapsed = String::with_capacity(piece.len());
    for ch in piece.chars() {
        if !(ch == '*' && collapsed.ends_with('*')) {
            collapsed.push(ch);
        }
    }
    collapsed
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::Arc;

    use tempfile::{TempDir, tempdir};

    use super::*;
    use crate::policy::ConfinedRoot;

    fn fixture() -> TempDir {
        let dir = tempdir().expect("tempdir");
        for name in ["alpha.toml", "beta.toml", "gamma.txt", ".hidden.toml"] {
            fs::write(dir.path().join(name), b"x").expect("write fixture");
        }
        fs::create_dir(dir.path().join("sub")).expect("create sub");
        fs::write(dir.path().join("sub/deep.toml"), b"x").expect("write deep");
        dir
    }

    fn joined(dir: &TempDir, name: &str) -> String {
        dir.path().join(name).to_string_lossy().into_owned()
    }

    fn expanded(word: Word) -> Vec<String> {
        expand_words(&[word], &FileScope::Host, &EntryBudget::default())
            .expect("expansion within budget")
            .into_iter()
            .map(|word| word.text)
            .collect()
    }

    #[test]
    fn glob_expands_to_sorted_visible_matches() {
        let dir = fixture();
        assert_eq!(
            expanded(Word::bare(joined(&dir, "*.toml"))),
            [joined(&dir, "alpha.toml"), joined(&dir, "beta.toml")]
        );
        assert_eq!(
            expanded(Word::bare(joined(&dir, "*"))),
            [
                joined(&dir, "alpha.toml"),
                joined(&dir, "beta.toml"),
                joined(&dir, "gamma.txt"),
                joined(&dir, "sub"),
            ]
        );
        assert_eq!(
            expanded(Word::bare(joined(&dir, ".*.toml"))),
            [joined(&dir, ".hidden.toml")]
        );
    }

    #[test]
    fn glob_written_from_the_root_expands_in_a_confined_scope() {
        let dir = fixture();
        let root = dir.path().canonicalize().expect("canonical root");
        let confined = ConfinedRoot::open(root.clone(), root.join("sub")).expect("open root");
        let scope = FileScope::Confined(Arc::new(confined));
        let pattern = Word::bare(root.join("*.toml").to_string_lossy());
        let matched: Vec<String> = expand_words(&[pattern], &scope, &EntryBudget::default())
            .expect("expansion within budget")
            .into_iter()
            .map(|word| word.text)
            .collect();
        let named = |name: &str| root.join(name).to_string_lossy().into_owned();
        assert_eq!(matched, [named("alpha.toml"), named("beta.toml")]);
    }

    #[test]
    fn words_that_do_not_expand_pass_through_verbatim() {
        let dir = fixture();
        for (case, word) in [
            ("plain word", Word::bare("cat")),
            ("quoted glob", Word::quoted(joined(&dir, "*.toml"))),
            ("unmatched glob", Word::bare(joined(&dir, "*.rs"))),
            ("invalid glob", Word::bare(joined(&dir, "[a"))),
            ("regex matching no file", Word::bare(".*ERROR")),
            ("quoted tilde", Word::quoted("~/notes.md")),
            ("named-user tilde", Word::bare("~alice/x")),
        ] {
            assert_eq!(expanded(word.clone()), [word.text.as_str()], "{case}");
        }
    }

    #[test]
    fn a_home_prefix_expands_before_quotes_and_a_quoted_dollar_is_refused() {
        let dir = fixture();
        let root = dir.path().canonicalize().expect("canonical root");
        let confined = ConfinedRoot::open(root.clone(), root.join("sub")).expect("open root");
        let scope = FileScope::Confined(Arc::new(confined));
        let home_prefixed = Word {
            home_prefixed: true,
            ..Word::quoted("~/a *.toml")
        };
        let expanded = expand_words(&[home_prefixed], &scope, &EntryBudget::default())
            .expect("expansion within budget");
        let in_home = root.join("sub/a *.toml").to_string_lossy().into_owned();
        assert_eq!(expanded, [Word::quoted(in_home)]);

        let quoted_dollar = Word {
            quoted_dollar: true,
            ..Word::quoted("$HOME/a b")
        };
        let err =
            expand_words(&[quoted_dollar], &scope, &EntryBudget::default()).expect_err("refused");
        assert!(matches!(err, ExpandError::QuotedDollar), "{err}");
    }

    #[test]
    fn glob_past_match_cap_fails() {
        let dir = tempdir().expect("tempdir");
        for index in 0..=MAX_GLOB_MATCHES {
            fs::write(dir.path().join(index.to_string()), b"").expect("write fixture");
        }
        let err = expand_words(
            &[Word::bare(joined(&dir, "*"))],
            &FileScope::Host,
            &EntryBudget::default(),
        )
        .expect_err("over the cap");
        assert!(matches!(err, ExpandError::TooManyMatches { .. }), "{err}");
    }
}
