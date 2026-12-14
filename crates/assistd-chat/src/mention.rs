//! `@` mentions in typed text: the sub-agent the text is handed to, and the paths it names.

use std::path::{Component, Path, PathBuf};

/// One `@` mention that starts a word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mention<'a> {
    /// What is mentioned: the text after the `@`, without the quotes of `@"…"`.
    pub target: &'a str,
    /// The byte its `@` is at.
    pub start: usize,
    /// The byte after it, its closing quote included.
    pub end: usize,
    /// Whether the text ends inside it, so more typing extends the target.
    pub open: bool,
}

/// The mentions in `text`, in order. A target runs to the next whitespace, or to the closing
/// quote when it opens with one.
pub(crate) fn mentions(text: &str) -> Vec<Mention<'_>> {
    let mut found = Vec::new();
    let mut starts_word = true;
    let mut chars = text.char_indices().peekable();
    while let Some((start, c)) = chars.next() {
        if c != '@' || !starts_word {
            starts_word = c.is_whitespace();
            continue;
        }
        let quoted = chars.next_if(|(_, next)| *next == '"').is_some();
        let target_start = start + 1 + usize::from(quoted);
        let target_end = chars
            .by_ref()
            .find(|(_, c)| if quoted { *c == '"' } else { c.is_whitespace() })
            .map(|(end, _)| end);
        let closed_target_end = target_end.unwrap_or(text.len());
        found.push(Mention {
            target: &text[target_start..closed_target_end],
            start,
            end: closed_target_end + usize::from(quoted && target_end.is_some()),
            open: target_end.is_none(),
        });
        starts_word = !quoted;
    }
    found
}

/// Whether a mention's `target` is written as a path rather than a name: absolute, under
/// `~/`, or relative with a leading `./` or `../`.
pub(crate) fn is_path(target: &str) -> bool {
    target.starts_with('/') || target.starts_with("~/") || is_relative_path(target)
}

fn is_relative_path(target: &str) -> bool {
    target.starts_with("./") || target.starts_with("../")
}

/// The paths `text` mentions, each once, in order.
pub(crate) fn mentioned_paths(text: &str) -> Vec<String> {
    let mut paths: Vec<String> = Vec::new();
    for mention in mentions(text) {
        if is_path(mention.target) && !paths.iter().any(|path| path == mention.target) {
            paths.push(mention.target.to_owned());
        }
    }
    paths
}

/// `text` with each mention of a path relative to `base` rewritten to mention the absolute
/// path. A mention without a leading `./` or `../` is such a path only when something
/// exists there and `names_agent` does not hold for it.
pub(crate) fn with_absolute_paths(
    text: &str,
    base: &Path,
    names_agent: impl Fn(&str) -> bool,
) -> String {
    let mut absolute = String::with_capacity(text.len());
    let mut copied = 0;
    for mention in mentions(text) {
        let Some(path) = absolute_path(mention.target, base, &names_agent) else {
            continue;
        };
        absolute.push_str(&text[copied..mention.start]);
        absolute.push_str(&path_mention(&path.to_string_lossy()));
        copied = mention.end;
    }
    absolute.push_str(&text[copied..]);
    absolute
}

/// The mention of `path`, quoted when it holds whitespace.
fn path_mention(path: &str) -> String {
    if path.contains(char::is_whitespace) {
        format!("@\"{path}\"")
    } else {
        format!("@{path}")
    }
}

fn absolute_path(target: &str, base: &Path, names_agent: impl Fn(&str) -> bool) -> Option<PathBuf> {
    if target.is_empty() || (is_path(target) && !is_relative_path(target)) {
        return None;
    }
    let path = base.join(target);
    let meant = is_relative_path(target) || (!names_agent(target) && path.exists());
    meant.then(|| without_dot_components(&path))
}

fn without_dot_components(path: &Path) -> PathBuf {
    let mut plain = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                plain.pop();
            }
            named => plain.push(named),
        }
    }
    plain
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn a_mention_starts_a_word_and_ends_at_whitespace_or_its_closing_quote() {
        let text = "mail a@b.org @rust_review about @\"~/My Docs/a b.md\" and @/etc/hosts,\n@~/src";
        let targets: Vec<&str> = mentions(text).iter().map(|m| m.target).collect();
        assert_eq!(
            targets,
            ["rust_review", "~/My Docs/a b.md", "/etc/hosts,", "~/src"]
        );
        assert_eq!(
            mentioned_paths("@~/src @rust_review @~/src @docs @/tmp/x"),
            ["~/src", "/tmp/x"]
        );

        let text = "see @\"~/My Docs\" and @~/src";
        let spans: Vec<&str> = mentions(text)
            .iter()
            .map(|m| &text[m.start..m.end])
            .collect();
        assert_eq!(spans, ["@\"~/My Docs\"", "@~/src"]);

        for (text, target, open) in [
            ("see @rust", "rust", true),
            ("see @rust ", "rust", false),
            ("see @\"~/My Do", "~/My Do", true),
            ("see @\"~/My Docs\"", "~/My Docs", false),
            ("see @", "", true),
        ] {
            let last = mentions(text).pop().unwrap();
            assert_eq!((last.target, last.open), (target, open), "{text:?}");
        }
    }

    #[test]
    fn a_relative_path_is_mentioned_as_absolute_when_it_exists_or_is_written_as_one() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path();
        fs::create_dir_all(base.join("src/my app")).unwrap();
        fs::write(base.join("logo.png"), "").unwrap();
        fs::write(base.join("reviewer"), "").unwrap();
        let at = base.display();

        let text = "@reviewer look at @logo.png, @src/ and @\"src/my app\" not @bob or \
                    @~/notes @/etc/hosts but @./new.md and @../up.md";
        assert_eq!(
            with_absolute_paths(text, base, |name| name == "reviewer"),
            format!(
                "@reviewer look at @logo.png, @{at}/src and @\"{at}/src/my app\" not @bob or \
                 @~/notes @/etc/hosts but @{at}/new.md and @{}/up.md",
                base.parent().unwrap().display()
            )
        );
    }
}
