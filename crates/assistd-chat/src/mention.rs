//! `@` mentions in typed text: the sub-agent the text is handed to and the paths it is shown.

/// One `@` mention that starts a word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mention<'a> {
    /// What is mentioned: the text after the `@`, without the quotes of `@"…"`.
    pub target: &'a str,
    /// The byte its `@` is at.
    pub start: usize,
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
        found.push(Mention {
            target: &text[target_start..target_end.unwrap_or(text.len())],
            start,
            open: target_end.is_none(),
        });
        starts_word = !quoted;
    }
    found
}

/// Whether a mention's `target` is a path rather than a name: absolute, or under `~/`.
pub(crate) fn is_path(target: &str) -> bool {
    target.starts_with('/') || target.starts_with("~/")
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

#[cfg(test)]
mod tests {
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
}
