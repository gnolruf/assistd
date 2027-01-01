//! The command-line AST ([`Chain`]) with its parser, word expander, and
//! executor.

use std::fmt;

use assistd_utils::path::tilde_remainder;

pub mod entry_budget;
pub mod executor;
pub mod expand;
pub mod parser;

pub use entry_budget::{EntriesSpent, EntryBudget, MAX_DIR_ENTRIES};
pub use executor::{OUTPUT_MAX, execute};
pub use expand::{expand_args, glob_paths};
pub use parser::{MAX_OPERATORS, ParseError, Redirection, parse_chain};

/// One argv entry as written, plus what its quoting leaves to expand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    pub text: String,
    /// Whether any part of it was quoted, which keeps its globs literal.
    pub quoted: bool,
    /// Whether it opens with a `~` outside quotes, alone or before a `/`: the home
    /// directory, whatever is quoted after it.
    pub home_prefixed: bool,
    /// Whether double quotes in it hold a `$` that bash would expand.
    pub quoted_dollar: bool,
}

impl Word {
    /// An unquoted word, subject to tilde and glob expansion.
    pub fn bare(text: impl Into<String>) -> Self {
        let text = text.into();
        Self {
            home_prefixed: tilde_remainder(&text).is_some(),
            text,
            quoted: false,
            quoted_dollar: false,
        }
    }

    /// A word quoted from its first character, passed through expansion verbatim.
    pub fn quoted(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            quoted: true,
            home_prefixed: false,
            quoted_dollar: false,
        }
    }

    /// The texts of `words` joined by single spaces.
    pub fn joined_by_spaces(words: &[Self]) -> String {
        let texts: Vec<&str> = words.iter().map(Self::as_str).collect();
        texts.join(" ")
    }

    /// The word's text, without the quotes it was written in.
    pub fn as_str(&self) -> &str {
        &self.text
    }
}

impl PartialEq<str> for Word {
    fn eq(&self, text: &str) -> bool {
        self.text == text
    }
}

impl fmt::Display for Word {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

/// A parsed command line. Precedence, lowest first: `;` < `&&`/`||` < `|`;
/// all operators are left-associative, as in bash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Chain {
    /// `argv[0]` is the command name; `argv[1..]` are its positional args.
    Command(Vec<Word>),
    /// The left side's stdout is the stdin of the command on the right.
    Pipe(Box<Chain>, Vec<Word>),
    And(Box<Chain>, Box<Chain>),
    Or(Box<Chain>, Box<Chain>),
    Seq(Box<Chain>, Box<Chain>),
}

impl Chain {
    /// Every command of the chain, in the order written.
    pub fn commands(&self) -> Vec<&[Word]> {
        match self {
            Self::Command(argv) => vec![argv],
            Self::Pipe(left, argv) => {
                let mut commands = left.commands();
                commands.push(argv);
                commands
            }
            Self::And(left, right) | Self::Or(left, right) | Self::Seq(left, right) => {
                let mut commands = left.commands();
                commands.extend(right.commands());
                commands
            }
        }
    }
}
