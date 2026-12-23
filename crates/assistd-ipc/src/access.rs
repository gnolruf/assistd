//! What a tool call touched, reported by the call and stored beside its result.

use std::fmt;
use std::path::PathBuf;

use assistd_utils::text::flatten_line_breaks;
use serde::{Deserialize, Serialize};

/// Most characters of a fetched page's or a window's title that are kept.
const MAX_TITLE_CHARS: usize = 200;

/// Most characters of an app's name that are kept.
const MAX_APP_CHARS: usize = 80;

const UNNAMED_APP: &str = "unnamed app";

/// One thing a tool call touched. Paths are absolute; a URL, a title and an app's
/// name are the page's or the app's own choice and so untrusted text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Access {
    /// A file whose content the call read.
    Read(PathBuf),
    /// A file the call wrote.
    Wrote(PathBuf),
    /// A page the call fetched: the URL the response came from, after redirects, and the
    /// page's title on one line of at most 200 characters.
    Fetched { url: String, title: Option<String> },
    /// A past session the call looked into, by its id.
    Recalled(String),
    /// A memory the call saved, by its key.
    Saved(String),
    /// A window the call read or acted in: its app, and its title on one line of at
    /// most 200 characters.
    Viewed { app: String, title: Option<String> },
}

impl Access {
    /// A fetch answered from `url` by a page titled `title`, which is flattened to one
    /// line and cut; a blank title is none.
    pub fn fetched(url: impl Into<String>, title: Option<&str>) -> Self {
        Self::Fetched {
            url: url.into(),
            title: title.and_then(|title| one_line(title, MAX_TITLE_CHARS)),
        }
    }

    /// A window of `app` titled `title`, each flattened to one line and cut; a blank
    /// title is none, and a blank app name reads `unnamed app`.
    pub fn viewed(app: &str, title: Option<&str>) -> Self {
        Self::Viewed {
            app: one_line(app, MAX_APP_CHARS).unwrap_or_else(|| UNNAMED_APP.to_owned()),
            title: title.and_then(|title| one_line(title, MAX_TITLE_CHARS)),
        }
    }
}

/// `text` on one line of at most `max_chars` characters; `None` when that is blank.
fn one_line(text: &str, max_chars: usize) -> Option<String> {
    let flat = flatten_line_breaks(text);
    let cut: String = flat.trim().chars().take(max_chars).collect();
    (!cut.is_empty()).then_some(cut)
}

/// What a tool call did to a file or a page, for the accesses a search ranks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AccessAction {
    Read,
    Wrote,
    Fetched,
}

impl fmt::Display for AccessAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Read => "read",
            Self::Wrote => "wrote",
            Self::Fetched => "fetched",
        })
    }
}
