//! The questions an agent puts to the user, and what the user says to them.

use serde::{Deserialize, Serialize};

/// The tool an agent raises [`Question`]s with. Its `questions` argument lists them, each
/// with its text as `question`.
pub const RAISE_TOOL: &str = "raise";

/// What an agent asks the user, with the answers it suggests. The user may always give
/// another answer in their own words.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Question {
    pub text: String,
    pub options: Vec<String>,
}

/// The user's answer to a [`Question`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QuestionAnswer {
    /// The option picked, or the user's own words.
    Answered { text: String },
    /// The user left the question unanswered.
    Skipped,
}
