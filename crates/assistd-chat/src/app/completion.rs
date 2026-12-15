//! The completion popup over the input line: chat commands, and `@` mentions of sub-agents
//! and paths, an accepted row leaving the input where the popup completes what follows it.
//! Tab accepts any row; Enter accepts an entry of a directory being listed and sends the
//! input otherwise.

use std::env;
use std::fs;
use std::path::PathBuf;

use assistd_ipc::OfferedAgent;
use assistd_utils::path::expand_tilde_from_env;
use tokio::sync::mpsc;
use tokio::task::JoinSet;

use super::commands::{is_chat_command, runs_offline};
use super::{App, ChatEvent};
use crate::file_search::{best_matches, indexed_paths};
use crate::mention::{is_path, mentioned_paths, mentions};
use crate::selection::Selection;

/// `(command, usage_hint)` pairs of the chat's commands.
const SLASH_COMMANDS: &[(&str, &str)] = &[
    ("/agents", ""),
    ("/exit", ""),
    ("/fork", "<name>"),
    ("/new", ""),
    ("/resume", ""),
    ("/settings", ""),
    ("/tasks", ""),
    ("/undo", ""),
    ("/wakeword", ""),
];

/// Most paths under the working directory the popup offers for what was typed.
const MAX_MATCHED_PATHS: usize = 50;

/// One row of the completion popup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Suggestion {
    pub label: String,
    /// What follows the label on the row: a command's argument, or when to pick a sub-agent.
    pub hint: String,
    /// What the text being completed becomes when the row is accepted.
    replacement: String,
}

/// The popup's rows for the text before the cursor.
#[derive(Debug, Default)]
pub(super) struct CompletionPopup {
    suggestions: Vec<Suggestion>,
    /// How many characters before the cursor an accepted row replaces.
    replaced_chars: usize,
    /// Whether the rows are the entries a path could go on to.
    completes_path: bool,
    selected: Selection,
    /// Set by Esc; cleared once the text before the cursor completes nothing.
    dismissed: bool,
}

/// The paths under the working directory, walked again each time a mention is begun.
#[derive(Debug, Default)]
pub(super) struct WorkingDirPaths {
    /// As the last finished walk found them, nearest first.
    indexed: Vec<String>,
    walk: Walk,
}

impl WorkingDirPaths {
    /// Walk the working directory on `tasks` for the paths a mention could mean: the first
    /// time, and again when a mention is `begun`, unless a walk is under way. The paths
    /// are sent on `chat_tx`.
    fn start_walk(
        &mut self,
        begun: bool,
        tasks: &mut JoinSet<()>,
        chat_tx: &mpsc::Sender<ChatEvent>,
    ) {
        let due = match self.walk {
            Walk::NotStarted => true,
            Walk::UnderWay => false,
            Walk::Finished => begun,
        };
        let Some(working_dir) = env::current_dir().ok().filter(|_| due) else {
            return;
        };
        self.walk = Walk::UnderWay;
        let chat_tx = chat_tx.clone();
        tasks.spawn_blocking(move || {
            let _ = chat_tx.blocking_send(ChatEvent::PathsIndexed(indexed_paths(&working_dir)));
        });
    }
}

#[derive(Debug, Default)]
enum Walk {
    #[default]
    NotStarted,
    UnderWay,
    Finished,
}

/// What the text before the cursor is in the middle of.
#[derive(Debug, PartialEq, Eq)]
enum Completing<'a> {
    /// The chat command the input begins.
    Command(&'a str),
    /// A mention: its whole text from the `@`, and its target so far.
    Mention { token: &'a str, target: &'a str },
}

impl<'a> Completing<'a> {
    /// A command only with the cursor at the end of `buffer`; a mention wherever `before`,
    /// the text up to the cursor, ends inside one, unless `buffer` is a command.
    fn of(buffer: &'a str, before: &'a str) -> Option<Self> {
        let at_end = before.len() == buffer.len();
        if buffer.starts_with('/') && !buffer.contains(char::is_whitespace) {
            return at_end.then_some(Self::Command(buffer));
        }
        if is_chat_command(buffer) {
            return None;
        }
        let mention = mentions(before).pop().filter(|mention| mention.open)?;
        Some(Self::Mention {
            token: &before[mention.start..],
            target: mention.target,
        })
    }

    /// Whether what is being completed is written as a path, whose directory is listed.
    fn lists_directory(&self) -> bool {
        matches!(self, Self::Mention { target, .. } if written_as_path(target))
    }

    /// Whether what is being completed could be a path under the working directory.
    fn searches_working_dir(&self) -> bool {
        matches!(self, Self::Mention { .. }) && !self.lists_directory()
    }

    /// The text an accepted row replaces.
    fn token(&self) -> &'a str {
        match self {
            Self::Command(token) | Self::Mention { token, .. } => token,
        }
    }
}

/// One directory entry a typed path could go on to.
#[derive(Debug, PartialEq, Eq)]
struct PathEntry {
    /// Its file name, ending in `/` when it is a directory.
    name: String,
    /// The typed path through this entry.
    path: String,
    is_dir: bool,
}

impl App {
    pub(crate) fn completion_suggestions(&self) -> &[Suggestion] {
        &self.completion.suggestions
    }

    pub(crate) fn completion_selected(&self) -> usize {
        self.completion.selected.index()
    }

    pub(super) fn completion_shown(&self) -> bool {
        !self.completion.suggestions.is_empty()
    }

    /// Whether the popup shows the entries a path could go on to.
    pub(super) fn completing_path(&self) -> bool {
        self.completion_shown() && self.completion.completes_path
    }

    pub(super) fn select_previous_completion(&mut self) {
        self.completion.selected.previous();
    }

    pub(super) fn select_next_completion(&mut self) {
        let count = self.completion.suggestions.len();
        self.completion.selected.next(count);
    }

    /// Hide the popup until the text before the cursor completes nothing.
    pub(super) fn dismiss_completion(&mut self) {
        self.completion.suggestions.clear();
        self.completion.dismissed = true;
    }

    /// Put the selected row in place of the text it completes, then offer what follows it.
    pub(super) fn accept_completion(&mut self) {
        let popup = &self.completion;
        let Some(accepted) = popup.suggestions.get(popup.selected.index()) else {
            return;
        };
        let replacement = accepted.replacement.clone();
        self.input
            .replace_before_cursor(popup.replaced_chars, &replacement);
        self.completion.selected = Selection::default();
        self.refresh_completion();
    }

    /// Recompute the popup for the text now before the cursor.
    pub(super) fn refresh_completion(&mut self) {
        let completing = Completing::of(self.input.buffer(), self.input.before_cursor());
        let Some(completing) = completing else {
            self.completion = CompletionPopup::default();
            return;
        };
        if completing.searches_working_dir() {
            let begun = completing.token() == "@";
            self.working_dir_paths
                .start_walk(begun, &mut self.tasks, &self.chat_tx);
        }
        if self.completion.dismissed {
            return;
        }
        let token = completing.token();
        let mut suggestions = self.suggestions_for(&completing);
        suggestions.retain(|suggestion| suggestion.replacement != token);
        let replaced_chars = token.chars().count();
        self.completion.selected.clamp(suggestions.len());
        self.completion.replaced_chars = replaced_chars;
        self.completion.completes_path = completing.lists_directory();
        self.completion.suggestions = suggestions;
    }

    pub(super) fn on_paths_indexed(&mut self, indexed: Vec<String>) {
        self.working_dir_paths = WorkingDirPaths {
            indexed,
            walk: Walk::Finished,
        };
        self.refresh_completion();
    }

    fn suggestions_for(&self, completing: &Completing<'_>) -> Vec<Suggestion> {
        match completing {
            Completing::Command(typed) => self.command_suggestions(typed),
            Completing::Mention { target, .. } => self.mention_suggestions(target),
        }
    }

    /// The chat commands `typed` begins; only those that run locally while the daemon is
    /// offline.
    fn command_suggestions(&self, typed: &str) -> Vec<Suggestion> {
        SLASH_COMMANDS
            .iter()
            .filter(|(command, _)| command.starts_with(typed))
            .filter(|(command, _)| self.daemon_reachable || runs_offline(command))
            .map(|(command, hint)| Suggestion {
                label: (*command).to_owned(),
                hint: (*hint).to_owned(),
                replacement: (*command).to_owned(),
            })
            .collect()
    }

    /// The entries a `target` written as a path could go on to. For any other, the offered
    /// sub-agents whose names it begins, then the paths under the working directory it
    /// matches: that directory's entries while nothing is typed.
    fn mention_suggestions(&self, target: &str) -> Vec<Suggestion> {
        if !self.daemon_reachable {
            return Vec::new();
        }
        if written_as_path(target) {
            return listed_path_suggestions(target);
        }
        let mut suggestions = self.agent_suggestions(target);
        if target.is_empty() {
            suggestions.extend(listed_path_suggestions(target));
        } else {
            suggestions.extend(self.matched_path_suggestions(target));
        }
        suggestions
    }

    /// The offered sub-agents whose names `typed` begins; none once the message mentions one.
    fn agent_suggestions(&self, typed: &str) -> Vec<Suggestion> {
        let buffer = self.input.buffer();
        let agent_chosen = mentions(buffer)
            .iter()
            .any(|mention| !mention.open && self.offers_agent(mention.target));
        let names_path = !mentioned_paths(buffer).is_empty();
        self.agents
            .iter()
            .filter(|agent| !agent_chosen && agent.name.starts_with(typed))
            .map(|agent| agent_suggestion(agent, names_path))
            .collect()
    }

    fn matched_path_suggestions(&self, typed: &str) -> Vec<Suggestion> {
        best_matches(&self.working_dir_paths.indexed, typed, MAX_MATCHED_PATHS)
            .into_iter()
            .map(|path| Suggestion {
                label: path.to_owned(),
                hint: String::new(),
                replacement: path_mention(path, path.ends_with('/')),
            })
            .collect()
    }

    pub(super) fn offers_agent(&self, name: &str) -> bool {
        self.agents.iter().any(|agent| agent.name == name)
    }
}

/// Whether a mention's `target` is written as a path, a bare `~` included.
fn written_as_path(target: &str) -> bool {
    target == "~" || is_path(target)
}

/// The row that mentions `agent`. One that reads files goes on to the path it is to read
/// unless the message `names_path` already.
fn agent_suggestion(agent: &OfferedAgent, names_path: bool) -> Suggestion {
    let mention = format!("@{}", agent.name);
    let next = if agent.reads_files && !names_path {
        "@"
    } else {
        ""
    };
    Suggestion {
        replacement: format!("{mention} {next}"),
        label: mention,
        hint: agent.description.clone(),
    }
}

fn listed_path_suggestions(target: &str) -> Vec<Suggestion> {
    if target == "~" {
        return vec![Suggestion {
            label: "~/".to_owned(),
            hint: String::new(),
            replacement: "@~/".to_owned(),
        }];
    }
    path_entries(target)
        .into_iter()
        .map(|entry| Suggestion {
            replacement: path_mention(&entry.path, entry.is_dir),
            label: entry.name,
            hint: String::new(),
        })
        .collect()
}

/// The mention of `path`, quoted when it holds whitespace. A directory's is left open so
/// the path can go on; a file's ends in a space.
fn path_mention(path: &str, is_dir: bool) -> String {
    match (path.contains(char::is_whitespace), is_dir) {
        (false, true) => format!("@{path}"),
        (false, false) => format!("@{path} "),
        (true, true) => format!("@\"{path}"),
        (true, false) => format!("@\"{path}\" "),
    }
}

/// The entries of the directory `typed` is in whose names its last component begins, by
/// name, with hidden ones only once that component starts with a dot. Empty when the
/// directory cannot be read.
fn path_entries(typed: &str) -> Vec<PathEntry> {
    let (typed_dir, prefix) = match typed.rfind('/') {
        Some(slash) => typed.split_at(slash + 1),
        None => ("", typed),
    };
    let dir = if typed_dir.is_empty() {
        PathBuf::from(".")
    } else {
        expand_tilde_from_env(typed_dir)
    };
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries: Vec<PathEntry> = read_dir
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let offered =
                name.starts_with(prefix) && (prefix.starts_with('.') || !name.starts_with('.'));
            offered.then(|| {
                let is_dir = entry.file_type().is_ok_and(|kind| {
                    kind.is_dir() || (kind.is_symlink() && entry.path().is_dir())
                });
                let name = if is_dir { format!("{name}/") } else { name };
                PathEntry {
                    path: format!("{typed_dir}{name}"),
                    name,
                    is_dir,
                }
            })
        })
        .collect();
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    entries
}
