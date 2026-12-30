//! The sub-agents the daemon's relays run, which a turn or a task can be handed to by name
//! with the files and directories it reads.

use std::fs;
use std::io;
use std::sync::Arc;

use thiserror::Error;

use assistd_config::AgentSpec;
use assistd_ipc::{Handoff, OfferedAgent};
use assistd_tools::policy::on_blocking_pool;
use assistd_utils::path::{expand_tilde_from_env, is_showable};

use crate::orchestration::text_tokens;

/// Why a turn or a task cannot be handed to the sub-agent it names.
#[derive(Debug, Error)]
pub enum HandoffRefused {
    #[error(
        "the daemon offers no sub-agent named {0:?}; one saved since it started needs a restart"
    )]
    UnknownAgent(String),

    #[error("the sub-agent {0:?} reads no files, so it cannot be handed any")]
    ReadsNoFiles(String),

    #[error("{0} cannot be handed to a sub-agent: it is not an absolute or ~/ path")]
    RelativeInput(String),

    #[error("{input} cannot be handed to a sub-agent: {source}")]
    UnreadableInput {
        input: String,
        #[source]
        source: io::Error,
    },

    #[error("{0} cannot be handed to a sub-agent: it has no name to be shown under")]
    UnnamedInput(String),

    #[error(
        "{0:?} cannot be handed to a sub-agent: its path holds a line break, an invisible \
         character or a chat-template token"
    )]
    UnshowableInput(String),

    #[error(
        "the files handed over hold about {}k tokens of text, more than one sub-agent can \
         get through (about {}k): hand over fewer or smaller files, or their directory",
        .tokens.div_ceil(1000),
        .limit / 1000
    )]
    InputsTooLarge { tokens: u64, limit: u64 },
}

impl HandoffRefused {
    /// Whether the refusal is for a path that does not exist, which a later run may find.
    pub(crate) fn names_missing_file(&self) -> bool {
        matches!(
            self,
            Self::UnreadableInput { source, .. } if source.kind() == io::ErrorKind::NotFound
        )
    }
}

/// A handoff the daemon checked: its sub-agent is offered and its inputs can be handed over.
#[derive(Debug, Clone)]
pub struct AcceptedHandoff {
    pub(crate) handoff: Handoff,
    /// Whether an input is a directory, which the sub-agent searches rather than reads
    /// through, so the relay sizes none of its inputs.
    pub(crate) searches: bool,
}

/// The definitions a `relay` call may name, and the tokens of text the files handed to one
/// may hold; no definitions while the model has no tools.
#[derive(Debug, Clone, Default)]
pub struct OfferedAgents {
    agents: Arc<[Arc<AgentSpec>]>,
    input_limit_tokens: u64,
}

impl OfferedAgents {
    pub(crate) fn new(agents: &[Arc<AgentSpec>], input_limit_tokens: u64) -> Self {
        Self {
            agents: agents.into(),
            input_limit_tokens,
        }
    }

    /// Errors when no definition has the name `handoff` gives, the one that does may not
    /// read the inputs it is handed, an input is not a regular file or a directory at an
    /// absolute or `~/` path that is showable, or the files among them hold too much text.
    pub async fn check(&self, handoff: Handoff) -> Result<AcceptedHandoff, HandoffRefused> {
        let Some(spec) = self
            .agents
            .iter()
            .find(|spec| spec.name.as_str() == handoff.agent)
        else {
            return Err(HandoffRefused::UnknownAgent(handoff.agent));
        };
        if !spec.tools.reads_files() && !handoff.inputs.is_empty() {
            return Err(HandoffRefused::ReadsNoFiles(handoff.agent));
        }
        let limit = self.input_limit_tokens;
        on_blocking_pool(move || {
            let searches = holds_directory(&handoff.inputs, limit)?;
            Ok(AcceptedHandoff { handoff, searches })
        })
        .await
    }

    /// Each definition as a client is told of it.
    pub fn listed(&self) -> Vec<OfferedAgent> {
        self.agents
            .iter()
            .map(|spec| OfferedAgent {
                name: spec.name.as_str().to_owned(),
                description: spec.description.clone(),
                reads_files: spec.tools.reads_files(),
            })
            .collect()
    }
}

/// Whether a directory is among `inputs`. Errors unless each is a regular file or a
/// directory at a showable absolute or `~/` path with a name of its own, and the files
/// together hold at most `limit` tokens of text; a directory is not sized.
fn holds_directory(inputs: &[String], limit: u64) -> Result<bool, HandoffRefused> {
    let mut file_bytes: u64 = 0;
    let mut directory = false;
    for input in inputs {
        let path = expand_tilde_from_env(input);
        if !is_showable(&path) {
            return Err(HandoffRefused::UnshowableInput(input.clone()));
        }
        if !path.is_absolute() {
            return Err(HandoffRefused::RelativeInput(input.clone()));
        }
        if path.file_name().is_none() {
            return Err(HandoffRefused::UnnamedInput(input.clone()));
        }
        let unreadable = |source| HandoffRefused::UnreadableInput {
            input: input.clone(),
            source,
        };
        let meta = fs::metadata(&path).map_err(unreadable)?;
        if meta.is_dir() {
            directory = true;
        } else if meta.is_file() {
            file_bytes = file_bytes.saturating_add(meta.len());
        } else {
            return Err(unreadable(io::Error::new(
                io::ErrorKind::InvalidInput,
                "not a regular file or directory",
            )));
        }
    }
    let tokens = text_tokens(file_bytes);
    if tokens > limit {
        return Err(HandoffRefused::InputsTooLarge { tokens, limit });
    }
    Ok(directory)
}

#[cfg(test)]
mod tests {
    use assistd_config::Config;

    use super::*;

    #[tokio::test]
    async fn a_handoff_takes_files_that_fit_one_sub_agent_and_directories_of_any_size() {
        let dir = tempfile::tempdir().unwrap();
        let path_of = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
        fs::write(dir.path().join("notes.txt"), "x".repeat(400)).unwrap();
        fs::write(dir.path().join("log.txt"), "x".repeat(4000)).unwrap();
        fs::create_dir(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/big.rs"), "x".repeat(40_000)).unwrap();
        let agents: Vec<Arc<AgentSpec>> = AgentSpec::built_ins(&Config::default())
            .into_iter()
            .map(Arc::new)
            .collect();
        let offered = OfferedAgents::new(&agents, 1000);
        let handed = |inputs: &[String]| Handoff {
            agent: "file_review".into(),
            inputs: inputs.to_vec(),
        };

        let files = offered.check(handed(&[path_of("notes.txt")])).await;
        let directory = offered
            .check(handed(&[path_of("notes.txt"), path_of("src")]))
            .await;
        let root = offered.check(handed(&["/".into()])).await;
        let missing = offered.check(handed(&[path_of("gone.txt")])).await;
        let relative = offered.check(handed(&["notes.txt".into()])).await;
        fs::write(dir.path().join("a\tb.txt"), "x").unwrap();
        let disguised = offered.check(handed(&[path_of("a\tb.txt")])).await;
        let too_large = offered
            .check(handed(&[path_of("notes.txt"), path_of("log.txt")]))
            .await;

        assert!(
            matches!(&files, Ok(accepted) if !accepted.searches),
            "{files:?}"
        );
        assert!(
            matches!(&directory, Ok(accepted) if accepted.searches),
            "{directory:?}"
        );
        assert!(
            matches!(root, Err(HandoffRefused::UnnamedInput(_))),
            "{root:?}"
        );
        assert!(
            matches!(&missing, Err(refused) if refused.names_missing_file()),
            "{missing:?}"
        );
        assert!(
            matches!(relative, Err(HandoffRefused::RelativeInput(_))),
            "{relative:?}"
        );
        assert!(
            matches!(disguised, Err(HandoffRefused::UnshowableInput(_))),
            "{disguised:?}"
        );
        assert!(
            matches!(
                too_large,
                Err(HandoffRefused::InputsTooLarge {
                    tokens: 1100,
                    limit: 1000
                })
            ),
            "{too_large:?}"
        );
    }
}
