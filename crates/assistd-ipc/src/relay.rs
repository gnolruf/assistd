//! A relay's plan, how each of its steps ended, the sub-agents a relay can run, and the
//! handoff that names one for a turn.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// One step of a relay's plan, as announced before any step runs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RelayStepPlan {
    /// A few words naming the work, for a client to show.
    pub description: String,
    pub task: String,
    /// The name of the kind of sub-agent the step runs, such as `web_research`.
    pub agent: String,
    /// The numbers, counted from 1, of the earlier steps whose reports it is handed, in
    /// ascending order; empty for a step handed none.
    pub after: Vec<u32>,
}

/// How a relay step ended.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RelayStepEnd {
    /// It reported, and what it wrote is saved whole in `answer_file`.
    Answered { answer_file: PathBuf },
    /// It ended without a report.
    Failed { message: String },
}

/// One kind of sub-agent the daemon offers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OfferedAgent {
    /// What a [`Handoff`] names to hand work to it.
    pub name: String,
    /// When to pick it.
    pub description: String,
    /// Whether it reads the files a handoff names; one that does not is handed none.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reads_files: bool,
}

/// The sub-agent a turn or a task run is handed to: the daemon starts it on the turn's own
/// text, and the model answers from its report.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Handoff {
    /// The name of an [`OfferedAgent`].
    pub agent: String,
    /// The files and directories the sub-agent may read, each an absolute or `~/` path.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<String>,
}
