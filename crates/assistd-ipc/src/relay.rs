//! A relay's plan, how each of its steps ended and was checked, the sub-agents a relay can
//! run, and the handoff that names one for a turn.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// One step of a relay's plan, as announced before any step runs, one part of a map
/// step, as announced once its list is known, or one check of a step's answer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RelayStepPlan {
    /// A few words naming the work, for a client to show.
    pub description: String,
    /// For an item of a map, the item alone: its step holds the task they share. For a
    /// check, what the answer is checked for.
    pub task: String,
    /// The name of the kind of sub-agent the step runs, such as `web_research`.
    pub agent: String,
    /// The numbers, counted from 1, of the earlier steps whose reports it is handed, in
    /// ascending order; empty for a step handed none.
    pub after: Vec<u32>,
    /// Set on a step run once per item of a list, by a sub-agent each.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub map: Option<RelayMap>,
}

/// What a map step runs across, and how the reports of its items become one.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RelayMap {
    /// The list as the call names it, for a client to show.
    pub over: String,
    /// The task of each sub-agent that joins reports.
    pub join: String,
}

/// How a relay step ended.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RelayStepEnd {
    /// It reported, and what it wrote is saved whole in `answer_file`. `reused` when the
    /// step did not run: its report is the one it gave the call this one resumes.
    Answered { answer_file: PathBuf, reused: bool },
    /// It ended without a report.
    Failed { message: String },
}

/// What the checker of a step's answer made of it.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RelayVerdict {
    /// The answer stands as it is.
    Accept,
    /// The answer needs the changes the checker's report names.
    Revise,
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
