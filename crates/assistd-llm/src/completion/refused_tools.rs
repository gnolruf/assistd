//! The tool schemas llama-server cannot serve a request with.

use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::Value;

/// Tools the server has refused, as they were offered, which stay refused until the daemon
/// restarts; and those of them one client has reported leaving out.
#[derive(Debug, Default)]
pub(super) struct RefusedTools {
    /// Shared by every client of the server.
    refused: Arc<Mutex<Vec<Value>>>,
    reported: Mutex<Vec<Value>>,
}

impl RefusedTools {
    /// The same refused tools, none of them reported yet.
    pub(super) fn for_another_client(&self) -> Self {
        Self {
            refused: Arc::clone(&self.refused),
            reported: Mutex::default(),
        }
    }

    pub(super) fn add(&self, tool: Value) {
        self.refused.lock().push(tool);
    }

    /// `tools` split into those to offer and the refused ones.
    pub(super) fn split(&self, tools: Vec<Value>) -> (Vec<Value>, Vec<Value>) {
        let refused = self.refused.lock();
        tools.into_iter().partition(|tool| !refused.contains(tool))
    }

    pub(super) fn unreported(&self, mut left_out: Vec<Value>) -> Vec<Value> {
        let reported = self.reported.lock();
        left_out.retain(|tool| !reported.contains(tool));
        left_out
    }

    pub(super) fn mark_reported(&self, tools: Vec<Value>) {
        self.reported.lock().extend(tools);
    }
}

/// The names of `tools`, comma-separated.
pub(super) fn tool_names(tools: &[Value]) -> String {
    let names: Vec<&str> = tools
        .iter()
        .filter_map(|tool| tool["function"]["name"].as_str())
        .collect();
    names.join(", ")
}
