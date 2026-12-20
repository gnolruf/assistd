//! Tool calls a restart left without a result: each is answered in its history as cut
//! off, and a `relay` call whose plan was stored is told how to resume it.

use tracing::{info, warn};

use assistd_ipc::RelayCallId;
use assistd_memory::{
    BranchId, MemoryError, PersistedMessage, ToolOutcome, ToolTrace, TranscriptStore,
    UnansweredCall,
};

use crate::orchestration::resume_hint;

/// What a tool call the daemon stopped under is answered with, after its tool's name.
const CUT_OFF: &str = "the daemon stopped while this call ran, so it has no result.";

/// Answer as cut off the tool calls on every branch where a `relay` call that was stored
/// while it ran has no result. A branch that cannot be written is logged and left.
pub async fn answer_cut_off_relays(store: &dyn TranscriptStore) {
    let branches = match store.branches_with_cut_off_relays().await {
        Ok(branches) => branches,
        Err(e) => {
            warn!(target: "assistd::memory", error = %e, "cannot look for relay calls a restart cut off");
            return;
        }
    };
    for branch in branches {
        match answer_cut_off_calls(store, branch).await {
            Ok(answered) => {
                info!(target: "assistd::memory", %branch, answered, "answered the tool calls a restart cut off");
            }
            Err(e) => {
                warn!(target: "assistd::memory", %branch, error = %e, "cannot answer the tool calls a restart cut off");
            }
        }
    }
}

/// Answer as cut off each tool call of the newest step on `branch` that has no result,
/// and return how many there were.
pub(crate) async fn answer_cut_off_calls(
    store: &dyn TranscriptStore,
    branch: BranchId,
) -> Result<usize, MemoryError> {
    let unanswered = store.unanswered_calls(branch).await?;
    let answered = unanswered.len();
    for UnansweredCall { turn, call, relay } in unanswered {
        let outcome = ToolOutcome {
            exit_code: -1,
            duration_ms: 0,
        };
        let result = cut_off_result(&call.name, relay);
        let message = PersistedMessage::tool_result(result, call.id, call.name, outcome, false);
        let trace = ToolTrace {
            relay_call: relay,
            ..ToolTrace::default()
        };
        store
            .append_tool_result(branch, turn, message, trace)
            .await?;
    }
    Ok(answered)
}

/// The result of a call of the tool named `tool` that was cut off, which for a `relay`
/// call stored as `relay` says how its plan is resumed.
fn cut_off_result(tool: &str, relay: Option<RelayCallId>) -> String {
    let resume = relay.map(|call| format!("\n{}", resume_hint(call)));
    let resume = resume.unwrap_or_default();
    format!("[error] {tool}: {CUT_OFF}{resume}\n[exit:-1 | 0ms]")
}

#[cfg(test)]
mod tests {
    use assistd_memory::{
        HistoryScope, NewRelayCall, PersistedToolCall, SessionId, SqliteHandle,
        SqliteTranscriptStore,
    };
    use serde_json::Value;

    use super::*;

    #[tokio::test]
    async fn the_calls_a_restart_cut_off_are_answered_once_and_the_relay_names_its_stored_plan() {
        let temp = tempfile::tempdir().unwrap();
        let handle = SqliteHandle::open(&temp.path().join("memory.db"))
            .await
            .unwrap();
        let store = SqliteTranscriptStore::new(handle);
        let branch = store
            .begin_session_with_main_branch(SessionId::new())
            .await
            .unwrap();
        let opened = store.begin_turn(branch, PersistedMessage::user("research it"));
        let turn = opened.await.unwrap().turn;
        let requested = |id: &str, name: &str| PersistedToolCall {
            id: id.into(),
            name: name.into(),
            arguments: Value::Null,
        };
        let calls = vec![requested("c-1", "relay"), requested("c-2", "run")];
        let step = PersistedMessage::assistant_tool_calls("", calls, None);
        store
            .append_message_to_branch(branch, turn, step)
            .await
            .unwrap();
        let plan = NewRelayCall {
            tool_call_id: "c-1".into(),
            arguments: r#"{"steps":[]}"#.into(),
        };
        let stored_as = store.begin_relay_call(branch, turn, plan).await.unwrap();

        answer_cut_off_relays(&store).await;
        answer_cut_off_relays(&store).await;

        let history = store.load_branch(branch, HistoryScope::Whole).await;
        let rows = history.unwrap().rows;
        let [_prompt, _step, relay, run] = rows.as_slice() else {
            panic!("each call is answered once: {rows:?}");
        };
        let resume = format!(r#"relay {{"resume": {stored_as}}}"#);
        assert!(relay.message.content.contains(&resume), "{relay:?}");
        assert!(
            run.message.content.starts_with("[error] run: the daemon"),
            "{run:?}"
        );
        let still_cut_off = store.branches_with_cut_off_relays().await.unwrap();
        assert!(still_cut_off.is_empty(), "{still_cut_off:?}");
    }
}
