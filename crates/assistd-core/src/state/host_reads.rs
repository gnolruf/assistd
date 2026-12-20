//! `BranchHostReads`: what the history of the user's active branch has read from this machine.

use tokio::sync::Mutex;
use tracing::warn;

use assistd_memory::{BranchId, HistoryRow, HistoryScope, MessageKind, TranscriptStore};
use assistd_tools::HostReads;

/// The reads of the branch the last turn ran on, shared by its turns. Another branch's are
/// found again in its saved rows.
#[derive(Debug, Default)]
pub(super) struct BranchHostReads {
    tracked: Mutex<Option<(Option<BranchId>, HostReads)>>,
}

impl BranchHostReads {
    /// The reads of `branch`, `None` being a session with nothing saved: those the last turn
    /// recorded if it ran on `branch`, else what its saved tool results recorded.
    pub(super) async fn of(
        &self,
        branch: Option<BranchId>,
        transcripts: &dyn TranscriptStore,
    ) -> HostReads {
        let mut tracked = self.tracked.lock().await;
        if let Some((of, host_reads)) = tracked.as_ref()
            && *of == branch
        {
            return host_reads.clone();
        }
        let host_reads = match branch {
            Some(branch) => saved_host_reads(branch, transcripts).await,
            None => HostReads::default(),
        };
        *tracked = Some((branch, host_reads.clone()));
        host_reads
    }
}

/// A branch that cannot be loaded counts as having read this machine.
async fn saved_host_reads(branch: BranchId, transcripts: &dyn TranscriptStore) -> HostReads {
    let seen = match transcripts.load_branch(branch, HistoryScope::Whole).await {
        Ok(history) => rows_read_host(&history.rows),
        Err(e) => {
            warn!(
                target: "assistd::policy",
                error = %e,
                "load_branch failed; treating the branch as having read this machine"
            );
            true
        }
    };
    HostReads::known(seen)
}

/// Whether a saved tool result among `rows` read this machine.
pub(crate) fn rows_read_host(rows: &[HistoryRow]) -> bool {
    rows.iter().any(|row| {
        matches!(
            row.message.kind,
            MessageKind::Tool {
                read_host: true,
                ..
            }
        )
    })
}

#[cfg(test)]
mod tests {
    use assistd_memory::{
        BranchSummary, PersistedMessage, SessionId, SqliteHandle, SqliteTranscriptStore,
        ToolOutcome,
    };

    use super::*;

    #[tokio::test]
    async fn a_branch_has_still_read_this_machine_once_a_summary_stands_in_for_its_reads() {
        let temp = tempfile::tempdir().unwrap();
        let handle = SqliteHandle::open(&temp.path().join("memory.db"))
            .await
            .unwrap();
        let transcripts = SqliteTranscriptStore::new(handle);
        let branch = transcripts
            .begin_session_with_main_branch(SessionId::new())
            .await
            .unwrap();
        let reading_turn = transcripts
            .begin_turn(branch, PersistedMessage::user("what do my notes say?"))
            .await
            .unwrap()
            .turn;
        let outcome = ToolOutcome {
            exit_code: 0,
            duration_ms: 1,
        };
        let host_read = PersistedMessage::tool_result("the notes", "call-a", "run", outcome, true);
        transcripts
            .append_message_to_branch(branch, reading_turn, host_read)
            .await
            .unwrap();
        let kept_from_seq = transcripts
            .begin_turn(branch, PersistedMessage::user("and now?"))
            .await
            .unwrap()
            .message
            .seq;
        let summary = BranchSummary {
            kept_from_seq,
            steps_folded_through: None,
            compacted_after_seq: kept_from_seq,
            content: "the user's notes were read".into(),
            duration_ms: 0,
        };
        transcripts
            .record_branch_summary(branch, summary)
            .await
            .unwrap();

        let host_reads = BranchHostReads::default()
            .of(Some(branch), &transcripts)
            .await;

        assert!(host_reads.seen());
    }
}
