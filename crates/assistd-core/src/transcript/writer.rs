//! The single task that writes transcripts, in the order the writes were queued.

use std::sync::{Arc, OnceLock};

use tokio::sync::{mpsc, oneshot};
use tracing::{debug, warn};

use assistd_ipc::RelayCallId;
use assistd_llm::CompactionCut;
use assistd_memory::{
    BranchId, EndedAgentRun, HistoryScope, MemoryError, NewRelayCall, PersistedAgentRun,
    PersistedMessage, ToolTrace, TranscriptStore, TurnId, TurnStats,
};

use super::seq_ledger::{RowRole, SeqLedger, SharedLedger};

/// Writes that may wait on the store before a turn queueing another waits too.
pub(super) const WRITE_QUEUE_CAPACITY: usize = 256;

/// Where a turn's messages are written: the branch current when the turn
/// opened, and the turn's row once the write opening it has landed.
#[derive(Debug, Clone)]
pub(crate) struct PersistTarget {
    branch: BranchId,
    turn: Arc<OnceLock<TurnId>>,
    ledger: SharedLedger,
}

impl PersistTarget {
    /// A target on `branch` for a turn of the history `ledger` follows.
    pub(super) fn new(branch: BranchId, ledger: SharedLedger) -> Self {
        Self {
            branch,
            turn: Arc::default(),
            ledger,
        }
    }

    /// A target on `branch` that adds to its stored `turn`, of the history `ledger` follows.
    pub(super) fn continuing(branch: BranchId, ledger: SharedLedger, turn: TurnId) -> Self {
        Self {
            branch,
            turn: Arc::new(OnceLock::from(turn)),
            ledger,
        }
    }

    pub(super) fn branch(&self) -> BranchId {
        self.branch
    }
}

/// One change to the runs of a `relay` call that is stored while it runs.
#[derive(Debug)]
pub(crate) enum RunsWrite {
    /// The call planned `runs`, numbered on from those it holds.
    Planned {
        call: RelayCallId,
        runs: Vec<PersistedAgentRun>,
    },
    Ended {
        call: RelayCallId,
        ended: Box<EndedAgentRun>,
    },
    /// Run `step` of the call hands on `handed_on` in place of what its end left.
    HandedOn {
        call: RelayCallId,
        step: u32,
        handed_on: String,
    },
}

/// One step for the transcript writer.
#[derive(Debug)]
pub(super) enum WriteCommand {
    /// Open the target's turn with `prompt` as its first message.
    OpenTurn {
        target: PersistTarget,
        prompt: PersistedMessage,
    },
    /// Go on writing to the stored turn the target was made with.
    ContinueTurn(PersistTarget),
    /// Append `msg` to the target's turn, with the trace its call left when it is a tool result.
    Message {
        target: PersistTarget,
        msg: PersistedMessage,
        trace: Option<ToolTrace>,
    },
    TurnStats {
        target: PersistTarget,
        stats: TurnStats,
    },
    /// Record `summary` as standing in for what `cut` leaves out of the target's history.
    Summary {
        target: PersistTarget,
        summary: String,
        cut: CompactionCut,
        duration_ms: u64,
    },
    /// Store that `call` of the target's turn started, answering with what it is stored
    /// as, `None` when it is not stored.
    BeginRelayCall {
        target: PersistTarget,
        call: NewRelayCall,
        stored: oneshot::Sender<Option<RelayCallId>>,
    },
    Runs(RunsWrite),
    /// Signal once every command queued before this one has been carried out.
    Barrier(oneshot::Sender<()>),
}

/// Carries out [`WriteCommand`]s one at a time, since the store assigns `seq`
/// in arrival order.
#[derive(Debug)]
pub(super) struct TranscriptWriter {
    transcripts: Arc<dyn TranscriptStore>,
    failed_writes: u64,
}

impl TranscriptWriter {
    pub(super) fn new(transcripts: Arc<dyn TranscriptStore>) -> Self {
        Self {
            transcripts,
            failed_writes: 0,
        }
    }

    /// Carry out `commands` until every sender is gone.
    pub(super) async fn run(mut self, mut commands: mpsc::Receiver<WriteCommand>) {
        while let Some(command) = commands.recv().await {
            match command {
                WriteCommand::OpenTurn { target, prompt } => self.open_turn(&target, prompt).await,
                WriteCommand::ContinueTurn(target) => self.read_ledger(&target).await,
                WriteCommand::Message { target, msg, trace } => {
                    self.append_message(&target, msg, trace).await;
                }
                WriteCommand::TurnStats { target, stats } => {
                    self.record_turn_stats(&target, stats).await;
                }
                WriteCommand::Summary {
                    target,
                    summary,
                    cut,
                    duration_ms,
                } => {
                    self.record_summary(&target, summary, cut, duration_ms)
                        .await;
                }
                WriteCommand::BeginRelayCall {
                    target,
                    call,
                    stored,
                } => {
                    let _ = stored.send(self.begin_relay_call(&target, call).await);
                }
                WriteCommand::Runs(write) => self.write_runs(write).await,
                WriteCommand::Barrier(landed) => {
                    let _ = landed.send(());
                }
            }
        }
    }

    /// Store `call` as one of the target's turn; `None` when the turn was never opened or
    /// the write failed, so the call's runs are stored with its result.
    async fn begin_relay_call(
        &mut self,
        target: &PersistTarget,
        call: NewRelayCall,
    ) -> Option<RelayCallId> {
        let turn = *target.turn.get()?;
        self.transcripts
            .begin_relay_call(target.branch, turn, call)
            .await
            .inspect_err(|e| {
                self.failed_writes += 1;
                warn!(
                    target: "assistd::memory",
                    error = %e,
                    failed_writes = self.failed_writes,
                    "failed to store a relay call as it starts; its plan cannot be resumed"
                );
            })
            .ok()
    }

    async fn write_runs(&mut self, write: RunsWrite) {
        let written = match write {
            RunsWrite::Planned { call, runs } => self.transcripts.plan_agent_runs(call, runs).await,
            RunsWrite::Ended { call, ended } => self.transcripts.end_agent_run(call, *ended).await,
            RunsWrite::HandedOn {
                call,
                step,
                handed_on,
            } => {
                self.transcripts
                    .hand_on_agent_run(call, step, handed_on)
                    .await
            }
        };
        if let Err(e) = written {
            self.failed_writes += 1;
            warn!(
                target: "assistd::memory",
                error = %e,
                failed_writes = self.failed_writes,
                "failed to store a relay call's runs as it ran (continuing)"
            );
        }
    }

    async fn open_turn(&mut self, target: &PersistTarget, prompt: PersistedMessage) {
        self.read_ledger(target).await;
        match self.transcripts.begin_turn(target.branch, prompt).await {
            Ok(opened) => {
                let _ = target.turn.set(opened.turn);
                target
                    .ledger
                    .record(RowRole::Question, Some(opened.message.seq));
            }
            Err(e) => {
                target.ledger.record(RowRole::Question, None);
                self.failed_writes += 1;
                warn!(
                    target: "assistd::memory",
                    error = %e,
                    failed_writes = self.failed_writes,
                    "failed to open the turn; none of it will be persisted (continuing)"
                );
            }
        }
    }

    /// Build the target's ledger from its branch when the history's
    /// history was replaced since it was last built.
    async fn read_ledger(&self, target: &PersistTarget) {
        if target.ledger.is_read() {
            return;
        }
        match self
            .transcripts
            .load_branch(target.branch, HistoryScope::Unsummarized)
            .await
        {
            Ok(history) => target
                .ledger
                .replace(SeqLedger::from_history(&history.rows)),
            Err(e) => warn!(
                target: "assistd::memory",
                error = %e,
                "failed to read the branch; a compaction this turn will not be persisted"
            ),
        }
    }

    async fn append_message(
        &mut self,
        target: &PersistTarget,
        msg: PersistedMessage,
        trace: Option<ToolTrace>,
    ) {
        let role = RowRole::of(&msg);
        let Some(&turn) = target.turn.get() else {
            target.ledger.record(role, None);
            self.failed_writes += 1;
            debug!(
                target: "assistd::memory",
                failed_writes = self.failed_writes,
                "turn was never opened; dropping message"
            );
            return;
        };
        let appended = match trace {
            Some(trace) => {
                self.transcripts
                    .append_tool_result(target.branch, turn, msg, trace)
                    .await
            }
            None => {
                self.transcripts
                    .append_message_to_branch(target.branch, turn, msg)
                    .await
            }
        };
        match appended {
            Ok(appended) => target.ledger.record(role, Some(appended.seq)),
            Err(e) => {
                target.ledger.record(role, None);
                self.mark_turn_incomplete(turn, &e).await;
            }
        }
    }

    /// Count the message of `turn` lost to `error` and flag the turn.
    async fn mark_turn_incomplete(&mut self, turn: TurnId, error: &MemoryError) {
        self.failed_writes += 1;
        warn!(
            target: "assistd::memory",
            %error,
            turn = turn.0,
            failed_writes = self.failed_writes,
            "failed to persist message; marking its turn incomplete (continuing)"
        );
        if let Err(e) = self.transcripts.mark_turn_incomplete(turn).await {
            warn!(
                target: "assistd::memory",
                error = %e,
                turn = turn.0,
                "failed to mark the turn incomplete"
            );
        }
    }

    async fn record_turn_stats(&mut self, target: &PersistTarget, stats: TurnStats) {
        let Some(&turn) = target.turn.get() else {
            return;
        };
        if let Err(e) = self.transcripts.record_turn_stats(turn, stats).await {
            self.failed_writes += 1;
            warn!(
                target: "assistd::memory",
                error = %e,
                failed_writes = self.failed_writes,
                "failed to persist turn stats (continuing)"
            );
        }
    }

    async fn record_summary(
        &mut self,
        target: &PersistTarget,
        content: String,
        cut: CompactionCut,
        duration_ms: u64,
    ) {
        let Some(seqs) = target.ledger.cut_at(cut) else {
            self.failed_writes += 1;
            warn!(
                target: "assistd::memory",
                failed_writes = self.failed_writes,
                "the compaction keeps from a message that was never stored; \
                 keeping the branch's earlier summary"
            );
            return;
        };
        let summary = seqs.summary(content, duration_ms);
        if let Err(e) = self
            .transcripts
            .record_branch_summary(target.branch, summary)
            .await
        {
            self.failed_writes += 1;
            warn!(
                target: "assistd::memory",
                error = %e,
                failed_writes = self.failed_writes,
                "failed to persist compaction summary (continuing)"
            );
        }
    }
}
