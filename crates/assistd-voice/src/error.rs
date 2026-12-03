//! Typed errors for the [`VoiceInput`](crate::VoiceInput) and
//! [`VoiceOutput`](crate::VoiceOutput) traits and for calls into the voice worker.

use std::time::Duration;

use assistd_utils::pipe_worker::CallError;
use thiserror::Error;

/// Errors surfaced by [`VoiceInput`](crate::VoiceInput) implementations.
#[derive(Debug, Error)]
pub enum VoiceInputError {
    #[error("audio capture error: {0}")]
    Capture(#[from] crate::mic::AudioCaptureError),

    #[error("transcription error: {0}")]
    Transcription(#[from] crate::transcribe::TranscriptionError),

    #[error("capture task panicked: {0}")]
    ConsumerPanic(#[source] tokio::task::JoinError),

    #[error(transparent)]
    Worker(#[from] VoiceWorkerError),
}

/// Errors surfaced by [`VoiceOutput`](crate::VoiceOutput) implementations.
#[derive(Debug, Error)]
pub enum VoiceOutputError {
    #[error("speech synthesis failed: {0}")]
    Synthesis(#[source] crate::tts::SpeechError),

    #[error("speech playback failed: {0}")]
    Playback(#[source] crate::tts::SpeechError),

    #[error(transparent)]
    Worker(#[from] VoiceWorkerError),
}

/// A call into the voice worker process that did not succeed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum VoiceWorkerError {
    /// No worker is running to take the call.
    #[error("the voice worker is not running")]
    NotRunning,
    /// The worker exited before it answered.
    #[error("the voice worker exited")]
    Exited,
    /// The worker missed the call's deadline and is being restarted.
    #[error("the voice worker did not answer within {deadline:?}; restarting it")]
    Unresponsive { deadline: Duration },
    /// The worker left its input unread and is being restarted.
    #[error("the voice worker stopped reading its input; restarting it")]
    Stalled,
    /// The worker answered with this failure.
    #[error("{0}")]
    Failed(String),
}

impl From<CallError> for VoiceWorkerError {
    fn from(error: CallError) -> Self {
        match error {
            CallError::NotRunning => Self::NotRunning,
            CallError::Exited => Self::Exited,
            CallError::Unresponsive { deadline } => Self::Unresponsive { deadline },
            CallError::Stalled => Self::Stalled,
        }
    }
}
