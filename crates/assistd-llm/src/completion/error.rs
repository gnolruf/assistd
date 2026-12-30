//! llama-server client errors.

use thiserror::Error;

/// Errors produced by [`crate::LlamaClient`].
#[derive(Debug, Error)]
pub enum LlamaClientError {
    #[error("HTTP transport error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("llama-server returned {status}: {body}")]
    Server { status: u16, body: String },

    #[error("SSE parse error: {0}")]
    Sse(String),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("summarization failed: {0}")]
    Summarize(String),

    /// llama-server refused the prompt as larger than its context window;
    /// `prompt_tokens` is the size it measured, when it reported one.
    #[error("the prompt exceeds llama-server's context window")]
    ContextOverflow { prompt_tokens: Option<u32> },

    /// The supervised llama-server was not serving, so nothing was sent.
    #[error("llama-server is not ready; request not sent")]
    NotReady,

    /// The supervised llama-server restarted while the request was in flight.
    #[error("llama-server restarted during the request")]
    Restarted,
}

impl LlamaClientError {
    /// Whether the server answered that it cannot serve the request as sent. It gives a tool
    /// schema it cannot convert either status.
    pub(super) fn is_refusal(&self) -> bool {
        matches!(
            self,
            Self::Server {
                status: 400 | 500,
                ..
            }
        )
    }
}
