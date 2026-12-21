//! The user's instructions, history window, sampling and chat TUI theme configuration.

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroU64};

use serde::{Deserialize, Serialize};

use crate::defaults::{nz32, nz64, temperature};
use crate::settings::{DescribeSettings, describe_fields};
use crate::theme::{ThemeConfig, ThemeName};
use crate::values::{NonBlankString, PresencePenalty, Temperature};
use crate::voice::UnitInterval;

/// The user's instructions, history window and sampling. Sampler fields left `None`
/// are omitted from requests, so llama-server applies its own default.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ChatConfig {
    /// The user's own instructions to the assistant, such as tone and standing
    /// preferences. They follow the daemon's instructions in the first message
    /// of every request; empty adds nothing.
    pub instructions: String,
    /// Approximate token budget for system prompt plus history; older
    /// messages are summarized past it. Together with `max_response_tokens`,
    /// must fit in 90% of `model.context_length`.
    pub max_history_tokens: NonZeroU32,
    /// Target summary length in tokens. Must be below `max_history_tokens`.
    pub summary_target_tokens: NonZeroU32,
    /// Sampling temperature, `0.0..=2.0`.
    pub temperature: Temperature,
    /// Max tokens per model response, reasoning included; a response that
    /// hits it is discarded and retried. See `max_history_tokens` for the
    /// bound.
    pub max_response_tokens: NonZeroU32,
    /// Max tokens the model may think for in one response before the server
    /// ends its thinking and it must act. Must be below `max_response_tokens`.
    pub max_reasoning_tokens: NonZeroU32,
    /// Seconds to the first streamed byte (prompt prefill), for a summary
    /// too; generation itself is unbounded.
    pub request_timeout_secs: NonZeroU64,
    /// Nucleus sampling cutoff, `0.0..=1.0`.
    pub top_p: Option<UnitInterval>,
    /// Top-k sampling cutoff: sample only from the k most likely tokens.
    pub top_k: Option<NonZeroU32>,
    /// Min-p sampling cutoff, `0.0..=1.0`.
    pub min_p: Option<UnitInterval>,
    /// `-2.0..=2.0`.
    pub presence_penalty: Option<PresencePenalty>,
    /// `reasoning_effort` chat-template variable sent with every request that lets the
    /// model think, e.g. `low`. Valid values depend on the model's template; `None` keeps
    /// the template's default. Must not be blank.
    pub reasoning_effort: Option<NonBlankString>,
    /// Colors of the chat TUI.
    pub theme: ThemeConfig,
    /// Themes saved from the settings panel, by name.
    pub themes: BTreeMap<ThemeName, ThemeConfig>,
}

impl DescribeSettings for ChatConfig {
    describe_fields! {
        instructions => (
            "your instructions",
            "Tone and standing preferences, added to what the assistant is always told",
            prose
        ),
        max_history_tokens => (
            "history budget (tokens)",
            "Prompt and history budget; older messages are summarized past it",
            advanced
        ),
        summary_target_tokens => (
            "summary length (tokens)",
            "Target length of a history summary; below the history budget",
            advanced
        ),
        temperature => ("temperature", "Sampling randomness, 0.0 to 2.0"),
        max_response_tokens => (
            "max reply length (tokens)",
            "Longest reply, thinking included; longer replies are retried"
        ),
        max_reasoning_tokens => (
            "max thinking (tokens)",
            "Longest the model may think before it must act",
            advanced
        ),
        request_timeout_secs => (
            "first-token timeout (s)",
            "Longest wait for the first streamed byte of a reply",
            advanced
        ),
        top_p => ("top-p cutoff", "Nucleus sampling cutoff, 0.0 to 1.0", advanced),
        top_k => ("top-k cutoff", "Sample only from the k most likely tokens", advanced),
        min_p => ("min-p cutoff", "Min-p sampling cutoff, 0.0 to 1.0", advanced),
        presence_penalty => (
            "presence penalty",
            "Penalty on tokens already used, -2.0 to 2.0",
            advanced
        ),
        reasoning_effort => (
            "reasoning effort",
            "Template's reasoning_effort value, e.g. low; unset keeps its default",
            advanced
        ),
        theme => nested,
        #[consumer(SettingsPanel)]
        themes => ("themes", "Load a built-in or saved theme, or save the current colors"),
    }
}

impl Default for ChatConfig {
    fn default() -> Self {
        Self {
            instructions: "Answer precisely and in a conversational tone, and keep it short."
                .to_owned(),
            max_history_tokens: nz32(24000),
            summary_target_tokens: nz32(1000),
            temperature: temperature(0.7),
            max_response_tokens: nz32(4096),
            max_reasoning_tokens: nz32(512),
            request_timeout_secs: nz64(120),
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            reasoning_effort: None,
            theme: ThemeConfig::default(),
            themes: BTreeMap::new(),
        }
    }
}

impl ChatConfig {
    /// `max_tokens` for the summarization call: 20% above the target so the
    /// model can finish its sentence.
    pub fn max_summary_tokens(&self) -> u32 {
        self.summary_target_tokens.get().saturating_mul(6) / 5
    }
}
