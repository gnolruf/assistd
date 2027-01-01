//! Document-search configuration: the directories indexed, which of their files are
//! left out, when their text is embedded, and the model that reads scanned pages.

use serde::{Deserialize, Serialize};

use crate::defaults::bounded;
use crate::settings::{DescribeSettings, describe_fields};
use crate::values::{AbsoluteDir, Bounded, NonBlankString};

const BYTES_PER_MB: u64 = 1024 * 1024;

/// Which directories are indexed for document search.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct DocumentsConfig {
    /// When `false`, no document is indexed or searched. Needs
    /// `embedding.enabled`.
    pub enabled: bool,
    /// Directories whose files are indexed, each absolute or starting with
    /// `~/`. With symlinks followed, none may be `/`, be or sit under another, or hold
    /// or sit under assistd's config, data, state or cache directory. A missing one is skipped.
    pub roots: Vec<AbsoluteDir>,
    /// Patterns in `.gitignore` syntax, matched against a path relative to its
    /// root; a file or directory one matches is not indexed.
    pub exclude: Vec<String>,
    /// Largest file indexed, in MB of 1024 × 1024 bytes, from 1 to 1024; a larger one
    /// is skipped. The daemon holds a file this large in memory while it is indexed.
    pub max_file_mb: Bounded<1, 1024>,
    /// Embed document text while the user's interaction is open: from a message's
    /// arrival until `tasks.resume_after_idle_secs` after its reply. When `false`,
    /// it waits for the interaction to end, at most one batch into a turn.
    pub embed_during_interaction: bool,
    /// Embed document text while a task run holds a model lane. When `false`, it
    /// waits for the run to end.
    pub embed_during_tasks: bool,
    /// Embed document text while the daemon sleeps for another process's VRAM
    /// (`sleep.gpu_monitor_enabled`). When `false`, it waits for the next wake.
    pub embed_during_gpu_sleep: bool,
    pub ocr: DocumentsOcrConfig,
}

impl DescribeSettings for DocumentsConfig {
    describe_fields! {
        enabled => ("enabled", "Indexes the folders below so the model can search them"),
        roots => (
            "indexed folders",
            "Folders whose files are indexed; none may hold another"
        ),
        exclude => (
            "excluded files",
            "Glob patterns, matched below each folder, for files left out"
        ),
        max_file_mb => (
            "max file size (MB)",
            "Files larger than this are skipped",
            advanced
        ),
        embed_during_interaction => (
            "embed while you chat",
            "Keep embedding document text during a chat instead of waiting for it to end",
            advanced
        ),
        embed_during_tasks => (
            "embed while tasks run",
            "Keep embedding document text while a task runs instead of waiting for it to end",
            advanced
        ),
        embed_during_gpu_sleep => (
            "embed during GPU sleep",
            "Keep embedding document text while asleep for another program's VRAM",
            advanced
        ),
        ocr => nested,
    }
}

impl Default for DocumentsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            roots: Vec::new(),
            exclude: Vec::new(),
            max_file_mb: bounded(20),
            embed_during_interaction: false,
            embed_during_tasks: false,
            embed_during_gpu_sleep: false,
            ocr: DocumentsOcrConfig::default(),
        }
    }
}

impl DocumentsConfig {
    /// `max_file_mb` expressed in bytes.
    pub fn max_file_bytes(&self) -> u64 {
        u64::from(self.max_file_mb.get()) * BYTES_PER_MB
    }

    /// `ocr.model` while `enabled`; `None` when no page is ever transcribed.
    pub fn ocr_model(&self) -> Option<&str> {
        self.ocr
            .model
            .as_ref()
            .filter(|_| self.enabled)
            .map(NonBlankString::as_str)
    }
}

/// The model that transcribes PDF pages without a text layer, one page image per
/// request, while the daemon is `Drowsy`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct DocumentsOcrConfig {
    /// HuggingFace model, as `owner/repo:quant`, the model server loads in the agent
    /// model's place with `model.gpu_layers` and `model.custom_args`. Unset, no page is
    /// transcribed. Never runs while `sleep.idle_to_drowsy_mins` is `0`.
    pub model: Option<NonBlankString>,
    /// Text sent after each page image, as the model's card gives it; empty sends
    /// the image alone.
    pub prompt: String,
}

impl DescribeSettings for DocumentsOcrConfig {
    describe_fields! {
        model => (
            "OCR model",
            "Model that reads scanned PDF pages while drowsy, as owner/repo:quant; unset for none"
        ),
        prompt => (
            "OCR prompt",
            "Text sent with each page image; empty for a model that takes none",
            advanced
        ),
    }
}

impl Default for DocumentsOcrConfig {
    fn default() -> Self {
        Self {
            model: None,
            prompt: "Text Recognition:".to_owned(),
        }
    }
}
