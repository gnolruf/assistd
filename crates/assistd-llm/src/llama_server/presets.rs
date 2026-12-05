//! The presets file the router reads at launch: the slots and context every model
//! loads with, and the OCR model under a name, one slot and a context of its own.

use std::fs;
use std::io::{self, ErrorKind};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::page_transcriber::MAX_TRANSCRIPTION_TOKENS;

/// The name the router serves the OCR model under. A preset named after the model
/// itself would stop the router downloading it.
pub const OCR_MODEL_ALIAS: &str = "assistd-ocr";

/// Most tokens the image of one rendered page takes; 4,094 were measured.
const PAGE_IMAGE_TOKENS: u32 = 4_100;

/// Tokens kept for the prompt and the chat template around a page image.
const PAGE_PROMPT_TOKENS: u32 = 512;

/// The context the OCR model loads with: one page image, its prompt and its
/// transcription.
const OCR_CONTEXT_TOKENS: u32 = PAGE_IMAGE_TOKENS + PAGE_PROMPT_TOKENS + MAX_TRANSCRIPTION_TOKENS;

/// Where the router's presets file is written, and the OCR model it defines.
#[derive(Debug, Clone)]
pub struct ModelPresets {
    path: Arc<Path>,
    ocr_model: Option<Arc<str>>,
}

impl ModelPresets {
    /// Presets written to `path` that serve `ocr_model`, a Hugging Face name, as
    /// [`OCR_MODEL_ALIAS`] when there is one.
    pub fn new(path: PathBuf, ocr_model: Option<&str>) -> Self {
        Self {
            path: path.into(),
            ocr_model: ocr_model.map(Arc::from),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Write the file for a router whose other models load with `slots` slots of
    /// `context_length` tokens each. Errors on an OCR model name that holds a control
    /// character.
    pub(crate) fn write(&self, context_length: NonZeroU32, slots: NonZeroU32) -> io::Result<()> {
        let presets = render(context_length, slots, self.ocr_model.as_deref())?;
        if let Some(dir) = self.path.parent() {
            fs::create_dir_all(dir)?;
        }
        fs::write(&self.path, presets)
    }
}

/// The file's text: a key is a server flag without its dashes, `[*]` holds what
/// every model loads with, and a named section overrides it for that model. The
/// server divides `ctx-size` evenly among the slots `parallel` names.
fn render(
    context_length: NonZeroU32,
    slots: NonZeroU32,
    ocr_model: Option<&str>,
) -> io::Result<String> {
    let ocr_section = ocr_model.map(ocr_section).transpose()?.unwrap_or_default();
    let all_slots_context = u64::from(context_length.get()) * u64::from(slots.get());
    Ok(format!(
        "version = 1\n\n[*]\nparallel = {slots}\nctx-size = {all_slots_context}\n{ocr_section}"
    ))
}

fn ocr_section(model: &str) -> io::Result<String> {
    if model.chars().any(char::is_control) {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "documents.ocr.model holds a control character",
        ));
    }
    Ok(format!(
        "\n[{OCR_MODEL_ALIAS}]\nhf-repo = {model}\nparallel = 1\nctx-size = {OCR_CONTEXT_TOKENS}\n"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_slot_gets_the_whole_context_and_the_ocr_model_one_slot_in_a_section_of_its_own() {
        let context = NonZeroU32::new(65_536).expect("non-zero");
        let slots = |count| NonZeroU32::new(count).expect("non-zero");
        assert_eq!(
            render(context, slots(1), None).unwrap(),
            "version = 1\n\n[*]\nparallel = 1\nctx-size = 65536\n"
        );
        assert_eq!(
            render(context, slots(3), Some("ggml-org/GLM-OCR-GGUF:Q8_0")).unwrap(),
            "version = 1\n\n[*]\nparallel = 3\nctx-size = 196608\n\n[assistd-ocr]\n\
             hf-repo = ggml-org/GLM-OCR-GGUF:Q8_0\nparallel = 1\nctx-size = 8708\n"
        );
        let injected = render(context, slots(1), Some("a/b:Q8_0\n[*]\ntools = all"));
        assert_eq!(injected.unwrap_err().kind(), ErrorKind::InvalidInput);
    }
}
