//! The images a message mentions: read when it is submitted, and sent with it.

use std::path::Path;

use assistd_ipc::attachment::load_image_attachment;
use assistd_ipc::{Attachment, Handoff, ImageMime};
use assistd_utils::path::expand_tilde_from_env;
use ratatui_image::picker::Picker;
use ratatui_image::protocol::StatefulProtocol;

use super::{App, ChatEvent, MentionedImage, MessageWithImages};
use crate::mention::mentioned_paths;

impl App {
    /// The paths `text` mentions that are sent as images: those named as a format the model
    /// takes. None, with a line saying so, while the model takes no images.
    pub(super) fn images_to_attach(&mut self, text: &str) -> Vec<String> {
        let images: Vec<String> = mentioned_paths(text)
            .into_iter()
            .filter(|path| names_image(path))
            .collect();
        if self.vision_enabled || images.is_empty() {
            return images;
        }
        self.output
            .push_info("images not attached: the model does not take images");
        Vec::new()
    }

    /// Read and decode the files at `images` in the background, then send `text` with them;
    /// the result arrives as a [`ChatEvent`].
    pub(super) fn submit_with_images(
        &mut self,
        text: String,
        handoff: Option<Handoff>,
        images: Vec<String>,
    ) {
        self.set_notice("reading images…");
        let chat_tx = self.chat_tx.clone();
        let picker = self.picker.clone();
        self.tasks.spawn(async move {
            let event = match read_images(&images, picker.as_ref()).await {
                Ok(images) => ChatEvent::ImagesLoaded(Box::new(MessageWithImages {
                    text,
                    handoff,
                    images,
                })),
                Err(refusal) => ChatEvent::ImageRefused { text, refusal },
            };
            let _ = chat_tx.send(event).await;
        });
    }

    /// Say why the message was not sent, and put it back in an input line left empty.
    pub(super) fn on_image_refused(&mut self, text: String, refusal: &str) {
        self.output.push_error(&format!("[error] {refusal}"));
        self.set_notice(refusal);
        if self.input.buffer().is_empty() {
            self.input.set_buffer(text);
        }
    }
}

fn names_image(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| ImageMime::from_extension(extension).is_some())
}

/// Each of `paths` as an image; errors with why the first that cannot be sent is refused.
async fn read_images(
    paths: &[String],
    picker: Option<&Picker>,
) -> Result<Vec<MentionedImage>, String> {
    let mut images = Vec::with_capacity(paths.len());
    for path in paths {
        let file = expand_tilde_from_env(path);
        let (Attachment::Image { mime, bytes }, _) = load_image_attachment(&file)
            .await
            .map_err(|refused| refused.user_message())?;
        let name = file
            .file_name()
            .map_or_else(|| path.clone(), |name| name.to_string_lossy().into_owned());
        images.push(MentionedImage {
            protocol: picker.and_then(|picker| thumbnail_protocol(picker, &bytes, path)),
            name,
            mime,
            bytes,
        });
    }
    Ok(images)
}

fn thumbnail_protocol(picker: &Picker, bytes: &[u8], path: &str) -> Option<StatefulProtocol> {
    match image::load_from_memory(bytes) {
        Ok(img) => Some(picker.new_resize_protocol(img)),
        Err(e) => {
            tracing::warn!("thumbnail decode failed for {path}: {e}");
            None
        }
    }
}
