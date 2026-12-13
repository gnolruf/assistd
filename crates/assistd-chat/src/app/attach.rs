//! `/attach`: loading images for the next query.

use std::path::Path;

use assistd_ipc::Attachment;
use assistd_ipc::attachment::load_image_attachment;
use assistd_utils::text::human_size;
use ratatui_image::picker::Picker;
use ratatui_image::protocol::StatefulProtocol;

use super::{App, AttachLoadedPayload, ChatEvent, PendingAttachment};

impl App {
    /// Read and decode the image at the shell-quoted `raw` path in the
    /// background; the result arrives as a [`ChatEvent`].
    pub(super) fn load_attachment(&mut self, raw: &str) {
        let Some(args) = shlex::split(raw) else {
            self.output
                .push_error("/attach: unterminated quote in path");
            self.set_notice("/attach: bad quoting");
            return;
        };
        let path = match <[String; 1]>::try_from(args) {
            Ok([path]) => path,
            Err(args) => {
                self.output.push_error(&format!(
                    "/attach: expected exactly one path, got {}",
                    args.len()
                ));
                self.set_notice("/attach: need one path");
                return;
            }
        };
        let name = Path::new(&path)
            .file_name()
            .map_or_else(|| path.clone(), |f| f.to_string_lossy().into_owned());
        self.set_notice(&format!("reading {name}…"));
        let chat_tx = self.chat_tx.clone();
        let picker = self.picker.clone();
        self.tasks.spawn(async move {
            let event = read_attachment(path, name, picker).await;
            let _ = chat_tx.send(event).await;
        });
    }

    pub(super) fn on_attach_loaded(&mut self, payload: AttachLoadedPayload) {
        let AttachLoadedPayload {
            name,
            mime,
            size,
            bytes,
            protocol,
        } = payload;
        let label = format!("attached: {name} ({mime}, {})", human_size(size as u64));
        self.output.push_info(&label);
        self.set_notice(&format!("{name} attached"));
        self.pending_attachments.push(PendingAttachment {
            name,
            mime,
            bytes,
            protocol,
        });
    }

    pub(super) fn on_attach_failed(&mut self, path: &str, message: &str) {
        self.output
            .push_error(&format!("/attach {path}: {message}"));
        self.set_notice(&format!("{path}: {message}"));
    }
}

async fn read_attachment(path: String, name: String, picker: Option<Picker>) -> ChatEvent {
    match load_image_attachment(Path::new(&path)).await {
        Ok((Attachment::Image { mime, bytes }, size)) => {
            let protocol = picker.and_then(|picker| thumbnail_protocol(&picker, &bytes, &path));
            ChatEvent::AttachLoaded(Box::new(AttachLoadedPayload {
                name,
                mime,
                size,
                bytes,
                protocol,
            }))
        }
        Err(e) => ChatEvent::AttachFailed {
            path,
            message: e.user_message(),
        },
    }
}

fn thumbnail_protocol(picker: &Picker, bytes: &[u8], path: &str) -> Option<StatefulProtocol> {
    match image::load_from_memory(bytes) {
        Ok(img) => Some(picker.new_resize_protocol(img)),
        Err(e) => {
            tracing::warn!("/attach: thumbnail decode failed for {path}: {e}");
            None
        }
    }
}
