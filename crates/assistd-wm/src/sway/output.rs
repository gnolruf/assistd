//! Headless outputs on Sway, and the rules that open a launched program's windows on one.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::Mutex;
use tokio::time::{Instant, sleep};

use super::SwayIpc;
use crate::ipc_backend::IpcBackend;
use crate::{ExecCommand, HeadlessOutput, HeadlessOutputs, WindowControl, WmError, WmResult};

/// The size a new output is given, in pixels.
const SIZE: (u32, u32) = (1280, 800);

const LISTING_POLL: Duration = Duration::from_millis(50);

/// How long a new output has to show up in the list of outputs.
const LISTING_WAIT: Duration = Duration::from_secs(2);

#[derive(Debug)]
pub(super) struct SwayOutputs {
    backend: Arc<IpcBackend<SwayIpc>>,
    /// Held while an output is added, so that the one new name in the list is its name.
    adding: Mutex<()>,
}

impl SwayOutputs {
    pub(super) fn new(backend: Arc<IpcBackend<SwayIpc>>) -> Self {
        Self {
            backend,
            adding: Mutex::new(()),
        }
    }

    async fn names(&self) -> WmResult<Vec<String>> {
        let outputs = self.backend.list_outputs().await?;
        Ok(outputs.into_iter().map(|output| output.name).collect())
    }

    /// The output listed now that `before` lacks, waited for.
    async fn added_since(&self, before: &[String]) -> WmResult<String> {
        let deadline = Instant::now() + LISTING_WAIT;
        loop {
            let added = self
                .names()
                .await?
                .into_iter()
                .find(|name| !before.contains(name));
            match added {
                Some(name) if is_plain_name(&name) => return Ok(name),
                Some(name) => {
                    return Err(WmError::Rejected(format!("unusable output name {name:?}")));
                }
                None if Instant::now() >= deadline => {
                    return Err(WmError::Rejected(
                        "create_output added no output".to_owned(),
                    ));
                }
                None => sleep(LISTING_POLL).await,
            }
        }
    }
}

#[async_trait]
impl HeadlessOutputs for SwayOutputs {
    async fn create(&self) -> WmResult<Box<dyn HeadlessOutput>> {
        let _adding = self.adding.lock().await;
        let before = self.names().await?;
        self.backend.run_command(None, "create_output").await?;
        let output = SwayOutput {
            backend: Arc::clone(&self.backend),
            name: self.added_since(&before).await?,
        };
        let (width, height) = SIZE;
        let sized = format!("output {} resolution {width}x{height}", output.name);
        if let Err(error) = self.backend.run_command(None, &sized).await {
            if let Err(left) = output.unplug().await {
                tracing::warn!(target: "assistd::wm", "output {} left behind: {left}", output.name);
            }
            return Err(error);
        }
        Ok(Box::new(output))
    }
}

#[derive(Debug)]
struct SwayOutput {
    backend: Arc<IpcBackend<SwayIpc>>,
    name: String,
}

#[async_trait]
impl HeadlessOutput for SwayOutput {
    fn name(&self) -> &str {
        &self.name
    }

    async fn exec(&self, command: &ExecCommand) -> WmResult<()> {
        self.backend
            .run_command(None, &format_exec_on(&self.name, command))
            .await
    }

    async fn unplug(&self) -> WmResult<()> {
        self.backend
            .run_command(None, &format!("output {} unplug", self.name))
            .await
    }
}

/// Whether `name` can stand unquoted in a Sway command and in a shell word.
fn is_plain_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Runs `command` in a shell that first has Sway put the windows of its own process on
/// `output`: by an `assign`, and by a move once one is mapped, which a user's `assign`
/// does not win over.
fn format_exec_on(output: &str, command: &ExecCommand) -> String {
    let rules = format!(
        "assign [pid='$$'] output {output}; \
         for_window [pid='$$'] move container to output {output}"
    );
    format!(r#"exec "swaymsg -q '{rules}' && {}""#, command.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_on_an_output_sets_both_rules_for_the_shell_that_becomes_the_program() {
        let command =
            ExecCommand::new("cd '/a b' && exec firefox '$HOME'".into()).expect("quotable");
        assert_eq!(
            format_exec_on("HEADLESS-2", &command),
            "exec \"swaymsg -q 'assign [pid='$$'] output HEADLESS-2; \
             for_window [pid='$$'] move container to output HEADLESS-2' \
             && cd '/a b' && exec firefox '$HOME'\""
        );
        for (name, plain) in [("HEADLESS-1", true), ("", false), ("X'; kill", false)] {
            assert_eq!(is_plain_name(name), plain, "{name:?}");
        }
    }
}
