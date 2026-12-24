//! The output of the agent's own that `ui open` puts windows on: made at an agent's
//! first launch onto it in a turn, and unplugged when the agent's run ends.

use std::sync::Arc;

use assistd_wm::{ExecCommand, HeadlessOutput, HeadlessOutputs, WmResult};
use tokio::sync::Mutex;

/// One agent's own output in one turn: none until its first launch onto it. Clones
/// share it.
#[derive(Debug, Clone, Default)]
pub(crate) struct OwnOutput(Arc<Mutex<Option<Box<dyn HeadlessOutput>>>>);

impl OwnOutput {
    /// Launch `command` with its windows on the agent's output, which `outputs` makes
    /// first when the agent has none, and return the output's name.
    pub(super) async fn exec(
        &self,
        outputs: &dyn HeadlessOutputs,
        command: &ExecCommand,
    ) -> WmResult<String> {
        let mut held = self.0.lock().await;
        let output = match &mut *held {
            Some(output) => output,
            None => held.insert(outputs.create().await?),
        };
        output.exec(command).await?;
        Ok(output.name().to_owned())
    }

    /// Remove the agent's output, if it has one.
    pub(crate) async fn unplug(&self) {
        let Some(output) = self.0.lock().await.take() else {
            return;
        };
        if let Err(error) = output.unplug().await {
            tracing::warn!(
                target: "assistd::tools",
                "ui: output {} not unplugged: {error}",
                output.name()
            );
        }
    }
}
