//! Headless outputs on Sway, the rules that open a launched program's windows on one, and
//! the closing of those windows when the output goes.

use std::mem;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::{Mutex, mpsc, watch};
use tokio::task::JoinHandle;
use tokio::time::{Instant, sleep};

use super::SwayIpc;
use crate::ipc_backend::IpcBackend;
use crate::{
    ExecCommand, HeadlessOutput, HeadlessOutputs, WindowControl, WindowId, WmError, WmResult,
};

/// The size a new output is given, in pixels.
const SIZE: (u32, u32) = (1280, 800);

const LISTING_POLL: Duration = Duration::from_millis(50);

/// How long a new output has to show up in the list of outputs.
const LISTING_WAIT: Duration = Duration::from_secs(2);

/// How long the windows on a dropped output have to close before it is unplugged.
const CLOSING_WAIT: Duration = Duration::from_secs(3);

#[derive(Debug)]
pub(super) struct SwayOutputs {
    backend: Arc<IpcBackend<SwayIpc>>,
    /// Held while an output is added, so that the one new name in the list is its name.
    adding: Mutex<()>,
    /// Takes the name of each output dropped, which the removing task discards.
    dropped: mpsc::UnboundedSender<String>,
}

impl SwayOutputs {
    /// The outputs of `backend`, and the task that removes each one dropped until
    /// `shutdown`.
    pub(super) fn start(
        backend: Arc<IpcBackend<SwayIpc>>,
        shutdown: watch::Receiver<bool>,
    ) -> (Self, JoinHandle<()>) {
        let (dropped, names) = mpsc::unbounded_channel();
        let removing = tokio::spawn(remove_dropped(Arc::clone(&backend), names, shutdown));
        let outputs = Self {
            backend,
            adding: Mutex::new(()),
            dropped,
        };
        (outputs, removing)
    }

    async fn names(&self) -> WmResult<Vec<String>> {
        let outputs = self.backend.list_outputs().await?;
        Ok(outputs.into_iter().map(|output| output.name).collect())
    }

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
            dropped: self.dropped.clone(),
        };
        let (width, height) = SIZE;
        let sized = format!("output {} resolution {width}x{height}", output.name);
        self.backend.run_command(None, &sized).await?;
        Ok(Box::new(output))
    }
}

#[derive(Debug)]
struct SwayOutput {
    backend: Arc<IpcBackend<SwayIpc>>,
    name: String,
    dropped: mpsc::UnboundedSender<String>,
}

impl Drop for SwayOutput {
    fn drop(&mut self) {
        if let Err(left) = self.dropped.send(mem::take(&mut self.name)) {
            tracing::warn!(target: "assistd::wm", "output {} left plugged in", left.0);
        }
    }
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
}

/// Remove each output whose name arrives on `dropped`, until `shutdown` finds none waiting.
async fn remove_dropped(
    backend: Arc<IpcBackend<SwayIpc>>,
    mut dropped: mpsc::UnboundedReceiver<String>,
    mut shutdown: watch::Receiver<bool>,
) {
    loop {
        let name = tokio::select! {
            biased;
            name = dropped.recv() => name,
            _ = shutdown.wait_for(|stop| *stop) => None,
        };
        let Some(name) = name else {
            return;
        };
        if let Err(error) = close_windows_on(&backend, &name).await {
            tracing::warn!(target: "assistd::wm", "windows on output {name} not closed: {error}");
        }
        let unplug = format!("output {name} unplug");
        if let Err(error) = backend.run_command(None, &unplug).await {
            tracing::warn!(target: "assistd::wm", "output {name} not unplugged: {error}");
        }
    }
}

/// Ask every window on `output` to close, as the user's own close binding would, and wait
/// up to [`CLOSING_WAIT`] for them to go.
async fn close_windows_on(backend: &IpcBackend<SwayIpc>, output: &str) -> WmResult<()> {
    for window in windows_on(backend, output).await? {
        backend.run_command(Some(&window), "kill").await?;
    }
    let deadline = Instant::now() + CLOSING_WAIT;
    while !windows_on(backend, output).await?.is_empty() {
        if Instant::now() >= deadline {
            return Err(WmError::Rejected(
                "a window stayed open, and moves to another output".to_owned(),
            ));
        }
        sleep(LISTING_POLL).await;
    }
    Ok(())
}

async fn windows_on(backend: &IpcBackend<SwayIpc>, output: &str) -> WmResult<Vec<WindowId>> {
    let workspaces = backend.list_workspaces().await?;
    let on_output = |workspace: &String| {
        workspaces
            .iter()
            .any(|listed| listed.output == output && listed.name == *workspace)
    };
    let windows = backend.list_windows().await?;
    Ok(windows
        .into_iter()
        .filter(|window| window.workspace.as_ref().is_some_and(on_output))
        .map(|window| window.id)
        .collect())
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
