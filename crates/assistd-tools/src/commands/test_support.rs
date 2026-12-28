//! Fixtures shared by the command tests.

use std::error::Error;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use assistd_embed::{EmbedError, Embedder};
use assistd_ipc::{Event, PermissionMode, Question, QuestionAnswer};
use assistd_wm::{
    Abilities, ExecCommand, FocusReport, FocusedWindowContext, Launcher, Layout, OutputInfo, Rect,
    ResizeDir, Window, WindowControl, WindowId, WmResult, WorkspaceId, WorkspaceInfo,
};
use async_trait::async_trait;
use parking_lot::Mutex;
use rustix::fs::{Mode, OFlags};
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use super::{
    BashCommand, CatCommand, LaunchEnv, ScreenshotCommand, SeeCommand, WebCommand, WmCommand,
    WriteCommand, WritePolicyCfg, register_readers,
};
use crate::TurnContext;
use crate::command::CommandRegistry;
use crate::policy::{
    Answer, Approval, ApprovalGate, Approvals, ConfirmRouter, ConfirmationGate,
    ConfirmationRequest, JudgeModel, OpenPrompts, PromptParking, Protected, SafetyJudge,
    SandboxInfo, SandboxRequest, SharedDirs, ToolSandbox, probe_sandbox,
};
use crate::test_support::{AlwaysAllowGate, bash_policy, inert_sandbox};
use crate::vision::VisionGate;

/// An embedder that gives every text the same one-component vector.
#[derive(Debug)]
pub(crate) struct FixedEmbedder;

#[async_trait]
impl Embedder for FixedEmbedder {
    async fn embed_query(&self, _query: &str) -> Result<Vec<f32>, EmbedError> {
        Ok(vec![1.0])
    }
    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        Ok(vec![vec![1.0]; texts.len()])
    }
    fn model(&self) -> &'static str {
        "m"
    }
    fn dim(&self) -> usize {
        1
    }
}

/// A compositor with every ability, recording each call that changes a window.
#[derive(Debug, Default)]
pub(crate) struct StubWm {
    pub(crate) windows: Vec<Window>,
    pub(crate) outputs: Vec<OutputInfo>,
    pub(crate) focus_calls: Mutex<Vec<WindowId>>,
    pub(crate) move_calls: Mutex<Vec<(WindowId, WorkspaceId)>>,
    pub(crate) resize_calls: Mutex<Vec<(WindowId, ResizeDir, u32)>>,
    pub(crate) layout_calls: Mutex<Vec<Layout>>,
}

impl StubWm {
    pub(crate) fn abilities(self: &Arc<Self>) -> Abilities {
        Abilities {
            name: "StubWm",
            display: None,
            windows: Some(self.clone()),
            placement: None,
            launcher: Some(self.clone()),
            focus: Some(self.clone()),
            keyboards: None,
            pointers: None,
            own_seat: None,
            own_output: None,
        }
    }

    pub(crate) fn no_backend_calls(&self) -> bool {
        self.focus_calls.lock().is_empty()
            && self.move_calls.lock().is_empty()
            && self.resize_calls.lock().is_empty()
            && self.layout_calls.lock().is_empty()
    }
}

#[async_trait]
impl WindowControl for StubWm {
    async fn focus(&self, window: &WindowId) -> WmResult<()> {
        self.focus_calls.lock().push(*window);
        Ok(())
    }
    async fn move_to_workspace(&self, window: &WindowId, workspace: &WorkspaceId) -> WmResult<()> {
        self.move_calls.lock().push((*window, workspace.clone()));
        Ok(())
    }
    async fn list_windows(&self) -> WmResult<Vec<Window>> {
        Ok(self.windows.clone())
    }
    async fn list_workspaces(&self) -> WmResult<Vec<WorkspaceInfo>> {
        Ok(Vec::new())
    }
    async fn list_outputs(&self) -> WmResult<Vec<OutputInfo>> {
        Ok(self.outputs.clone())
    }
    async fn resize_width(
        &self,
        window: &WindowId,
        direction: ResizeDir,
        pixels: u32,
    ) -> WmResult<()> {
        self.resize_calls.lock().push((*window, direction, pixels));
        Ok(())
    }
    async fn set_layout(&self, layout: Layout) -> WmResult<()> {
        self.layout_calls.lock().push(layout);
        Ok(())
    }
}

#[async_trait]
impl Launcher for StubWm {
    async fn exec(&self, _workspace: Option<&WorkspaceId>, _command: &ExecCommand) -> WmResult<()> {
        Ok(())
    }
    fn is_connected(&self) -> bool {
        true
    }
}

#[async_trait]
impl FocusReport for StubWm {
    async fn focused_context(&self) -> WmResult<Option<FocusedWindowContext>> {
        Ok(None)
    }
    async fn keyboard_focus(&self) -> WmResult<Option<FocusedWindowContext>> {
        Ok(None)
    }
    async fn focused_rect(&self) -> WmResult<Option<Rect>> {
        Ok(None)
    }
}

/// Every command, never asking, over a sandbox that starts nothing.
pub(crate) fn test_registry() -> CommandRegistry {
    test_registry_in(&test_sandbox())
}

/// Every command, never asking, with `sandbox` running what they start.
pub(crate) fn test_registry_in(sandbox: &Arc<SandboxInfo>) -> CommandRegistry {
    let mut registry = CommandRegistry::new();
    register_test_readers(&mut registry, sandbox);
    registry.register(permissive_write());
    registry.register(test_see());
    registry.register(test_screenshot());
    registry.register(WebCommand::new(
        ApprovalGate::new(Arc::new(AlwaysAllowGate), Arc::new(Approvals::unsaved())),
        None,
    ));
    registry.register(test_bash(Arc::clone(sandbox)));
    registry.register(test_wm(Arc::<StubWm>::default().abilities()));
    registry
}

/// A sandbox sharing nothing, in which every command fails to start.
pub(crate) fn test_sandbox() -> Arc<SandboxInfo> {
    inert_sandbox(SharedDirs::default())
}

/// The bwrap sandbox over `shared`, for a test that must run a real program; `None` when
/// this machine cannot run one, and the test returns early.
pub(crate) fn probed_sandbox(shared: SharedDirs) -> Option<Arc<SandboxInfo>> {
    let probed = probe_sandbox(
        SandboxRequest::Auto,
        Vec::new(),
        Protected::default(),
        shared,
    );
    match probed {
        Ok(ToolSandbox::Bwrap(sandbox)) => Some(sandbox),
        Ok(ToolSandbox::Disabled(_)) | Err(_) => None,
    }
}

/// The readers, never asking, with `sandbox` running the text programs.
pub(crate) fn register_test_readers(registry: &mut CommandRegistry, sandbox: &Arc<SandboxInfo>) {
    let gate: Arc<dyn ConfirmationGate> = Arc::new(AlwaysAllowGate);
    register_readers(registry, &Arc::new(bash_policy()), sandbox, &gate);
}

/// `write` with an allowlist of `/`, permitting any absolute path without asking.
pub(crate) fn permissive_write() -> WriteCommand {
    WriteCommand::new(
        Arc::new(WritePolicyCfg::new(vec![PathBuf::from("/")]).expect("non-empty allowlist")),
        Arc::new(AlwaysAllowGate),
        test_sandbox(),
    )
}

/// `cat` over the host's files, never asking.
pub(crate) fn test_cat() -> CatCommand {
    CatCommand::new(test_sandbox(), Arc::new(AlwaysAllowGate))
}

pub(crate) fn test_see() -> SeeCommand {
    SeeCommand::new(
        VisionGate::new(true),
        test_sandbox(),
        Arc::new(AlwaysAllowGate),
    )
}

pub(crate) fn test_screenshot() -> ScreenshotCommand {
    ScreenshotCommand::new(Abilities::none(), VisionGate::new(true))
}

pub(crate) fn test_bash(sandbox: Arc<SandboxInfo>) -> BashCommand {
    BashCommand::new(Arc::new(bash_policy()), sandbox, Arc::new(AlwaysAllowGate))
}

/// `wm` over `abilities`, which must hold at least one, never asking.
pub(crate) fn test_wm(abilities: Abilities) -> WmCommand {
    WmCommand::new(
        abilities,
        Arc::new(AlwaysAllowGate),
        Arc::new(Approvals::unsaved()),
        LaunchEnv::Inherited,
    )
    .expect("an ability to offer")
}

/// Path of a new FIFO named `pipe` in `dir`.
pub(crate) fn make_fifo(dir: &Path) -> String {
    let fifo = dir.join("pipe");
    rustix::fs::mkfifoat(rustix::fs::CWD, &fifo, Mode::from_raw_mode(0o600)).unwrap();
    fifo.to_string_lossy().into_owned()
}

/// Both ends of `fifo`, so a blocking open of it succeeds and a read waits.
pub(crate) fn hold_fifo_open(fifo: &str) -> (OwnedFd, OwnedFd) {
    let reader = rustix::fs::open(fifo, OFlags::RDONLY | OFlags::NONBLOCK, Mode::empty()).unwrap();
    let writer = rustix::fs::open(fifo, OFlags::WRONLY, Mode::empty()).unwrap();
    (reader, writer)
}

/// Confirmation gate that answers every prompt the same way and records
/// each prompt.
#[derive(Debug)]
pub(crate) struct RecordingGate {
    answer: Approval,
    requests: Mutex<Vec<ConfirmationRequest>>,
}

impl RecordingGate {
    pub(crate) fn new(approve: bool) -> Arc<Self> {
        Self::answering(if approve {
            Approval::Once
        } else {
            Approval::Deny
        })
    }

    pub(crate) fn answering(answer: Approval) -> Arc<Self> {
        Arc::new(Self {
            answer,
            requests: Mutex::default(),
        })
    }

    /// Each prompt's `(tool, script, matched_pattern)`.
    pub(crate) fn prompts(&self) -> Vec<(String, String, String)> {
        self.requests
            .lock()
            .iter()
            .map(|req| {
                (
                    req.tool.clone(),
                    req.script.clone(),
                    req.matched_pattern.clone(),
                )
            })
            .collect()
    }

    pub(crate) fn requests(&self) -> Vec<ConfirmationRequest> {
        self.requests.lock().clone()
    }
}

#[async_trait]
impl ConfirmationGate for RecordingGate {
    async fn confirm(&self, _turn: &TurnContext, req: ConfirmationRequest) -> Approval {
        self.requests.lock().push(req);
        self.answer
    }
}

/// Records every prompt parked on it and answers each with `answer`.
#[derive(Debug)]
pub(crate) struct RecordingParking {
    pub(crate) parked: Mutex<Vec<String>>,
    pub(crate) answer: Approval,
}

#[async_trait]
impl PromptParking for RecordingParking {
    async fn park(&self, req: ConfirmationRequest) -> Answer {
        self.parked.lock().push(req.script);
        self.answer.into()
    }

    async fn park_questions(&self, _questions: Vec<Question>) -> Option<Vec<QuestionAnswer>> {
        None
    }
}

/// A judge model that always gives the decision it holds, `"allow"` or `"ask"`.
#[derive(Debug)]
pub(crate) struct FixedJudge(pub(crate) &'static str);

#[async_trait]
impl JudgeModel for FixedJudge {
    async fn user_messages(&self, _limit: usize) -> Vec<String> {
        Vec::new()
    }

    async fn reply(
        &self,
        _prompt: String,
        _schema: Map<String, Value>,
    ) -> Result<String, Box<dyn Error + Send + Sync>> {
        Ok(format!(r#"{{"decision":"{}"}}"#, self.0))
    }
}

/// A router in `mode` whose safety judge allows everything and whose prompts are denied
/// unanswered at once, and the wire those prompts go out on.
pub(crate) fn router_in(mode: PermissionMode) -> (Arc<ConfirmRouter>, mpsc::Receiver<Event>) {
    let (tx, rx) = mpsc::channel(4);
    let judge = SafetyJudge::new(Arc::new(FixedJudge("allow")), Duration::from_secs(5));
    let router = ConfirmRouter::new(
        "r".into(),
        tx,
        Duration::from_millis(10),
        Some(judge),
        OpenPrompts::default(),
    );
    router.set_mode(mode);
    (router, rx)
}
