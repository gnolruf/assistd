//! Window manager integration: the abilities a compositor can have, each a
//! trait, and [`start`], which hands out the ones the running session has.

use std::convert::Infallible;
use std::fmt;
use std::num::NonZeroU64;
use std::str::FromStr;
use std::sync::Arc;

use assistd_config::Compositor;
use async_trait::async_trait;
use tokio::sync::watch;
use tokio::task::JoinHandle;

pub mod criteria;
mod display;
pub mod error;
mod hyprland;
#[cfg(feature = "i3")]
mod i3;
mod input;
#[cfg(any(feature = "i3", feature = "sway"))]
mod ipc_backend;
#[cfg(any(feature = "portal", feature = "wayland", feature = "x11"))]
mod keysym;
mod own;
mod placement;
#[cfg(feature = "portal")]
mod portal;
mod query;
#[cfg(any(feature = "i3", feature = "sway"))]
pub(crate) mod snapshot;
#[cfg(any(feature = "portal", feature = "x11"))]
mod strokes;
#[cfg(feature = "sway")]
mod sway;
#[cfg(feature = "wayland")]
mod wayland;
mod x11;

pub use display::DisplayServer;
pub use error::{TransportError, WmError, WmResult};
pub use input::{
    Chord, CompositorProcess, InputError, Key, Keyboard, Keyboards, LayoutPoint, NamedKey,
    ParseChordError, Pointer, PointerAction, Pointers, Scroll, ScrollDirection, SendCheck,
};
pub use own::{HeadlessOutput, HeadlessOutputs, OwnSeat, SeatDevices, SeatError};
pub use placement::{Placement, PlacementError, WindowPlacement};
#[cfg(feature = "portal")]
pub use portal::PortalFailure;
#[cfg(feature = "wayland")]
pub use wayland::WaylandFailure;
#[cfg(feature = "x11")]
pub use x11::X11Failure;

/// Per-call timeout, so a wedged compositor cannot block a request
/// indefinitely.
pub(crate) const WM_IPC_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// `WM_CLASS` values and Wayland app ids of known terminal emulators,
/// matched case-insensitively.
const TERMINAL_CLASSES: &[&str] = &[
    "Alacritty",
    "kitty",
    "XTerm",
    "UXTerm",
    "URxvt",
    "rxvt-unicode",
    "st-256color",
    "st",
    "Gnome-terminal",
    "gnome-terminal-server",
    "org.gnome.Terminal",
    "org.gnome.Console",
    "kgx",
    "org.gnome.Ptyxis",
    "ptyxis",
    "Konsole",
    "org.kde.konsole",
    "org.kde.yakuake",
    "Terminator",
    "Tilix",
    "com.gexperts.Tilix",
    "foot",
    "footclient",
    "WezTerm",
    "org.wezfurlong.wezterm",
    "ghostty",
    "com.mitchellh.ghostty",
    "Xfce4-terminal",
    "Termite",
    "com.raggesilver.BlackBox",
    "io.elementary.terminal",
    "lxterminal",
    "mate-terminal",
    "qterminal",
    "sakura",
    "terminology",
    "cool-retro-term",
    "contour",
    "rio",
    "dev.warp.Warp",
    "guake",
    "tilda",
    "cosmic-term",
    "com.system76.CosmicTerm",
    "deepin-terminal",
    "roxterm",
    "tabby",
    "hyper",
    "assistd-tui",
];

/// The tasks of a backend [`start`] connected.
#[derive(Debug)]
pub struct WmHandle {
    tasks: Vec<JoinHandle<()>>,
}

impl WmHandle {
    /// Awaits the backend's tasks. Flip the shutdown watch first or
    /// this blocks until the compositor connection drops.
    pub async fn shutdown(self) {
        for task in self.tasks {
            let _ = task.await;
        }
    }
}

/// Compositor container id (`con_id`), the only unambiguous window
/// handle. Never zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WindowId(pub NonZeroU64);

impl WindowId {
    /// Returns `None` for zero.
    pub fn new(raw: u64) -> Option<Self> {
        NonZeroU64::new(raw).map(WindowId)
    }

    /// The raw `u64`.
    pub fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for WindowId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0.get())
    }
}

/// Error parsing a [`WindowId`] from a string that is not a positive
/// decimal integer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseWindowIdError;

impl fmt::Display for ParseWindowIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("expected positive decimal con_id")
    }
}

impl std::error::Error for ParseWindowIdError {}

impl FromStr for WindowId {
    type Err = ParseWindowIdError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        s.parse::<u64>()
            .ok()
            .and_then(WindowId::new)
            .ok_or(ParseWindowIdError)
    }
}

/// Workspace identifier: either a number (`workspace number N`, robust
/// to renames) or a free-form name (`workspace "<name>"`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum WorkspaceId {
    /// Numeric workspace, addressed by `workspace number N`.
    Num(u32),
    /// Named workspace, addressed by `workspace "<name>"`.
    Name(String),
}

impl WorkspaceId {
    /// A numeric workspace.
    pub fn num(n: u32) -> Self {
        WorkspaceId::Num(n)
    }

    /// A named workspace, even if `name` looks numeric.
    pub fn name(name: impl Into<String>) -> Self {
        WorkspaceId::Name(name.into())
    }
}

impl fmt::Display for WorkspaceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WorkspaceId::Num(n) => write!(f, "{n}"),
            WorkspaceId::Name(name) => f.write_str(name),
        }
    }
}

impl FromStr for WorkspaceId {
    type Err = Infallible;

    /// A string that parses as `u32` becomes [`WorkspaceId::Num`];
    /// everything else is [`WorkspaceId::Name`].
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Ok(n) = s.parse::<u32>() {
            Ok(WorkspaceId::Num(n))
        } else {
            Ok(WorkspaceId::Name(s.to_string()))
        }
    }
}

impl From<&str> for WorkspaceId {
    fn from(s: &str) -> Self {
        s.parse().expect("WorkspaceId parser is infallible")
    }
}

impl From<String> for WorkspaceId {
    fn from(s: String) -> Self {
        s.as_str().into()
    }
}

impl From<u32> for WorkspaceId {
    fn from(n: u32) -> Self {
        WorkspaceId::Num(n)
    }
}

/// A shell command line a compositor's `exec` can carry: it holds no `"`,
/// which would end the quoted payload, and no control character.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecCommand(String);

impl ExecCommand {
    /// # Errors
    /// [`UnquotableCommand`] when `command` holds a `"` or a control
    /// character.
    pub fn new(command: String) -> Result<Self, UnquotableCommand> {
        if command.chars().any(|c| c == '"' || c.is_control()) {
            Err(UnquotableCommand)
        } else {
            Ok(Self(command))
        }
    }

    /// The command line, as the compositor's shell receives it.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A command line holding a `"` or a control character.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a double quote or control character cannot be passed through the compositor")]
pub struct UnquotableCommand;

/// One row of [`WindowControl::list_windows`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    pub id: WindowId,
    /// X11 `WM_CLASS` on i3; `app_id` or XWayland `class` on Sway.
    pub app: Option<String>,
    /// `_NET_WM_NAME` / `WM_NAME`.
    pub title: Option<String>,
    /// `None` for scratchpad or otherwise un-anchored windows.
    pub workspace: Option<String>,
    /// The process that owns the window; `None` where neither the compositor nor its
    /// display server names one.
    pub pid: Option<u32>,
}

/// One row of [`WindowControl::list_workspaces`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceInfo {
    /// `-1` when the workspace name does not begin with a number.
    pub num: i32,
    /// User-visible label (e.g. `"1"`, `"1:web"`, `"scratch"`).
    pub name: String,
    /// Focused on its output; one per output on multi-monitor setups.
    pub focused: bool,
    /// Output name (e.g. `"DP-1"`).
    pub output: String,
}

/// One row of [`WindowControl::list_outputs`].
#[derive(Debug, Clone, PartialEq)]
pub struct OutputInfo {
    /// Connector name (e.g. `"DP-1"`).
    pub name: String,
    /// Powered with a mode set.
    pub active: bool,
    /// X11 primary output; always `false` on Sway.
    pub primary: bool,
    /// `(width, height, refresh_mHz)`; `None` for disabled outputs and
    /// on i3, which reports no mode.
    pub current_mode: Option<(u32, u32, u32)>,
    /// `None` on i3, which reports no scale.
    pub scale: Option<f64>,
    /// Workspace visible on this output; `None` for disabled outputs.
    pub focused_workspace: Option<String>,
}

/// Direction for a width-resize operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeDir {
    Grow,
    Shrink,
}

impl ResizeDir {
    /// i3/sway-syntax keyword used inside the `resize` command payload.
    pub fn as_str(self) -> &'static str {
        match self {
            ResizeDir::Grow => "grow",
            ResizeDir::Shrink => "shrink",
        }
    }
}

impl fmt::Display for ResizeDir {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ResizeDir {
    type Err = ParseResizeDirError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "grow" => Ok(ResizeDir::Grow),
            "shrink" => Ok(ResizeDir::Shrink),
            _ => Err(ParseResizeDirError),
        }
    }
}

/// Error parsing a [`ResizeDir`] from a string other than `"grow"` or
/// `"shrink"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseResizeDirError;

/// Layout to apply to the focused container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Default,
    Tabbed,
    Stacking,
    SplitH,
    SplitV,
}

impl Layout {
    /// i3/sway-syntax keyword used inside the `layout` command payload.
    pub fn as_str(self) -> &'static str {
        match self {
            Layout::Default => "default",
            Layout::Tabbed => "tabbed",
            Layout::Stacking => "stacking",
            Layout::SplitH => "splith",
            Layout::SplitV => "splitv",
        }
    }
}

impl fmt::Display for Layout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Layout {
    type Err = ParseLayoutError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "default" => Ok(Layout::Default),
            "tabbed" => Ok(Layout::Tabbed),
            "stacking" => Ok(Layout::Stacking),
            "splith" => Ok(Layout::SplitH),
            "splitv" => Ok(Layout::SplitV),
            _ => Err(ParseLayoutError),
        }
    }
}

/// Error parsing a [`Layout`] from a string that is not a known layout
/// name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseLayoutError;

/// Focused window and workspace. Fields are independently optional since
/// a backend may learn each from a different event.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FocusedWindowContext {
    pub id: Option<WindowId>,
    /// X11 `WM_CLASS`, or `app_id` on a Wayland-native window.
    pub class: Option<String>,
    /// `_NET_WM_NAME` / `WM_NAME`.
    pub title: Option<String>,
    pub workspace: Option<String>,
    /// The process that owns the window; `None` where the backend reports none.
    pub pid: Option<u32>,
}

/// A rectangle in the display server's layout coordinates, which span
/// every output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Something a compositor may be able to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ability {
    WindowControl,
    WindowPlacement,
    Launching,
    FocusReport,
    Keyboards,
    Pointers,
    OwnSeat,
    OwnOutput,
}

impl fmt::Display for Ability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Ability::WindowControl => "window control",
            Ability::WindowPlacement => "window rectangles",
            Ability::Launching => "application launching",
            Ability::FocusReport => "focus report",
            Ability::Keyboards => "keyboard input",
            Ability::Pointers => "pointer input",
            Ability::OwnSeat => "seat for the agent alone",
            Ability::OwnOutput => "output for the agent alone",
        })
    }
}

/// Listing and arranging windows. Each method is one IPC call; one that
/// times out returns [`WmError::Timeout`] and triggers reconnection.
#[async_trait]
pub trait WindowControl: fmt::Debug + Send + Sync + 'static {
    /// Focus the window with the given id.
    async fn focus(&self, window: &WindowId) -> WmResult<()>;

    /// Move the window to the given workspace.
    async fn move_to_workspace(&self, window: &WindowId, workspace: &WorkspaceId) -> WmResult<()>;

    /// Enumerate every mapped window the compositor knows about.
    async fn list_windows(&self) -> WmResult<Vec<Window>>;

    /// Enumerate every workspace the compositor knows about.
    async fn list_workspaces(&self) -> WmResult<Vec<WorkspaceInfo>>;

    /// Enumerate every output the compositor knows about.
    async fn list_outputs(&self) -> WmResult<Vec<OutputInfo>>;

    /// Resize the window's width by `pixels`.
    async fn resize_width(
        &self,
        window: &WindowId,
        direction: ResizeDir,
        pixels: u32,
    ) -> WmResult<()>;

    /// Set the layout of the focused container.
    async fn set_layout(&self, layout: Layout) -> WmResult<()>;
}

/// Starting programs through the compositor.
#[async_trait]
pub trait Launcher: fmt::Debug + Send + Sync + 'static {
    /// Run `command` through the compositor's shell, detached from this
    /// process, after switching to `workspace` when given.
    async fn exec(&self, workspace: Option<&WorkspaceId>, command: &ExecCommand) -> WmResult<()>;

    /// Whether a launch would reach the compositor now.
    fn is_connected(&self) -> bool;
}

/// Reporting which window has focus.
#[async_trait]
pub trait FocusReport: fmt::Debug + Send + Sync + 'static {
    /// The focused window and active workspace, as the backend last heard of
    /// them. `Ok(None)` when nothing is focused.
    async fn focused_context(&self) -> WmResult<Option<FocusedWindowContext>>;

    /// The window that has the keyboard focus now, asked of the compositor on every
    /// call. `Ok(None)` when no window has it, as while a launcher or a panel does.
    async fn keyboard_focus(&self) -> WmResult<Option<FocusedWindowContext>>;

    /// Where the focused window is on screen. `Ok(None)` when nothing is
    /// focused.
    async fn focused_rect(&self) -> WmResult<Option<Rect>>;
}

/// What the running session offers: its display server, and one object
/// per ability its compositor has. An ability it lacks is `None`.
#[derive(Debug, Clone)]
pub struct Abilities {
    /// The compositor as a message names it, e.g. `"Sway"`.
    pub name: &'static str,
    /// `None` when the session has no display server.
    pub display: Option<DisplayServer>,
    pub windows: Option<Arc<dyn WindowControl>>,
    pub placement: Option<Arc<dyn WindowPlacement>>,
    pub launcher: Option<Arc<dyn Launcher>>,
    pub focus: Option<Arc<dyn FocusReport>>,
    pub keyboards: Option<Arc<dyn Keyboards>>,
    pub pointers: Option<Arc<dyn Pointers>>,
    /// Present only with `keyboards` and `pointers`, whose devices the seat is given.
    pub own_seat: Option<Arc<dyn OwnSeat>>,
    pub own_output: Option<Arc<dyn HeadlessOutputs>>,
}

impl Abilities {
    /// A session with no display server, which offers nothing.
    pub fn none() -> Self {
        Self::bare("this session", None)
    }

    pub fn has(&self, ability: Ability) -> bool {
        match ability {
            Ability::WindowControl => self.windows.is_some(),
            Ability::WindowPlacement => self.placement.is_some(),
            Ability::Launching => self.launcher.is_some(),
            Ability::FocusReport => self.focus.is_some(),
            Ability::Keyboards => self.keyboards.is_some(),
            Ability::Pointers => self.pointers.is_some(),
            Ability::OwnSeat => self.own_seat.is_some(),
            Ability::OwnOutput => self.own_output.is_some(),
        }
    }

    fn bare(name: &'static str, display: Option<DisplayServer>) -> Self {
        Self {
            name,
            display,
            windows: None,
            placement: None,
            launcher: None,
            focus: None,
            keyboards: None,
            pointers: None,
            own_seat: None,
            own_output: None,
        }
    }
}

/// True when `class` is a known terminal emulator.
pub fn is_terminal_class(class: &str) -> bool {
    TERMINAL_CLASSES
        .iter()
        .any(|known| known.eq_ignore_ascii_case(class))
}

/// Hand out the abilities of `compositor`, or with `None` those of any
/// session on the display server the environment names. An IPC backend
/// starts disconnected when the compositor cannot be reached yet.
pub async fn start(
    compositor: Option<Compositor>,
    shutdown: watch::Receiver<bool>,
) -> (Abilities, Option<WmHandle>) {
    let (abilities, handle) = match compositor {
        Some(compositor) => connect(compositor, shutdown).await,
        None => (unnamed_session(), None),
    };
    (with_input(abilities).await, handle)
}

#[cfg(any(feature = "portal", feature = "wayland", feature = "x11"))]
async fn with_input(mut abilities: Abilities) -> Abilities {
    #[cfg(feature = "wayland")]
    if abilities.display == Some(DisplayServer::Wayland)
        && let Some((keyboards, pointers)) = wayland::input().await
    {
        abilities.keyboards = Some(keyboards);
        abilities.pointers = Some(pointers);
    }
    #[cfg(feature = "portal")]
    if abilities.display == Some(DisplayServer::Wayland) && abilities.keyboards.is_none() {
        abilities.keyboards = portal::keyboards().await;
    }
    #[cfg(feature = "x11")]
    if abilities.display == Some(DisplayServer::X11) {
        abilities.keyboards = x11::keyboards().await;
        abilities.pointers = x11::pointers().await;
    }
    if abilities.keyboards.is_none() || abilities.pointers.is_none() {
        abilities.own_seat = None;
    }
    abilities
}

#[cfg(not(any(feature = "portal", feature = "wayland", feature = "x11")))]
fn with_input(abilities: Abilities) -> std::future::Ready<Abilities> {
    std::future::ready(abilities)
}

#[cfg(any(feature = "i3", feature = "sway"))]
async fn connect(
    compositor: Compositor,
    shutdown: watch::Receiver<bool>,
) -> (Abilities, Option<WmHandle>) {
    match compositor {
        #[cfg(feature = "i3")]
        Compositor::I3 => i3::start(shutdown).await,
        #[cfg(feature = "sway")]
        Compositor::Sway => sway::start(shutdown).await,
        other => (without_ipc_backend(other), None),
    }
}

#[cfg(not(any(feature = "i3", feature = "sway")))]
fn connect(
    compositor: Compositor,
    _shutdown: watch::Receiver<bool>,
) -> std::future::Ready<(Abilities, Option<WmHandle>)> {
    std::future::ready((without_ipc_backend(compositor), None))
}

fn without_ipc_backend(compositor: Compositor) -> Abilities {
    match compositor {
        Compositor::I3 => {
            tracing::warn!(
                target: "assistd::wm",
                "i3 backend not compiled into this build (feature `i3`); window control disabled"
            );
            x11::abilities()
        }
        Compositor::Sway => {
            tracing::warn!(
                target: "assistd::wm",
                "sway backend not compiled into this build (feature `sway`); window control disabled"
            );
            wayland_session()
        }
        Compositor::Hyprland => hyprland::abilities(),
    }
}

fn unnamed_session() -> Abilities {
    match DisplayServer::detect() {
        Some(DisplayServer::X11) => x11::abilities(),
        Some(DisplayServer::Wayland) => wayland_session(),
        None => Abilities::none(),
    }
}

fn wayland_session() -> Abilities {
    Abilities::bare("this Wayland session", Some(DisplayServer::Wayland))
}

#[cfg(test)]
mod tests;
