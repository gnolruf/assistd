//! Window-manager subsystem wiring for the daemon.

use assistd_config::Config;
use assistd_wm::{Abilities, WmHandle};
use tokio::sync::watch;

pub(super) struct WindowSubsystem {
    pub abilities: Abilities,
    pub handle: Option<WmHandle>,
}

impl WindowSubsystem {
    pub(super) async fn shutdown(self) {
        if let Some(h) = self.handle {
            h.shutdown().await;
        }
    }
}

/// Find out what the configured (or detected) compositor can do, starting
/// its backend when it has one.
pub(super) async fn init(config: &Config, shutdown_tx: &watch::Sender<bool>) -> WindowSubsystem {
    let compositor = config.compositor.resolve();
    if compositor.is_none() {
        tracing::info!(
            target: "assistd::wm",
            "no supported compositor configured or detected \
             (no $SWAYSOCK/$I3SOCK/$HYPRLAND_INSTANCE_SIGNATURE/$XDG_CURRENT_DESKTOP)"
        );
    }
    let (abilities, handle) = assistd_wm::start(compositor, shutdown_tx.subscribe()).await;
    tracing::info!(
        target: "assistd::wm",
        display = ?abilities.display,
        window_control = abilities.windows.is_some(),
        launching = abilities.launcher.is_some(),
        focus_report = abilities.focus.is_some(),
        "abilities of {}",
        abilities.name
    );
    WindowSubsystem { abilities, handle }
}
