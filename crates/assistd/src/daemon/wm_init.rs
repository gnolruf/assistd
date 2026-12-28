//! Window subsystem wiring for the daemon: the compositor's abilities, and the
//! accessibility bus `ui` reads windows over.

use std::sync::Arc;

use assistd_accessibility::{AccessibilityClient, AccessibilityHandle};
use assistd_config::Config;
use assistd_wm::{Abilities, WmHandle};
use tokio::sync::watch;

pub(super) struct WindowSubsystem {
    pub abilities: Abilities,
    pub handle: Option<WmHandle>,
    /// `None` unless `tools.ui.enabled`.
    pub accessibility: Option<Arc<AccessibilityClient>>,
    accessibility_handle: Option<AccessibilityHandle>,
}

impl WindowSubsystem {
    pub(super) async fn shutdown(self) {
        if let Some(h) = self.handle {
            h.shutdown().await;
        }
        if let Some(handle) = self.accessibility_handle {
            handle.shutdown().await;
        }
    }
}

/// Find out what the configured (or detected) compositor can do, starting
/// its backend when it has one, and with `tools.ui.enabled` connect to the
/// accessibility bus and make the agent's own seat where the compositor gives it one.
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
        keyboard_input = abilities.keyboards.is_some(),
        pointer_input = abilities.pointers.is_some(),
        own_seat = abilities.own_seat.is_some(),
        own_output = abilities.own_output.is_some(),
        window_placement = abilities.placement.is_some(),
        "abilities of {}",
        abilities.name
    );
    let (accessibility, accessibility_handle) = if config.tools.ui.enabled {
        let (client, handle) = assistd_accessibility::start(shutdown_tx.subscribe()).await;
        if let Some(seat) = &abilities.own_seat
            && let Err(error) = seat.make().await
        {
            tracing::warn!(target: "assistd::wm", "the agent's seat was not made: {error}");
        }
        (Some(client), Some(handle))
    } else {
        (None, None)
    };
    WindowSubsystem {
        abilities,
        handle,
        accessibility,
        accessibility_handle,
    }
}
