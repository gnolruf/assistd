//! Where a window is on screen: the ability, and why a window has no rectangle that a
//! capture or a pointer can be given.

use std::fmt;

use async_trait::async_trait;

use crate::{Rect, WindowId, WmError};

/// A window all of which shows, and the layout it lies in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placement {
    /// What the window's app draws, without the compositor's border and title bar.
    pub content: Rect,
    /// The rectangle that holds every output.
    pub layout: Rect,
}

/// Why a window has no [`Placement`].
#[derive(Debug, thiserror::Error)]
pub enum PlacementError {
    #[error("the compositor lists no such window")]
    NoWindow,
    #[error("the window is not shown on any output")]
    Hidden,
    #[error("window {0} lies over it")]
    Covered(WindowId),
    /// What lies over it is a window the compositor does not list, as a menu or a
    /// notification of another program.
    #[error("a window the compositor does not list lies over it")]
    CoveredByUnlisted,
    #[error("part of the window is outside the screen")]
    OffScreen,
    #[error(transparent)]
    Compositor(#[from] WmError),
}

/// Saying where a window is on screen.
#[async_trait]
pub trait WindowPlacement: fmt::Debug + Send + Sync + 'static {
    /// Where `window` is now. Only a window an output shows, with no other window over
    /// any part of it, has a placement.
    async fn placement(&self, window: WindowId) -> Result<Placement, PlacementError>;
}
