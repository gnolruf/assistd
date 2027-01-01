//! The bound on the directory entries one command line reads.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use thiserror::Error;

/// Most directory entries the globs and listings of one command line may read in all.
pub const MAX_DIR_ENTRIES: usize = 100_000;

/// A read of a directory entry past [`MAX_DIR_ENTRIES`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error(
    "past the limit of {MAX_DIR_ENTRIES} directory entries, counted over every glob and ls in the call"
)]
pub struct EntriesSpent;

/// The directory entries read so far against [`MAX_DIR_ENTRIES`]. Clones share one count.
#[derive(Debug, Clone, Default)]
pub struct EntryBudget(Arc<AtomicUsize>);

impl EntryBudget {
    /// Count one more entry as read. Fails once [`MAX_DIR_ENTRIES`] have been.
    pub(crate) fn spend_one(&self) -> Result<(), EntriesSpent> {
        if self.0.fetch_add(1, Ordering::Relaxed) < MAX_DIR_ENTRIES {
            Ok(())
        } else {
            Err(EntriesSpent)
        }
    }
}
