//! Reading the files under the index roots for the extraction worker, which is shown none
//! of them.

use std::fs::File;
use std::io::{self, Read};
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use assistd_documents::SkipReason;
use assistd_tools::SandboxInfo;
use assistd_tools::policy::{PathGuards, on_blocking_pool};
use assistd_utils::fs::open_regular;
use rustix::fs::{Mode, OFlags, ResolveFlags};
use thiserror::Error;

use super::walk::IndexRoot;

/// Why a file under an index root was not read.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub(super) enum Unread {
    #[error("reading it would need the user's confirmation")]
    Sensitive,
    #[error(transparent)]
    Skipped(#[from] SkipReason),
}

impl From<io::Error> for Unread {
    fn from(error: io::Error) -> Self {
        Self::Skipped(SkipReason::Unreadable {
            message: error.to_string(),
        })
    }
}

/// The files an extraction worker may be given: those under the index roots that the
/// sandbox's path guards do not call sensitive.
#[derive(Debug)]
pub struct DocumentFiles {
    roots: Vec<Arc<IndexRoot>>,
    sandbox: Arc<SandboxInfo>,
}

impl DocumentFiles {
    pub(super) fn new(roots: Vec<Arc<IndexRoot>>, sandbox: Arc<SandboxInfo>) -> Self {
        Self { roots, sandbox }
    }

    /// The contents of the file at `path`, as [`read_document`] reads it from its root.
    pub(super) async fn read(&self, path: &Path) -> Result<Vec<u8>, Unread> {
        let root = self.roots.iter().find(|root| path.starts_with(root.path()));
        let Some(root) = root.map(Arc::clone) else {
            return Err(io::Error::other("it is under no index root").into());
        };
        let (sandbox, path) = (Arc::clone(&self.sandbox), path.to_path_buf());
        on_blocking_pool(move || read_document(&root, &path, &sandbox.path_guards())).await
    }
}

/// The contents of the regular file at `path` under `root`, reached through no symlink
/// below it. Fails when `guards` call the file opened sensitive or it is over the root's
/// size limit. Blocks on the filesystem.
pub(super) fn read_document(
    root: &IndexRoot,
    path: &Path,
    guards: &PathGuards,
) -> Result<Vec<u8>, Unread> {
    let held = File::from(open_beneath(root.path(), path)?);
    if guards.is_sensitive_file(&held)? {
        return Err(Unread::Sensitive);
    }
    let held_path = PathBuf::from(format!("/proc/self/fd/{}", held.as_raw_fd()));
    let (file, size) = open_regular(&held_path)?;
    let max_bytes = root.max_file_bytes();
    if size > max_bytes {
        return Err(SkipReason::TooLarge.into());
    }
    let mut contents = Vec::with_capacity(usize::try_from(size).unwrap_or_default());
    let read = file
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut contents)?;
    if read as u64 > max_bytes {
        return Err(SkipReason::TooLarge.into());
    }
    Ok(contents)
}

/// An `O_PATH` descriptor for `path` under `root`, which the kernel refuses to follow a
/// symlink to.
fn open_beneath(root: &Path, path: &Path) -> io::Result<OwnedFd> {
    let beneath = path.strip_prefix(root).map_err(io::Error::other)?;
    let root = rustix::fs::open(
        root,
        OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )?;
    Ok(rustix::fs::openat2(
        &root,
        beneath,
        OFlags::PATH | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS,
    )?)
}

#[cfg(test)]
mod tests {
    use std::fs::{self, Permissions};
    use std::os::unix::fs::{PermissionsExt, symlink};

    use assistd_config::DocumentsConfig;
    use assistd_tools::policy::GuardRoots;

    use super::*;

    #[test]
    fn only_an_ordinary_file_in_the_root_itself_is_read() {
        let home = tempfile::tempdir().expect("tempdir");
        let home_path = home.path().canonicalize().expect("canonical home");
        let (root, outside) = (home_path.join("notes"), home_path.join("outside"));
        for dir in [&root, &outside] {
            fs::create_dir(dir).expect("directory");
        }
        for file in [root.join("plan.md"), outside.join("plan.md")] {
            fs::write(&file, "plan").expect("file");
            fs::set_permissions(&file, Permissions::from_mode(0o644)).expect("mode");
        }
        fs::write(root.join("token.md"), "secret").expect("file");
        fs::set_permissions(root.join("token.md"), Permissions::from_mode(0o600)).expect("mode");
        symlink(&outside, root.join("dir")).expect("directory symlink");
        symlink(outside.join("plan.md"), root.join("link.md")).expect("file symlink");
        let documents = DocumentsConfig {
            max_file_mb: 1.try_into().unwrap(),
            ..DocumentsConfig::default()
        };
        let oversized = vec![b'a'; usize::try_from(documents.max_file_bytes()).unwrap() + 1];
        fs::write(root.join("huge.md"), oversized).expect("file");
        fs::set_permissions(root.join("huge.md"), Permissions::from_mode(0o644)).expect("mode");
        let index_root = IndexRoot::new(&root, &documents).expect("index root");
        let guards = PathGuards::read(GuardRoots {
            home: Some(home_path),
            ..GuardRoots::default()
        });
        let read = |path: &Path| read_document(&index_root, path, &guards);

        assert_eq!(read(&root.join("plan.md")), Ok(b"plan".to_vec()));
        assert_eq!(read(&root.join("token.md")), Err(Unread::Sensitive));
        assert_eq!(
            read(&root.join("huge.md")),
            Err(Unread::Skipped(SkipReason::TooLarge))
        );
        for refused in [
            root.join("link.md"),
            root.join("dir/plan.md"),
            root.join("../outside/plan.md"),
            outside.join("plan.md"),
            root.clone(),
        ] {
            let unread = read(&refused);
            assert!(
                matches!(unread, Err(Unread::Skipped(SkipReason::Unreadable { .. }))),
                "{}: {unread:?}",
                refused.display()
            );
        }
    }
}
