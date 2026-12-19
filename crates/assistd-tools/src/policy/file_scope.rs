//! Where the in-daemon file commands resolve the paths they are given: the
//! host's whole filesystem, or only what lies beneath one directory and the
//! inputs mounted inside it.

use std::fs::{File, Metadata, ReadDir};
use std::io::{self, ErrorKind};
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use parking_lot::RwLock;
use rustix::fs::{FileType, Mode, OFlags, ResolveFlags};
use rustix::io::Errno;

use assistd_utils::path::lexical_clean;

use super::sandbox::InputBind;

/// The view of the filesystem a command's file arguments resolve in.
/// Every method touches the filesystem, so call it on the blocking pool.
#[derive(Debug, Clone, Default)]
pub enum FileScope {
    /// The daemon's own view: any path the user could open.
    #[default]
    Host,
    /// Only paths beneath a [`ConfinedRoot`].
    Confined(Arc<ConfinedRoot>),
}

impl FileScope {
    /// Open the regular file or directory at `path` read-only with its size,
    /// refusing devices, FIFOs and sockets as `assistd_utils::fs::open_regular_or_dir` does.
    pub(crate) fn open_regular_or_dir(&self, path: &Path) -> io::Result<(File, u64)> {
        match self {
            Self::Host => assistd_utils::fs::open_regular_or_dir(path),
            Self::Confined(root) => {
                let fd = root.open_beneath(path, OFlags::PATH)?;
                assistd_utils::fs::open_regular_or_dir(&reopen_path(&fd))
            }
        }
    }

    /// The entries of the directory at `path`. Each entry's own path is not
    /// meaningful under [`FileScope::Confined`]: join its name onto `path`.
    pub(crate) fn read_dir(&self, path: &Path) -> io::Result<ReadDir> {
        match self {
            Self::Host => std::fs::read_dir(path),
            Self::Confined(root) => {
                let fd = root.open_beneath(path, OFlags::PATH | OFlags::DIRECTORY)?;
                std::fs::read_dir(reopen_path(&fd))
            }
        }
    }

    /// The metadata of `path` itself, not of what a symlink there points at.
    pub(crate) fn symlink_metadata(&self, path: &Path) -> io::Result<Metadata> {
        match self {
            Self::Host => std::fs::symlink_metadata(path),
            Self::Confined(root) => {
                File::from(root.open_beneath(path, OFlags::PATH | OFlags::NOFOLLOW)?).metadata()
            }
        }
    }

    /// The metadata of what `path` names, following symlinks.
    pub(crate) fn metadata(&self, path: &Path) -> io::Result<Metadata> {
        match self {
            Self::Host => std::fs::metadata(path),
            Self::Confined(root) => File::from(root.open_beneath(path, OFlags::PATH)?).metadata(),
        }
    }

    /// `path` made absolute as an open would start it, with no symlink resolved: from the
    /// daemon's working directory on the host, from the root's home when confined.
    pub(crate) fn absolute(&self, path: &Path) -> io::Result<PathBuf> {
        match self {
            Self::Host if path.is_absolute() => Ok(path.to_path_buf()),
            Self::Host => Ok(std::env::current_dir()?.join(path)),
            Self::Confined(root) => Ok(lexical_clean(&root.home.join(path))),
        }
    }

    /// The directory `~` expands to: `$HOME` on the host, the root's home
    /// when confined.
    pub(crate) fn expand_tilde(&self, raw: &str) -> PathBuf {
        match self {
            Self::Host => assistd_utils::path::expand_tilde_from_env(raw),
            Self::Confined(root) => assistd_utils::path::expand_tilde(raw, &root.home),
        }
    }

    /// The absolute path `raw` names with `~` expanded, and when confined with `.` and
    /// `..` resolved by name as an open resolves them; `None` when `raw` is relative.
    pub fn absolute_path(&self, raw: &str) -> Option<PathBuf> {
        let path = self.expand_tilde(raw);
        path.is_absolute().then(|| match self {
            Self::Host => path,
            Self::Confined(_) => lexical_clean(&path),
        })
    }

    /// Open what `path` names, through a symlink if it is one, for an agent here to hand
    /// to another: anything on the host, and when confined only a mount or the root's
    /// home, or a path beneath either. Fails for anything but a regular file or directory.
    pub fn open_input(&self, path: &Path) -> io::Result<OpenedInput> {
        let fd = match self {
            Self::Host => rustix::fs::open(path, OFlags::PATH | OFlags::CLOEXEC, Mode::empty())?,
            Self::Confined(root) => root.open_to_hand_on(path)?,
        };
        match FileType::from_raw_mode(rustix::fs::fstat(&fd)?.st_mode) {
            FileType::Directory => Ok(OpenedInput { fd, is_dir: true }),
            FileType::RegularFile => Ok(OpenedInput { fd, is_dir: false }),
            _ => Err(io::Error::new(
                ErrorKind::InvalidInput,
                "not a regular file or directory",
            )),
        }
    }

    /// Whether `below` names something inside the directory `dir` with every symlink and
    /// `..` on the way resolved there: on the host inside `dir` itself, and when confined
    /// inside the mount or home that holds it.
    pub fn resolves_beneath(&self, dir: &Path, below: &Path) -> bool {
        match self {
            Self::Host => rustix::fs::open(
                dir,
                OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .is_ok_and(|held| open_confined(&held, below, OFlags::PATH, below).is_ok()),
            Self::Confined(root) => root.open_to_hand_on(&dir.join(below)).is_ok(),
        }
    }
}

/// The regular file or directory an agent hands on, held open, so that what is checked
/// and measured is what the agent it is handed to is shown.
#[derive(Debug)]
pub struct OpenedInput {
    pub(crate) fd: OwnedFd,
    pub(crate) is_dir: bool,
}

impl OpenedInput {
    /// A path that opens the very file or directory held, for as long as it is held.
    pub fn held_path(&self) -> PathBuf {
        reopen_path(&self.fd)
    }
}

/// A directory the kernel resolves paths beneath, refusing `..`, absolute
/// symlinks and any other route out of it, with host files or directories
/// mounted at paths inside it. Relative paths start at `home`.
#[derive(Debug)]
pub struct ConfinedRoot {
    dir: PathBuf,
    fd: OwnedFd,
    home: PathBuf,
    mounts: RwLock<Vec<Mount>>,
}

/// A host file or directory, held open, that paths at and beneath `at`
/// resolve in, confined to it as the root is to its directory.
#[derive(Debug)]
struct Mount {
    at: PathBuf,
    fd: Arc<OwnedFd>,
    is_dir: bool,
}

impl ConfinedRoot {
    /// `dir`, which must be canonical, with relative paths resolving under
    /// `home`, one of its subdirectories.
    pub(crate) fn open(dir: PathBuf, home: PathBuf) -> io::Result<Self> {
        let fd = rustix::fs::open(
            &dir,
            OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )?;
        Ok(Self {
            dir,
            fd,
            home,
            mounts: RwLock::default(),
        })
    }

    /// Resolve `at`, a path beneath the root that no other mount covers, and
    /// everything under it in `input`.
    pub(crate) fn mount(&self, at: PathBuf, input: OpenedInput) {
        let OpenedInput { fd, is_dir } = input;
        let fd = Arc::new(fd);
        self.mounts.write().push(Mount { at, fd, is_dir });
    }

    /// Every mount as a sandbox binds it, from the descriptor paths resolve in here.
    pub(crate) fn binds(&self) -> Vec<InputBind> {
        let mounts = self.mounts.read();
        let bind = |mount: &Mount| InputBind {
            fd: Arc::clone(&mount.fd),
            at: mount.at.clone(),
        };
        mounts.iter().map(bind).collect()
    }

    /// An `O_PATH` descriptor for `path`, which must name a place beneath the
    /// root; anything else fails with `PermissionDenied`. `..` is resolved
    /// lexically first, so a path climbs into or out of a mount by its name.
    fn open_beneath(&self, path: &Path, flags: OFlags) -> io::Result<OwnedFd> {
        let absolute = lexical_clean(&self.home.join(path));
        if let Some(opened) = self.open_mounted(&absolute, flags, path) {
            return opened;
        }
        let beneath = absolute
            .strip_prefix(&self.dir)
            .map_err(|_| outside_root(path))?;
        open_confined(&self.fd, beneath, flags, path)
    }

    /// An `O_PATH` descriptor for `path` as [`ConfinedRoot::open_beneath`] opens it,
    /// refusing a place that is neither in a mount nor in the home.
    fn open_to_hand_on(&self, path: &Path) -> io::Result<OwnedFd> {
        let absolute = lexical_clean(&self.home.join(path));
        if let Some(opened) = self.open_mounted(&absolute, OFlags::PATH, path) {
            return opened;
        }
        if !absolute.starts_with(&self.home) {
            return Err(not_to_hand_on(path));
        }
        let beneath = absolute
            .strip_prefix(&self.dir)
            .map_err(|_| outside_root(path))?;
        open_confined(&self.fd, beneath, OFlags::PATH, path)
    }

    /// `absolute`, with `path` the way it was written, opened in the mount that covers
    /// it; `None` when none does.
    fn open_mounted(
        &self,
        absolute: &Path,
        flags: OFlags,
        path: &Path,
    ) -> Option<io::Result<OwnedFd>> {
        self.mounts.read().iter().find_map(|mount| {
            let rest = absolute.strip_prefix(&mount.at).ok()?;
            Some(mount.open(rest, flags, path))
        })
    }
}

impl Mount {
    /// `rest` beneath the mount; for a mounted file, only the file itself.
    fn open(&self, rest: &Path, flags: OFlags, path: &Path) -> io::Result<OwnedFd> {
        if self.is_dir {
            return open_confined(&self.fd, rest, flags, path);
        }
        if !rest.as_os_str().is_empty() || flags.contains(OFlags::DIRECTORY) {
            return Err(Errno::NOTDIR.into());
        }
        self.fd.try_clone()
    }
}

/// `beneath` opened under the directory `fd`, mapping an escape to
/// [`outside_root`] for `path`.
fn open_confined(fd: &OwnedFd, beneath: &Path, flags: OFlags, path: &Path) -> io::Result<OwnedFd> {
    let beneath = if beneath.as_os_str().is_empty() {
        Path::new(".")
    } else {
        beneath
    };
    rustix::fs::openat2(
        fd,
        beneath,
        flags | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::BENEATH | ResolveFlags::NO_MAGICLINKS,
    )
    .map_err(|errno| match errno {
        Errno::XDEV => outside_root(path),
        errno => errno.into(),
    })
}

fn outside_root(path: &Path) -> io::Error {
    io::Error::new(
        ErrorKind::PermissionDenied,
        format!("{} is outside the sandbox", path.display()),
    )
}

fn not_to_hand_on(path: &Path) -> io::Error {
    io::Error::new(
        ErrorKind::PermissionDenied,
        format!(
            "{} is neither a file handed to you nor one in your home directory",
            path.display()
        ),
    )
}

/// The procfs path that opens the very file `fd` refers to, with no path
/// resolved again.
fn reopen_path(fd: &OwnedFd) -> PathBuf {
    PathBuf::from(format!("/proc/self/fd/{}", fd.as_raw_fd()))
}
