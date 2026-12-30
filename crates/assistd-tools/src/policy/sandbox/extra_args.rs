//! `bwrap_extra_args` as a command gets them: with nothing writable in them, or with what
//! commands must not change locked inside each writable bind.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use super::Protected;
use super::home::{SandboxHome, ancestors_between, command_dir_placeholders, existing_paths};
use crate::policy::path_class::StartupPaths;
use crate::policy::watched::LockedPaths;

/// The flags that bind a host path writable, each with its read-only form.
const WRITABLE_BINDS: [(&str, &str); 3] = [
    ("--bind", "--ro-bind"),
    ("--bind-try", "--ro-bind-try"),
    ("--bind-fd", "--ro-bind-fd"),
];

/// The flags that bind a source on a destination with its devices usable,
/// which bwrap cannot also make read-only.
const DEVICE_BINDS: [&str; 2] = ["--dev-bind", "--dev-bind-try"];

/// The flags that mount something other than a writable host path at their second argument.
const OTHER_TWO_OPERAND_MOUNTS: [&str; 5] = [
    "--ro-bind",
    "--ro-bind-try",
    "--ro-bind-fd",
    "--bind-data",
    "--ro-bind-data",
];

/// The flags whose one argument is where they mount.
const ONE_OPERAND_MOUNTS: [&str; 6] = [
    "--tmpfs",
    "--dev",
    "--proc",
    "--mqueue",
    "--tmp-overlay",
    "--ro-overlay",
];

/// What commands must not change wherever a bind shows it.
#[derive(Debug)]
pub(super) struct KeptPaths {
    /// Directories a host shell, systemd or a login runs programs from, existing or not.
    run_from: Vec<PathBuf>,
    /// Those of `run_from` that exist, home's `bin` directories and the shell profiles, symlinks
    /// resolved.
    run_unasked: Vec<PathBuf>,
    /// The protected directories and the watched paths, symlinks resolved, like `sockets`.
    protected: Vec<PathBuf>,
    sockets: Vec<PathBuf>,
}

impl KeptPaths {
    /// The directories of `host_path`, `home`'s `bin` directories, `startup`, `protected` and
    /// `watched`. Blocks on the filesystem.
    pub(super) fn read(
        home: Option<&SandboxHome>,
        host_path: &[PathBuf],
        startup: &StartupPaths,
        protected: &Protected,
        watched: &LockedPaths,
    ) -> Self {
        let login_dirs = home.map_or_default(SandboxHome::login_command_dirs);
        let run_from = [host_path, &startup.dirs, &login_dirs].concat();
        let mut run_unasked = home.map_or_else(
            || existing_paths(&run_from),
            |home| home.all_command_dirs(&run_from),
        );
        run_unasked.extend(existing_paths(&startup.shell_profiles));
        let watched: Vec<PathBuf> = watched.paths().map(Path::to_path_buf).collect();
        Self {
            run_from,
            run_unasked,
            protected: existing_paths(&[&protected.dirs[..], &watched].concat()),
            sockets: existing_paths(&protected.sockets),
        }
    }
}

/// What a [`Lock`] mounts over a path.
#[derive(Debug)]
enum Cover {
    /// The host directory, writable: a mount point cannot be renamed.
    RenameGuard(PathBuf),
    /// The host path, read-only.
    ReadOnly(PathBuf),
    /// An empty read-only directory.
    Empty,
    /// These directories merged as an overlay does, bottom first, read-only.
    Merged(Vec<PathBuf>),
    /// `/dev/null`, over a socket.
    Null,
}

/// One mount that keeps commands from changing what a writable mount shows at `at`.
#[derive(Debug)]
struct Lock {
    at: PathBuf,
    cover: Cover,
}

impl Lock {
    /// The flags that mount the lock, and whether it is writable until a `--remount-ro`, as
    /// one must be while bwrap creates mount points in it.
    fn mount_flags(self, holds_later_mounts: bool) -> (Vec<OsString>, bool) {
        let Self { at, cover } = self;
        match cover {
            Cover::RenameGuard(dir) => (bind_flags("--bind", dir, at), false),
            Cover::ReadOnly(path) if holds_later_mounts => (bind_flags("--bind", path, at), true),
            Cover::ReadOnly(path) => (bind_flags("--ro-bind", path, at), false),
            Cover::Null => (bind_flags("--ro-bind", "/dev/null".into(), at), false),
            Cover::Empty => (vec!["--tmpfs".into(), at.into()], true),
            Cover::Merged(layers) => {
                let mut flags: Vec<OsString> = layers
                    .into_iter()
                    .flat_map(|layer| ["--overlay-src".into(), layer.into()])
                    .collect();
                flags.extend(["--tmp-overlay".into(), at.into()]);
                (flags, true)
            }
        }
    }
}

fn bind_flags(flag: &str, source: PathBuf, at: PathBuf) -> Vec<OsString> {
    vec![flag.into(), source.into(), at.into()]
}

/// A host path mounted writable, which may be elsewhere than at its own path.
#[derive(Debug)]
struct WritableMount {
    /// Where writes land: an overlay's upper directory. Symlinks resolved, as bwrap does.
    source: PathBuf,
    dest: PathBuf,
    /// An overlay's read-only layers, bottom first; none for a bind.
    lower_layers: Vec<PathBuf>,
}

impl WritableMount {
    /// `None` when `source` does not exist, so bwrap mounts nothing.
    fn new(source: &Path, dest: &str, lower_layers: Vec<PathBuf>) -> Option<Self> {
        Some(Self {
            source: std::fs::canonicalize(source).ok()?,
            dest: PathBuf::from(dest),
            lower_layers,
        })
    }

    /// Where the mount shows the host's `real_path`, if it does.
    fn shown_at(&self, real_path: &Path) -> Option<PathBuf> {
        let below = real_path.strip_prefix(&self.source).ok()?;
        Some(self.dest.components().chain(below.components()).collect())
    }

    /// The mounts over what this one shows of `kept`, in the order they go in.
    fn locks(&self, kept: &KeptPaths) -> Vec<Lock> {
        let placeholders =
            command_dir_placeholders(&kept.run_from, &kept.run_unasked, |real_dir| {
                real_dir.starts_with(&self.source)
            });
        let mut locks = if self.lower_layers.is_empty() {
            self.bind_locks(kept, &placeholders)
        } else {
            self.overlay_locks(kept, &placeholders)
        };
        locks.extend(kept.sockets.iter().filter_map(|socket| {
            Some(Lock {
                at: self.shown_at(socket)?,
                cover: Cover::Null,
            })
        }));
        locks
    }

    /// Self-binds of the ancestors, so that a command cannot rename one and rebuild what is
    /// beneath, then the read-only mounts.
    fn bind_locks(&self, kept: &KeptPaths, placeholders: &[PathBuf]) -> Vec<Lock> {
        let rename_guards = self
            .rename_guards(kept, placeholders)
            .into_iter()
            .filter_map(|dir| {
                Some(Lock {
                    at: self.shown_at(&dir)?,
                    cover: Cover::RenameGuard(dir),
                })
            });
        let read_only = |paths: &[PathBuf]| -> Vec<Lock> {
            paths
                .iter()
                .filter_map(|path| self.read_only_lock(path))
                .collect()
        };
        let empty_mounts = placeholders.iter().filter_map(|dir| {
            Some(Lock {
                at: self.shown_at(dir)?,
                cover: Cover::Empty,
            })
        });
        rename_guards
            .chain(read_only(&kept.run_unasked))
            .chain(empty_mounts)
            .chain(read_only(&kept.protected))
            .collect()
    }

    /// A read-only bind over the part of the mount that is in `real_path`, all of it when the
    /// source is.
    fn read_only_lock(&self, real_path: &Path) -> Option<Lock> {
        let (source, at) = if self.source.starts_with(real_path) {
            (self.source.clone(), self.dest.clone())
        } else {
            (real_path.to_path_buf(), self.shown_at(real_path)?)
        };
        Some(Lock {
            at,
            cover: Cover::ReadOnly(source),
        })
    }

    /// Read-only merged views of the overlay's top-level entries that hold something to lock,
    /// or of all of it when the upper directory is itself in a locked one. Whole entries,
    /// since a rename guard beneath one would have to be a second writable overlay.
    fn overlay_locks(&self, kept: &KeptPaths, placeholders: &[PathBuf]) -> Vec<Lock> {
        let mut locked = [&kept.run_unasked[..], placeholders, &kept.protected]
            .into_iter()
            .flatten();
        if locked.clone().any(|path| self.source.starts_with(path)) {
            return vec![Lock {
                at: self.dest.clone(),
                cover: self.merged_view(Path::new("")),
            }];
        }
        let entries: BTreeSet<&Path> = locked
            .by_ref()
            .chain(&kept.sockets)
            .filter_map(|path| path.strip_prefix(&self.source).ok())
            .filter_map(|below| below.components().next())
            .map(|entry| Path::new(entry.as_os_str()))
            .collect();
        entries
            .into_iter()
            .map(|entry| Lock {
                at: self.dest.join(entry),
                cover: self.merged_view(entry),
            })
            .collect()
    }

    /// What the overlay shows at `below` its root: its directories there merged down to the
    /// first layer that has something else, which hides the layers beneath.
    fn merged_view(&self, below: &Path) -> Cover {
        let mut layers = Vec::new();
        for layer in std::iter::once(&self.source).chain(self.lower_layers.iter().rev()) {
            let path = layer.join(below);
            match std::fs::symlink_metadata(&path) {
                Ok(found) if found.is_dir() => layers.push(path),
                Ok(found) if found.is_file() && layers.is_empty() => return Cover::ReadOnly(path),
                Ok(_) => break,
                Err(_) => {}
            }
        }
        if layers.is_empty() {
            return Cover::Empty;
        }
        layers.reverse();
        Cover::Merged(layers)
    }

    /// The directories between the source and each path to lock, parent first, but none in a
    /// directory that is itself locked.
    fn rename_guards(&self, kept: &KeptPaths, placeholders: &[PathBuf]) -> Vec<PathBuf> {
        let locked = || {
            kept.run_unasked
                .iter()
                .chain(placeholders)
                .chain(&kept.protected)
        };
        let mut guards: Vec<PathBuf> = locked()
            .chain(&kept.sockets)
            .filter(|path| path.starts_with(&self.source))
            .flat_map(|path| ancestors_between(path, &self.source))
            .filter(|ancestor| !locked().any(|locked| ancestor.starts_with(locked)))
            .collect();
        guards.sort();
        guards.dedup();
        guards
    }
}

/// `extra_args` with `kept` locked right after each flag that mounts some of it writable, so
/// that the flags after it still win over the mounts this adds. A lock a later flag needs a
/// mount point in turns read-only at the end. Blocks on the filesystem.
pub(super) fn guarded_extra_args(extra_args: &[String], kept: &KeptPaths) -> Vec<OsString> {
    let mut args = Vec::with_capacity(extra_args.len());
    let mut lower_layers = Vec::new();
    let mut remounts: Vec<PathBuf> = Vec::new();
    let mut rest = extra_args;
    while let [flag, tail @ ..] = rest {
        let parsed = ParsedFlag::parse(flag, tail, &mut lower_layers);
        let (flag_args, tail) = rest.split_at(1 + parsed.operands);
        args.extend(flag_args.iter().map(OsString::from));
        if let Some(dest) = parsed.mounts_at {
            remounts.retain(|at| !at.starts_with(dest));
        }
        for lock in parsed.writable.iter().flat_map(|mount| mount.locks(kept)) {
            let at = lock.at.clone();
            remounts.retain(|covered| !covered.starts_with(&at));
            let holds_later_mounts = names_path_inside(tail, &at);
            let (flags, needs_remount) = lock.mount_flags(holds_later_mounts);
            args.extend(flags);
            match (needs_remount, holds_later_mounts) {
                (true, true) => remounts.push(at),
                (true, false) => args.extend(["--remount-ro".into(), at.into()]),
                (false, _) => {}
            }
        }
        rest = tail;
    }
    args.extend(
        remounts
            .into_iter()
            .flat_map(|at| ["--remount-ro".into(), at.into()]),
    );
    args
}

fn names_path_inside(args: &[String], dir: &Path) -> bool {
    args.iter()
        .map(Path::new)
        .any(|path| path != dir && path.starts_with(dir))
}

/// What one of `bwrap_extra_args` mounts.
#[derive(Debug, Default)]
struct ParsedFlag<'args> {
    /// How many arguments after the flag belong to it, 0 when it mounts nothing.
    operands: usize,
    mounts_at: Option<&'args Path>,
    writable: Option<WritableMount>,
}

impl<'args> ParsedFlag<'args> {
    /// `flag` with its operands from `tail`. An `--overlay-src` joins `lower_layers`, which the
    /// next overlay takes.
    fn parse(flag: &str, tail: &'args [String], lower_layers: &mut Vec<PathBuf>) -> Self {
        let mount = |operands: usize, dest: &'args String, writable| Self {
            operands,
            mounts_at: Some(Path::new(dest)),
            writable,
        };
        match (flag, tail) {
            ("--overlay-src", [layer, ..]) => {
                lower_layers.push(PathBuf::from(layer));
                Self {
                    operands: 1,
                    ..Self::default()
                }
            }
            ("--overlay", [upper, _, dest, ..]) => {
                let layers = std::mem::take(lower_layers);
                mount(3, dest, WritableMount::new(Path::new(upper), dest, layers))
            }
            ("--bind-fd", [fd, dest, ..]) => {
                let source = Path::new("/proc/self/fd").join(fd);
                mount(2, dest, WritableMount::new(&source, dest, Vec::new()))
            }
            (flag, [source, dest, ..]) if is_writable_bind(flag) => {
                let source = Path::new(source);
                mount(2, dest, WritableMount::new(source, dest, Vec::new()))
            }
            (flag, [_, dest, ..]) if OTHER_TWO_OPERAND_MOUNTS.contains(&flag) => {
                mount(2, dest, None)
            }
            (flag, [dest, ..]) if ONE_OPERAND_MOUNTS.contains(&flag) => {
                lower_layers.clear();
                mount(1, dest, None)
            }
            _ => Self::default(),
        }
    }
}

fn is_writable_bind(flag: &str) -> bool {
    DEVICE_BINDS.contains(&flag) || WRITABLE_BINDS.iter().any(|(writable, _)| *writable == flag)
}

/// `extra_args` mounting nothing writable: [`WRITABLE_BINDS`] in their read-only form, an
/// `--overlay` as a read-only one with its upper directory the top layer, and no
/// [`DEVICE_BINDS`], leaving the profile's own `/dev`.
pub(super) fn read_only_extra_args(extra_args: &[String]) -> Vec<&str> {
    let mut args = Vec::with_capacity(extra_args.len());
    let mut rest = extra_args;
    while let [flag, tail @ ..] = rest {
        rest = match (flag.as_str(), tail) {
            (flag, [_, _, tail @ ..]) if DEVICE_BINDS.contains(&flag) => tail,
            ("--overlay", [upper, _, dest, tail @ ..]) => {
                args.extend(["--overlay-src", upper, "--ro-overlay", dest]);
                tail
            }
            (flag, tail) => {
                args.push(read_only_bind(flag));
                tail
            }
        };
    }
    args
}

/// `flag` in its read-only form when it is one of [`WRITABLE_BINDS`], else itself.
fn read_only_bind(flag: &str) -> &str {
    WRITABLE_BINDS
        .iter()
        .find(|(writable, _)| *writable == flag)
        .map_or(flag, |(_, read_only)| read_only)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guarded(extra_args: &[&str], kept: &KeptPaths) -> Vec<String> {
        let extra_args: Vec<String> = extra_args.iter().map(ToString::to_string).collect();
        guarded_extra_args(&extra_args, kept)
            .into_iter()
            .map(|arg| arg.into_string().expect("UTF-8 path"))
            .collect()
    }

    #[test]
    fn a_writable_bind_is_followed_by_locks_on_what_it_shows() {
        let host = tempfile::tempdir().expect("tempdir");
        let root = std::fs::canonicalize(host.path()).expect("canonical root");
        for dir in ["local/bin", "local/share/answers", "local/opt"] {
            std::fs::create_dir_all(root.join(dir)).expect(dir);
        }
        let path_of = |path: &str| root.join(path).to_string_lossy().into_owned();
        let protected = Protected {
            dirs: vec![root.join("local/share/answers")],
            ..Protected::default()
        };
        let host_path = [root.join("local/bin"), root.join("local/opt/bin")];
        let kept = KeptPaths::read(
            None,
            &host_path,
            &StartupPaths::default(),
            &protected,
            &LockedPaths::default(),
        );
        let (local, share, opt) = (
            path_of("local"),
            path_of("local/share"),
            path_of("local/opt"),
        );
        let (bin, answers) = (path_of("local/bin"), path_of("local/share/answers"));

        let bind = ["--bind", &local, "/mnt/local"];
        let locks = [
            ["--bind", &opt, "/mnt/local/opt"],
            ["--bind", &share, "/mnt/local/share"],
            ["--ro-bind", &bin, "/mnt/local/bin"],
        ]
        .concat();
        let empty_mount = [
            "--tmpfs",
            "/mnt/local/opt/bin",
            "--remount-ro",
            "/mnt/local/opt/bin",
        ];
        let protection = ["--ro-bind", &answers, "/mnt/local/share/answers"];
        let later = ["--tmpfs", "/mnt/local/share", "--share-net"];
        assert_eq!(
            guarded(&[bind, later].concat(), &kept),
            [&bind[..], &locks, &empty_mount, &protection, &later].concat()
        );

        let inside = ["--dev-bind", &answers, "/mnt/answers"];
        assert_eq!(
            guarded(&inside, &kept),
            [inside, ["--ro-bind", &answers, "/mnt/answers"]].concat()
        );
    }

    #[test]
    fn what_runs_unasked_from_a_dot_entry_is_locked_in_a_bind_of_it() {
        let home_dir = tempfile::tempdir().expect("tempdir");
        let home = std::fs::canonicalize(home_dir.path()).expect("canonical home");
        for dir in [".local/bin", ".config/autostart", ".config/fish"] {
            std::fs::create_dir_all(home.join(dir)).expect(dir);
        }
        let path_of = |path: &str| home.join(path).to_string_lossy().into_owned();
        let sandbox_home = SandboxHome::read(Some(path_of(""))).expect("usable home");
        let startup = StartupPaths::of(&home, None, None);
        let kept = KeptPaths::read(
            Some(&sandbox_home),
            &[],
            &startup,
            &Protected::default(),
            &LockedPaths::default(),
        );

        let (local, bin) = (path_of(".local"), path_of(".local/bin"));
        let missing_data = path_of(".local/share");
        let bind = ["--bind", &local, &local];
        assert_eq!(
            guarded(&bind, &kept),
            [
                &bind[..],
                &["--ro-bind", &bin, &bin],
                &["--tmpfs", &missing_data, "--remount-ro", &missing_data],
            ]
            .concat()
        );

        let config = path_of(".config");
        let (autostart, fish) = (path_of(".config/autostart"), path_of(".config/fish"));
        let (environment, systemd) = (path_of(".config/environment.d"), path_of(".config/systemd"));
        let bind = ["--bind", &config, &config];
        assert_eq!(
            guarded(&bind, &kept),
            [
                &bind[..],
                &["--ro-bind", &autostart, &autostart],
                &["--ro-bind", &fish, &fish],
                &["--tmpfs", &environment, "--remount-ro", &environment],
                &["--tmpfs", &systemd, "--remount-ro", &systemd],
            ]
            .concat()
        );
    }

    #[test]
    fn a_missing_login_command_dir_is_mounted_empty_in_a_bind_of_its_parent() {
        let home_dir = tempfile::tempdir().expect("tempdir");
        let home = std::fs::canonicalize(home_dir.path()).expect("canonical home");
        std::fs::create_dir(home.join(".local")).expect(".local");
        let path_of = |path: &str| home.join(path).to_string_lossy().into_owned();
        let sandbox_home = SandboxHome::read(Some(path_of(""))).expect("usable home");
        let kept = KeptPaths::read(
            Some(&sandbox_home),
            &[],
            &StartupPaths::default(),
            &Protected::default(),
            &LockedPaths::default(),
        );

        let (local, bin) = (path_of(".local"), path_of(".local/bin"));
        let bind = ["--bind", &local, &local];
        assert_eq!(
            guarded(&bind, &kept),
            [&bind[..], &["--tmpfs", &bin, "--remount-ro", &bin]].concat()
        );
    }

    #[test]
    fn a_lock_a_later_mount_replaces_is_not_remounted() {
        let host = tempfile::tempdir().expect("tempdir");
        let root = std::fs::canonicalize(host.path()).expect("canonical root");
        let bin = root.join("bin");
        std::fs::create_dir(&bin).expect("bin");
        let kept = KeptPaths::read(
            None,
            std::slice::from_ref(&bin),
            &StartupPaths::default(),
            &Protected::default(),
            &LockedPaths::default(),
        );
        let (root, bin) = (root.to_string_lossy(), bin.to_string_lossy());
        let bind = ["--bind", &root, "/mnt"];
        let inside = ["--ro-bind", "/opt/tool", "/mnt/bin/tool"];
        let opened = ["--bind", &bin, "/mnt/bin"];
        assert_eq!(
            guarded(&[bind, inside].concat(), &kept),
            [&bind[..], &opened, &inside, &["--remount-ro", "/mnt/bin"]].concat()
        );

        let replaced = ["--tmpfs", "/mnt/bin"];
        assert_eq!(
            guarded(&[&bind[..], &inside, &replaced].concat(), &kept),
            [&bind[..], &opened, &inside, &replaced].concat()
        );
    }

    #[test]
    fn a_read_only_script_gets_the_extra_args_with_nothing_writable_in_them() {
        let extra_args: Vec<String> = ["--bind", "/srv/data", "/srv/data"]
            .into_iter()
            .chain(["--dev-bind", "/dev", "/dev", "--share-net"])
            .chain(["--overlay-src", "/srv/base"])
            .chain(["--overlay", "/srv/upper", "/srv/work", "/srv/merged"])
            .map(String::from)
            .collect();
        let read_only: Vec<&str> = ["--ro-bind", "/srv/data", "/srv/data", "--share-net"]
            .into_iter()
            .chain(["--overlay-src", "/srv/base", "--overlay-src", "/srv/upper"])
            .chain(["--ro-overlay", "/srv/merged"])
            .collect();

        assert_eq!(read_only_extra_args(&extra_args), read_only);
    }
}
