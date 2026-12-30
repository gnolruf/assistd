//! `bwrap_extra_args` as a command gets them: with nothing writable in them, or with what
//! commands must not change locked inside each writable bind.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use super::Protected;
use super::home::{SandboxHome, ancestors_between, command_dir_placeholders, existing_paths};
use crate::policy::path_class::StartupPaths;

/// The flags that bind a host path writable, each with its read-only form.
const WRITABLE_BINDS: [(&str, &str); 3] = [
    ("--bind", "--ro-bind"),
    ("--bind-try", "--ro-bind-try"),
    ("--bind-fd", "--ro-bind-fd"),
];

/// The flags that bind a source on a destination with its devices usable,
/// which bwrap cannot also make read-only.
const DEVICE_BINDS: [&str; 2] = ["--dev-bind", "--dev-bind-try"];

/// What commands must not change wherever a bind shows it.
#[derive(Debug)]
pub(super) struct KeptPaths {
    /// Directories a host shell, systemd or a login runs programs from, existing or not.
    run_from: Vec<PathBuf>,
    /// Those of `run_from` that exist, home's `bin` directories and the shell profiles, symlinks
    /// resolved.
    run_unasked: Vec<PathBuf>,
    /// Symlinks resolved, like `sockets`.
    protected_dirs: Vec<PathBuf>,
    sockets: Vec<PathBuf>,
}

impl KeptPaths {
    /// The directories of `host_path`, `home`'s `bin` directories, `startup` and `protected`.
    /// Blocks on the filesystem.
    pub(super) fn read(
        home: Option<&SandboxHome>,
        host_path: &[PathBuf],
        startup: &StartupPaths,
        protected: &Protected,
    ) -> Self {
        let run_from = [host_path, &startup.dirs].concat();
        let mut run_unasked = home.map_or_else(
            || existing_paths(&run_from),
            |home| home.all_command_dirs(&run_from),
        );
        run_unasked.extend(existing_paths(&startup.shell_profiles));
        Self {
            run_from,
            run_unasked,
            protected_dirs: existing_paths(&protected.dirs),
            sockets: existing_paths(&protected.sockets),
        }
    }
}

/// A host path mounted writable, which may be elsewhere than at its own path.
#[derive(Debug)]
struct WritableMount {
    /// Symlinks resolved, as bwrap does.
    source: PathBuf,
    dest: PathBuf,
}

impl WritableMount {
    /// `None` when `source` does not exist, so bwrap mounts nothing.
    fn new(source: &Path, dest: &str) -> Option<Self> {
        Some(Self {
            source: std::fs::canonicalize(source).ok()?,
            dest: PathBuf::from(dest),
        })
    }

    /// Where the mount shows the host's `real_path`, if it does.
    fn shown_at(&self, real_path: &Path) -> Option<PathBuf> {
        let below = real_path.strip_prefix(&self.source).ok()?;
        Some(self.dest.components().chain(below.components()).collect())
    }

    /// Mounts over what this one shows of `kept`: self-binds of the ancestors, so that a
    /// command cannot rename one and rebuild what is beneath, then the read-only mounts.
    fn lock_flags(&self, kept: &KeptPaths) -> Vec<PathBuf> {
        let placeholders =
            command_dir_placeholders(&kept.run_from, &kept.run_unasked, |real_dir| {
                real_dir.starts_with(&self.source)
            });
        let rename_guards = self
            .rename_guards(kept, &placeholders)
            .into_iter()
            .filter_map(|dir| Some(["--bind".into(), dir.clone(), self.shown_at(&dir)?]));
        let run_unasked = kept
            .run_unasked
            .iter()
            .filter_map(|dir| self.read_only_bind_of(dir));
        let empty_mounts = placeholders
            .iter()
            .filter_map(|dir| self.shown_at(dir))
            .flat_map(|at| ["--tmpfs".into(), at.clone(), "--remount-ro".into(), at]);
        let protected_dirs = kept
            .protected_dirs
            .iter()
            .filter_map(|dir| self.read_only_bind_of(dir));
        let sockets = kept
            .sockets
            .iter()
            .filter_map(|socket| self.shown_at(socket))
            .flat_map(|at| ["--ro-bind".into(), "/dev/null".into(), at]);
        rename_guards
            .chain(run_unasked)
            .flatten()
            .chain(empty_mounts)
            .chain(protected_dirs.flatten())
            .chain(sockets)
            .collect()
    }

    /// A read-only bind over the part of the mount that is in `real_path`, all of it when the
    /// source is.
    fn read_only_bind_of(&self, real_path: &Path) -> Option<[PathBuf; 3]> {
        let (source, at) = if self.source.starts_with(real_path) {
            (self.source.clone(), self.dest.clone())
        } else {
            (real_path.to_path_buf(), self.shown_at(real_path)?)
        };
        Some(["--ro-bind".into(), source, at])
    }

    /// The directories between the source and each path to lock, parent first, but none in a
    /// directory that is itself locked.
    fn rename_guards(&self, kept: &KeptPaths, placeholders: &[PathBuf]) -> Vec<PathBuf> {
        let locked = || {
            kept.run_unasked
                .iter()
                .chain(placeholders)
                .chain(&kept.protected_dirs)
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
/// that the flags after it still win over the mounts this adds. Blocks on the filesystem.
pub(super) fn guarded_extra_args(extra_args: &[String], kept: &KeptPaths) -> Vec<OsString> {
    let mut args = Vec::with_capacity(extra_args.len());
    let mut rest = extra_args;
    while let [flag, tail @ ..] = rest {
        let (operands, mount) = writable_mount(flag, tail);
        let (flag_args, tail) = rest.split_at(1 + operands);
        args.extend(flag_args.iter().map(OsString::from));
        if let Some(mount) = mount {
            args.extend(mount.lock_flags(kept).into_iter().map(OsString::from));
        }
        rest = tail;
    }
    args
}

/// How many of `tail` are operands of `flag` when it mounts a host path writable, and that
/// mount; an overlay's writes land in its upper directory.
fn writable_mount(flag: &str, tail: &[String]) -> (usize, Option<WritableMount>) {
    match (flag, tail) {
        ("--overlay", [upper, _, dest, ..]) => (3, WritableMount::new(Path::new(upper), dest)),
        ("--bind-fd", [fd, dest, ..]) => {
            let source = Path::new("/proc/self/fd").join(fd);
            (2, WritableMount::new(&source, dest))
        }
        (flag, [source, dest, ..]) if is_writable_bind(flag) => {
            (2, WritableMount::new(Path::new(source), dest))
        }
        _ => (0, None),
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
        let kept = KeptPaths::read(None, &host_path, &StartupPaths::default(), &protected);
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
        let kept = KeptPaths::read(Some(&sandbox_home), &[], &startup, &Protected::default());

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
