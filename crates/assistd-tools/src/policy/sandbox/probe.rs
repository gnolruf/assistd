//! Resolving the requested sandbox at startup: the programs it needs, a scope the user's
//! systemd manager accepts, and the host's program and unit directories.

use std::ffi::{OsStr, OsString};
use std::os::unix::fs::MetadataExt;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{self, Component, Path, PathBuf};
use std::sync::Arc;

use assistd_utils::program::{ProgramError, find_program};
use rustix::fs::Access;
use rustix::process::geteuid;
use tracing::{info, warn};

use super::confined::ConfinedSpawner;
use super::scope::{CommandScope, ScopeError};
use super::{
    Profile, Protected, SANDBOX_PATH, SandboxInfo, SandboxPrograms, SandboxRequest, SharedDirs,
    ToolSandbox, ToolsDisabled,
};

/// Most symlinks followed from a program's name to its file, as many as the kernel follows.
const MAX_PROGRAM_LINKS: usize = 40;

/// Why [`probe_sandbox`] could not satisfy the requested sandbox.
#[derive(Debug, thiserror::Error)]
pub enum SandboxError {
    #[error(
        "tools.bash.sandbox = \"bwrap\" but `bwrap` cannot be run: {0}. \
         Install bubblewrap, or set sandbox to \"auto\" to start with tools disabled."
    )]
    BwrapNotFound(ProgramError),
    #[error(
        "tools.bash.sandbox = \"bwrap\" but `{program}` cannot be run from the sandbox's \
         PATH: {reason}. Install util-linux, or set sandbox to \"auto\" to start with tools \
         disabled."
    )]
    UtilLinuxNotFound {
        program: &'static str,
        reason: ProgramError,
    },
    #[error(
        "tools.bash.sandbox = \"bwrap\" but sandboxed commands cannot run in a capped systemd \
         scope: {0}. Run assistd in a systemd user session, or set sandbox to \"auto\" to start \
         with tools disabled."
    )]
    ScopeUnavailable(ScopeError),
}

/// A program the bwrap sandbox needs and cannot run.
#[derive(Debug)]
enum MissingProgram {
    Bwrap(ProgramError),
    UtilLinux {
        program: &'static str,
        reason: ProgramError,
    },
    Scope(ScopeError),
}

impl From<MissingProgram> for SandboxError {
    fn from(missing: MissingProgram) -> Self {
        match missing {
            MissingProgram::Bwrap(reason) => Self::BwrapNotFound(reason),
            MissingProgram::UtilLinux { program, reason } => {
                Self::UtilLinuxNotFound { program, reason }
            }
            MissingProgram::Scope(error) => Self::ScopeUnavailable(error),
        }
    }
}

impl From<MissingProgram> for ToolsDisabled {
    fn from(missing: MissingProgram) -> Self {
        match missing {
            MissingProgram::Bwrap(reason) => Self::BwrapMissing(reason),
            MissingProgram::UtilLinux { program, reason } => {
                Self::UtilLinuxMissing { program, reason }
            }
            MissingProgram::Scope(error) => Self::ScopeUnavailable(error),
        }
    }
}

/// Resolve `request` against the environment, once per process; `Auto` without `bwrap`, like
/// `None`, disables tools. Fails with [`SandboxError::BwrapNotFound`] when `request` is `Bwrap`
/// and no `bwrap` is on `PATH`.
pub fn probe_sandbox(
    request: SandboxRequest,
    extra_args: Vec<String>,
    protected: Protected,
    shared: SharedDirs,
) -> Result<ToolSandbox, SandboxError> {
    let path_env = std::env::var_os("PATH").unwrap_or_default();
    probe_sandbox_with_path(request, extra_args, protected, shared, &path_env)
}

fn probe_sandbox_with_path(
    request: SandboxRequest,
    extra_args: Vec<String>,
    protected: Protected,
    shared: SharedDirs,
    path_env: &OsStr,
) -> Result<ToolSandbox, SandboxError> {
    let disabled = match (request, find_sandbox_programs(path_env)) {
        (SandboxRequest::Bwrap, Err(missing)) => return Err(missing.into()),
        (SandboxRequest::None, _) => ToolsDisabled::ByConfig,
        (SandboxRequest::Auto, Err(missing)) => missing.into(),
        (SandboxRequest::Auto | SandboxRequest::Bwrap, Ok(programs)) => {
            match confined_spawner(&programs.bwrap, &extra_args) {
                Ok(confined) => {
                    announce_bwrap(&programs.bwrap);
                    let program_dirs = program_dirs(path_env, &protected.programs);
                    return Ok(ToolSandbox::Bwrap(Arc::new(SandboxInfo {
                        programs,
                        extra_args,
                        protected,
                        shared,
                        watched: Arc::default(),
                        program_dirs,
                        unit_dirs: user_unit_dirs(path_env),
                        confined,
                        profile: Profile::Host,
                    })));
                }
                Err(disabled) => disabled,
            }
        }
    };
    warn!(target: "assistd::policy", "{disabled}");
    Ok(ToolSandbox::Disabled(disabled))
}

/// `bwrap` and `systemd-run` on `path_env`, with a scope started to check
/// the manager accepts one, and `prlimit` and `choom` on [`SANDBOX_PATH`],
/// where the sandbox runs them.
fn find_sandbox_programs(path_env: &OsStr) -> Result<SandboxPrograms, MissingProgram> {
    let bwrap = find_program(Path::new("bwrap"), path_env).map_err(MissingProgram::Bwrap)?;
    let prlimit = find_util_linux("prlimit")?;
    let choom = find_util_linux("choom")?;
    let scope = CommandScope::probe(path_env).map_err(MissingProgram::Scope)?;
    Ok(SandboxPrograms {
        bwrap,
        prlimit,
        choom,
        scope,
    })
}

fn find_util_linux(program: &'static str) -> Result<PathBuf, MissingProgram> {
    find_program(Path::new(program), OsStr::new(SANDBOX_PATH))
        .map_err(|reason| MissingProgram::UtilLinux { program, reason })
}

/// The spawner that keeps commands off abstract sockets, needed only when
/// `extra_args` shares the network namespace they belong to.
fn confined_spawner(
    bwrap: &Path,
    extra_args: &[String],
) -> Result<Option<ConfinedSpawner>, ToolsDisabled> {
    if !shares_network(extra_args) {
        return Ok(None);
    }
    let spawner = ConfinedSpawner::start().map_err(|error| {
        warn!(target: "assistd::policy", %error, "cannot confine networked sandboxed commands");
        ToolsDisabled::AbstractSocketsReachable
    })?;
    if is_setuid(bwrap) {
        warn!(
            target: "assistd::policy",
            path = %bwrap.display(),
            "bwrap is setuid, but --share-net runs it with no_new_privs (Landlock requires \
             it), so it gets no root privileges: commands fail unless unprivileged user \
             namespaces are enabled"
        );
    }
    Ok(Some(spawner))
}

fn announce_bwrap(bwrap: &Path) {
    info!(
        target: "assistd::policy",
        path = %bwrap.display(),
        "bash sandbox: bubblewrap enabled"
    );
}

/// The absolute directories `systemd-analyze` on `path_env` says user units
/// load from; empty when it cannot run, leaving the spec's paths guarded.
fn user_unit_dirs(path_env: &OsStr) -> Vec<PathBuf> {
    let output = find_program(Path::new("systemd-analyze"), path_env)
        .ok()
        .and_then(|program| {
            std::process::Command::new(program)
                .args(["--user", "unit-paths"])
                .stdin(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .output()
                .ok()
        })
        .filter(|output| output.status.success());
    let Some(output) = output else {
        info!(
            target: "assistd::policy",
            "systemd-analyze cannot list the user unit path; guarding the XDG defaults only"
        );
        return Vec::new();
    };
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
        .collect()
}

/// The absolute directories of `path_env`, or [`SANDBOX_PATH`]'s when it
/// has none. Relative entries resolve against whatever directory a command
/// happens to be in, so they are dropped.
pub(super) fn host_path(path_env: &OsStr) -> Vec<PathBuf> {
    let dirs: Vec<PathBuf> = std::env::split_paths(path_env)
        .filter(|dir| dir.is_absolute())
        .collect();
    if dirs.is_empty() {
        std::env::split_paths(SANDBOX_PATH).collect()
    } else {
        dirs
    }
}

/// The [`host_path`] of `path_env`, then where each of `programs` lies. Reads the symlinks
/// that lead to them.
fn program_dirs(path_env: &OsStr, programs: &[PathBuf]) -> Vec<PathBuf> {
    let home = std::env::var_os("HOME").and_then(|home| std::fs::canonicalize(home).ok());
    let located = programs
        .iter()
        .flat_map(|program| program_places(program, path_env, home.as_deref()));
    host_path(path_env).into_iter().chain(located).collect()
}

/// The directory of `program`'s file, or the file alone where that is `home`, and of every
/// symlink on the way to it, among its directories too, that this user could replace. Empty
/// for a bare name that is not on `path_env`.
fn program_places(program: &Path, path_env: &OsStr, home: Option<&Path>) -> Vec<PathBuf> {
    let is_bare_name = program.components().count() == 1;
    let named = match find_program(program, path_env) {
        Ok(found) => found,
        Err(_) if is_bare_name => return Vec::new(),
        Err(_) => program.to_path_buf(),
    };
    let Ok(named) = path::absolute(named) else {
        return Vec::new();
    };
    let FollowedPath { file, link_dirs } = FollowedPath::of(&named);
    let holds_home = |dir: &Path| home.is_some_and(|home| home.starts_with(dir));
    let file_place = match file.parent() {
        Some(dir) if home != Some(dir) => dir.to_path_buf(),
        _ => file,
    };
    link_dirs
        .into_iter()
        .filter(|dir| !holds_home(dir) && is_changeable(dir))
        .chain([file_place])
        .collect()
}

/// Where an absolute path leads once every symlink in it is followed.
#[derive(Debug)]
struct FollowedPath {
    file: PathBuf,
    /// The directory of each symlink followed, itself free of symlinks.
    link_dirs: Vec<PathBuf>,
}

impl FollowedPath {
    /// Follows at most [`MAX_PROGRAM_LINKS`] symlinks; what is missing is taken as written.
    fn of(path: &Path) -> Self {
        let mut file = PathBuf::new();
        let mut link_dirs = Vec::new();
        let mut pending = reversed_components(path);
        while let Some(component) = pending.pop() {
            if component == ".." {
                file.pop();
                continue;
            }
            let next = file.join(&component);
            match std::fs::read_link(&next) {
                Ok(target) if link_dirs.len() < MAX_PROGRAM_LINKS => {
                    link_dirs.push(file.clone());
                    pending.extend(reversed_components(&target));
                }
                _ => file = next,
            }
        }
        Self { file, link_dirs }
    }
}

fn reversed_components(path: &Path) -> Vec<OsString> {
    path.components()
        .rev()
        .filter(|component| *component != Component::CurDir)
        .map(|component| component.as_os_str().to_os_string())
        .collect()
}

/// Whether this user can change what `dir` holds, or the mode that keeps them from it.
fn is_changeable(dir: &Path) -> bool {
    rustix::fs::access(dir, Access::WRITE_OK).is_ok()
        || std::fs::metadata(dir).is_ok_and(|meta| meta.uid() == geteuid().as_raw())
}

/// Whether `extra_args` share the host's network namespace with commands.
fn shares_network(extra_args: &[String]) -> bool {
    extra_args.iter().any(|arg| arg == "--share-net")
}

#[cfg(unix)]
pub(super) fn is_setuid(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|md| md.permissions().mode() & 0o4000 != 0)
}

#[cfg(not(unix))]
pub(super) fn is_setuid(_path: &Path) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_path_keeps_only_absolute_entries() {
        assert_eq!(
            host_path(OsStr::new("/usr/bin::.:bin:/bin")),
            [PathBuf::from("/usr/bin"), PathBuf::from("/bin")]
        );
        assert_eq!(
            host_path(OsStr::new(".:")),
            std::env::split_paths(SANDBOX_PATH).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_program_lies_where_it_is_named_and_where_each_symlink_to_it_leads() {
        let home_dir = tempfile::tempdir().expect("tempdir");
        let home = std::fs::canonicalize(home_dir.path()).expect("canonical home");
        for dir in ["bin", "llama/build", "links"] {
            std::fs::create_dir_all(home.join(dir)).expect(dir);
        }
        for file in ["llama/build/server", "loose"] {
            std::fs::write(home.join(file), "").expect(file);
            let mode = std::fs::Permissions::from_mode(0o755);
            std::fs::set_permissions(home.join(file), mode).expect("chmod");
        }
        let symlink = |target: &str, link: &str| {
            std::os::unix::fs::symlink(target, home.join(link)).expect(link);
        };
        symlink("../llama/build/server", "links/server");
        symlink("../links/server", "bin/server");
        let path_env = home.join("bin").into_os_string();
        let places = |program: &Path| -> Vec<PathBuf> {
            program_places(program, &path_env, Some(&home))
                .iter()
                .map(|place| std::fs::canonicalize(place).unwrap_or_else(|_| place.clone()))
                .collect()
        };

        let linked = [
            home.join("bin"),
            home.join("links"),
            home.join("llama/build"),
        ];
        assert_eq!(places(Path::new("server")), linked);
        assert_eq!(places(&home.join("bin/server")), linked);
        assert_eq!(places(&home.join("loose")), [home.join("loose")]);
        let unbuilt = home.join("whisper/build/server");
        assert_eq!(places(&unbuilt), [home.join("whisper/build")]);
        assert!(places(Path::new("absent")).is_empty());

        std::fs::create_dir_all(home.join("llama/v2/build")).expect("release");
        symlink("v2", "llama/current");
        symlink("llama", "alias");
        let released = [home.join("llama"), home.join("llama/v2/build")];
        for named in ["llama/current/build/server", "alias/current/build/server"] {
            assert_eq!(places(&home.join(named)), released, "{named}");
        }
    }

    #[test]
    fn probe_sandbox_disables_tools_when_disabled_or_bwrap_is_absent() {
        for (request, expected) in [
            (SandboxRequest::None, ToolsDisabled::ByConfig),
            (
                SandboxRequest::Auto,
                ToolsDisabled::BwrapMissing(ProgramError::NotOnPath),
            ),
        ] {
            let probed = probe_sandbox_with_path(
                request,
                Vec::new(),
                Protected::default(),
                SharedDirs::default(),
                OsStr::new(""),
            )
            .unwrap_or_else(|e| panic!("{request:?}: {e}"));
            assert!(
                matches!(&probed, ToolSandbox::Disabled(reason) if *reason == expected),
                "{request:?}: {probed:?}"
            );
        }
    }

    #[test]
    fn probe_sandbox_disables_tools_when_none_even_with_bwrap_present() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bwrap = dir.path().join("bwrap");
        std::fs::write(&bwrap, "").expect("write");
        std::fs::set_permissions(&bwrap, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        let probed = probe_sandbox_with_path(
            SandboxRequest::None,
            Vec::new(),
            Protected::default(),
            SharedDirs::default(),
            dir.path().as_os_str(),
        )
        .expect("none never fails");
        assert!(matches!(
            probed,
            ToolSandbox::Disabled(ToolsDisabled::ByConfig)
        ));
    }

    #[test]
    fn probe_sandbox_bwrap_missing_fails_startup() {
        probe_sandbox_with_path(
            SandboxRequest::Bwrap,
            Vec::new(),
            Protected::default(),
            SharedDirs::default(),
            OsStr::new(""),
        )
        .expect_err("bwrap is required but absent from PATH");
    }
}
