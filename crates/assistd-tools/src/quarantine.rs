//! A sub-agent's disposable world: one fresh directory per relay, showing its
//! inputs read-only in place, and the only part of the host its commands can see.
//! Its only way to the network, if any, is its in-process `web` command.

use std::collections::HashSet;
use std::ffi::OsString;
use std::fs::{File, Permissions};
use std::io::{self, ErrorKind};
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use rustix::fs::{FileType, Mode, OFlags};
use tracing::warn;

use assistd_search::SearxngClient;

use crate::command::CommandRegistry;
use crate::commands::{
    BashCommand, BashPolicyCfg, WebCommand, WriteCommand, WritePolicyCfg, register_readers,
};
use crate::policy::{
    ApprovalGate, ConfinedRoot, ConfirmationGate, EgressPolicy, InputBind, SandboxInfo,
    on_blocking_pool,
};

const INPUT_DIR: &str = "input";
const HOME_DIR: &str = "home";
const OUTPUT_DIR: &str = "output";
/// Inside the home, so that every command that may write may write there.
const OUT_DIR: &str = "out";

/// Why a quarantine could not be set up.
#[derive(Debug, thiserror::Error)]
pub enum QuarantineError {
    #[error("cannot create a quarantine directory under {}: {source}", parent.display())]
    Create {
        parent: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("input {} cannot be shown as {name:?}, which is not a plain file name", path.display())]
    InputName { path: PathBuf, name: OsString },
    #[error("more than one input is named {0:?}")]
    DuplicateInput(OsString),
    #[error("cannot hand over input {}: {source}", path.display())]
    Input {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// A file or directory of the host a quarantine shows read-only as `name` in its input
/// directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MountedInput {
    pub source: PathBuf,
    pub name: OsString,
}

impl MountedInput {
    /// `source` shown under its own file name; `None` when it has none.
    pub fn under_file_name(source: PathBuf) -> Option<Self> {
        let name = source.file_name()?.to_os_string();
        Some(Self { source, name })
    }
}

/// How a quarantine's `web` reaches the web: asking `hosts` about each host,
/// and through `search` for `web search` when it is enabled.
#[derive(Debug, Clone)]
pub struct Egress {
    pub hosts: ApprovalGate,
    pub search: Option<SearxngClient>,
}

/// A relay's directory and the sandbox over it: its inputs read-only, a writable home with
/// an `out` for what the caller is handed, and a spill directory, all at their host paths.
/// Only its in-process `web` has network, with egress. Dropping it removes it all.
#[derive(Debug)]
pub struct Quarantine {
    egress: Option<RelayEgress>,
    dir: RelayDir,
    root: Arc<ConfinedRoot>,
    sandbox: Arc<SandboxInfo>,
}

impl Quarantine {
    /// A new quarantine under `parent` wrapped as `sandbox` wraps, showing each of `inputs`
    /// read-only in [`Quarantine::input_dir`] under its name, and with `egress` a `web`
    /// command.
    pub async fn create(
        parent: &Path,
        sandbox: &SandboxInfo,
        inputs: Vec<MountedInput>,
        egress: Option<Egress>,
    ) -> Result<Self, QuarantineError> {
        let parent = parent.to_path_buf();
        let (dir, root, binds) = on_blocking_pool(move || {
            let (dir, mut root) = RelayDir::create(&parent)?;
            let binds = mount_inputs(&mut root, &dir.path.join(INPUT_DIR), &inputs)?;
            Ok((dir, root, binds))
        })
        .await?;
        let egress = egress.map(RelayEgress::from);
        let sandbox = sandbox.quarantined(
            dir.path.join(HOME_DIR),
            vec![dir.path.join(INPUT_DIR), dir.path.join(OUTPUT_DIR)],
            binds,
        );
        Ok(Self {
            egress,
            dir,
            root: Arc::new(root),
            sandbox: Arc::new(sandbox),
        })
    }

    /// Refuse `inputs` [`Quarantine::create`] could not mount: one whose name is not a
    /// plain file name, two sharing a name, or one missing or neither a regular file nor a
    /// directory. Touches the filesystem, so call it on the blocking pool.
    pub fn check_inputs(inputs: &[MountedInput]) -> Result<(), QuarantineError> {
        check_input_names(inputs)?;
        inputs.iter().try_for_each(|input| {
            let unusable = |source| QuarantineError::Input {
                path: input.source.clone(),
                source,
            };
            let meta = std::fs::metadata(&input.source).map_err(unusable)?;
            if meta.is_file() || meta.is_dir() {
                Ok(())
            } else {
                Err(unusable(not_a_file_or_dir()))
            }
        })
    }

    /// Where the inputs are, read-only.
    pub fn input_dir(&self) -> PathBuf {
        self.dir.path.join(INPUT_DIR)
    }

    /// The writable `$HOME` and working directory of every command.
    pub fn home_dir(&self) -> PathBuf {
        self.dir.path.join(HOME_DIR)
    }

    /// Where the sub-agent leaves the files its caller should have, inside the home.
    pub fn out_dir(&self) -> PathBuf {
        self.home_dir().join(OUT_DIR)
    }

    /// Where truncated output is spilled to, readable by every command.
    pub fn output_dir(&self) -> PathBuf {
        self.dir.path.join(OUTPUT_DIR)
    }

    /// `cat` and `ls` confined to this directory, `echo`, `write` limited to the home, and
    /// `bash` and the text programs in the quarantine sandbox under `bash`'s rules, asking
    /// `gate` as usual. With
    /// egress, also `web`, held to HTTPS on port 443 of approved public hosts.
    pub fn commands(
        &self,
        bash: &BashPolicyCfg,
        gate: Arc<dyn ConfirmationGate>,
    ) -> CommandRegistry {
        let home = self.home_dir();
        let bash_cfg = Arc::new(BashPolicyCfg {
            scratch: Some(home.clone()),
            ..bash.clone()
        });
        let mut commands = CommandRegistry::confined(Arc::clone(&self.root));
        register_readers(&mut commands, &bash_cfg, &self.sandbox, &gate);
        commands.register(WriteCommand::new(
            Arc::new(WritePolicyCfg::within(home)),
            Arc::clone(&gate),
            Arc::clone(&self.sandbox),
        ));
        commands.register(BashCommand::new(bash_cfg, Arc::clone(&self.sandbox), gate));
        if let Some(egress) = &self.egress {
            commands.register(WebCommand::under(
                egress.policy.clone(),
                egress.search.clone(),
            ));
        }
        commands
    }
}

/// The rule a relay's `web` fetches are held to, and its web search.
#[derive(Debug)]
struct RelayEgress {
    policy: EgressPolicy,
    search: Option<SearxngClient>,
}

impl From<Egress> for RelayEgress {
    fn from(egress: Egress) -> Self {
        Self {
            policy: EgressPolicy::https_only(egress.hosts),
            search: egress.search,
        }
    }
}

/// A canonical directory removed with everything in it when dropped, even
/// what a sandboxed command made unwritable.
#[derive(Debug)]
struct RelayDir {
    path: PathBuf,
}

impl RelayDir {
    /// A new directory under `parent` with empty input, home and output
    /// subdirectories and an empty `out` in the home, and the root that confines
    /// paths to it.
    fn create(parent: &Path) -> Result<(Self, ConfinedRoot), QuarantineError> {
        let create_error = |source| QuarantineError::Create {
            parent: parent.to_path_buf(),
            source,
        };
        let path = tempfile::Builder::new()
            .prefix("relay-")
            .tempdir_in(parent)
            .map_err(create_error)?
            .keep();
        let dir = Self {
            path: std::fs::canonicalize(&path).map_err(create_error)?,
        };
        for name in [INPUT_DIR, HOME_DIR, OUTPUT_DIR] {
            std::fs::create_dir(dir.path.join(name)).map_err(create_error)?;
        }
        std::fs::create_dir(dir.path.join(HOME_DIR).join(OUT_DIR)).map_err(create_error)?;
        let root =
            ConfinedRoot::open(dir.path.clone(), dir.path.join(HOME_DIR)).map_err(create_error)?;
        Ok((dir, root))
    }
}

impl Drop for RelayDir {
    fn drop(&mut self) {
        if std::fs::remove_dir_all(&self.path).is_ok() {
            return;
        }
        make_dirs_writable(&self.path);
        if let Err(error) = std::fs::remove_dir_all(&self.path) {
            warn!(
                target: "assistd::policy",
                path = %self.path.display(),
                %error,
                "cannot remove a relay's quarantine directory"
            );
        }
    }
}

/// Give the owner full access to `dir` and every directory under it, so
/// their entries can be removed. Symlinks are not followed.
fn make_dirs_writable(dir: &Path) {
    if !std::fs::symlink_metadata(dir).is_ok_and(|meta| meta.is_dir()) {
        return;
    }
    let _ = std::fs::set_permissions(dir, Permissions::from_mode(0o700));
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        make_dirs_writable(&entry.path());
    }
}

/// Mount every input under its name in `input_dir`, both for `root`'s readers and,
/// through the returned binds, for the sandbox.
fn mount_inputs(
    root: &mut ConfinedRoot,
    input_dir: &Path,
    inputs: &[MountedInput],
) -> Result<Vec<InputBind>, QuarantineError> {
    check_input_names(inputs)?;
    inputs
        .iter()
        .map(|input| {
            mount_input(root, &input.source, input_dir.join(&input.name)).map_err(|source| {
                QuarantineError::Input {
                    path: input.source.clone(),
                    source,
                }
            })
        })
        .collect()
}

/// Refuse a name that is not one normal path component, and two inputs sharing a name.
fn check_input_names(inputs: &[MountedInput]) -> Result<(), QuarantineError> {
    let mut seen = HashSet::new();
    inputs.iter().try_for_each(|input| {
        let mut components = Path::new(&input.name).components();
        let plain = matches!(
            (components.next(), components.next()),
            (Some(Component::Normal(only)), None) if only == input.name
        );
        if !plain {
            return Err(QuarantineError::InputName {
                path: input.source.clone(),
                name: input.name.clone(),
            });
        }
        if !seen.insert(&input.name) {
            return Err(QuarantineError::DuplicateInput(input.name.clone()));
        }
        Ok(())
    })
}

/// Open the regular file or directory at `source`, through a symlink if it is
/// one, make an empty mount point of its kind at `at`, and mount it there for
/// both the in-process readers and the sandbox, from the one descriptor.
fn mount_input(root: &mut ConfinedRoot, source: &Path, at: PathBuf) -> io::Result<InputBind> {
    let fd = rustix::fs::open(source, OFlags::PATH | OFlags::CLOEXEC, Mode::empty())?;
    match FileType::from_raw_mode(rustix::fs::fstat(&fd)?.st_mode) {
        FileType::Directory => std::fs::create_dir(&at)?,
        FileType::RegularFile => {
            File::create_new(&at)?;
        }
        _ => return Err(not_a_file_or_dir()),
    }
    root.mount(at.clone(), fd.try_clone()?)?;
    Ok(InputBind {
        fd: Arc::new(fd),
        at,
    })
}

fn not_a_file_or_dir() -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, "not a regular file or directory")
}
