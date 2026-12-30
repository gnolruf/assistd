//! A sub-agent's disposable world: one fresh directory per relay, showing its
//! inputs read-only in place, and the only part of the host its commands can see.
//! Its only way to the network, if any, is its in-process `web` command.

use std::collections::HashSet;
use std::ffi::OsString;
use std::fs::{File, Permissions};
use std::io::{self, ErrorKind};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tracing::warn;

use assistd_search::SearxngClient;
use assistd_utils::path::{free_name, is_plain_file_name, is_showable};

use crate::command::CommandRegistry;
use crate::commands::{
    BashCommand, BashPolicyCfg, WebCommand, WriteCommand, WritePolicyCfg, register_readers,
};
use crate::policy::{
    ApprovalGate, ConfinedRoot, ConfirmationGate, EgressPolicy, FileScope, OpenedInput,
    SandboxInfo, on_blocking_pool,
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
    #[error("input {path:?} cannot be shown as {name:?}, which is not a plain file name")]
    InputName { path: PathBuf, name: OsString },
    #[error(
        "input {path:?}, shown as {name:?}, cannot be handed over: its path or name holds a \
         line break, an invisible character or a chat-template token"
    )]
    Unshowable { path: PathBuf, name: OsString },
    #[error("more than one input is named {0:?}")]
    DuplicateInput(OsString),
    #[error("cannot hand over input {}: {source}", path.display())]
    Input {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// A file or directory a quarantine shows read-only as `name` in its input directory.
/// `source` is its path as the agent that hands it over sees it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountedInput {
    pub source: PathBuf,
    pub name: OsString,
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
    inputs: Mutex<Vec<MountedInput>>,
}

impl Quarantine {
    /// A new quarantine under `parent` wrapped as `sandbox` wraps, showing each of `inputs`
    /// read-only in [`Quarantine::input_dir`] under its name, opened as the agent whose
    /// paths resolve in `from` names it, and with `egress` a `web` command.
    pub async fn create(
        parent: &Path,
        sandbox: &SandboxInfo,
        inputs: Vec<MountedInput>,
        from: &FileScope,
        egress: Option<Egress>,
    ) -> Result<Self, QuarantineError> {
        let parent = parent.to_path_buf();
        let from = from.clone();
        let (dir, root, inputs) = on_blocking_pool(move || {
            let opened = Self::open_inputs(&inputs, &from)?;
            let (dir, root) = RelayDir::create(&parent)?;
            for (input, opened) in inputs.iter().zip(opened) {
                mount_input(&root, opened, dir.path.join(INPUT_DIR).join(&input.name))
                    .map_err(|error| cannot_hand_over(&input.source, error))?;
            }
            Ok((dir, root, inputs))
        })
        .await?;
        let root = Arc::new(root);
        let egress = egress.map(RelayEgress::from);
        let sandbox = sandbox.quarantined(
            dir.path.join(HOME_DIR),
            vec![dir.path.join(INPUT_DIR), dir.path.join(OUTPUT_DIR)],
            Arc::clone(&root),
        );
        Ok(Self {
            egress,
            dir,
            root,
            sandbox: Arc::new(sandbox),
            inputs: Mutex::new(inputs),
        })
    }

    /// Open each of `inputs` as the agent whose paths resolve in `from` names it. Refuses a
    /// name that is shared or no plain file name, a path or name that is not showable, and an
    /// input that agent cannot hand on. Blocks on the filesystem.
    pub fn open_inputs(
        inputs: &[MountedInput],
        from: &FileScope,
    ) -> Result<Vec<OpenedInput>, QuarantineError> {
        check_input_names(inputs)?;
        inputs
            .iter()
            .map(|input| {
                from.open_input(&input.source)
                    .map_err(|error| cannot_hand_over(&input.source, error))
            })
            .collect()
    }

    /// Show the host's `source` read-only among the inputs too, under its file name or
    /// the first free name after it, to the commands started from now on, and return
    /// where it is seen. Touches the filesystem, so call it on the blocking pool.
    pub fn show_also(&self, source: &Path) -> Result<PathBuf, QuarantineError> {
        self.mount_also(source)
            .map_err(|error| cannot_hand_over(source, error))
    }

    fn mount_also(&self, source: &Path) -> io::Result<PathBuf> {
        let file_name = source.file_name().ok_or(ErrorKind::InvalidInput)?;
        let opened = FileScope::Host.open_input(source)?;
        let mut inputs = self.inputs.lock();
        let name = free_name(file_name.to_os_string(), |name| {
            inputs.iter().any(|input| input.name == name)
        });
        let at = self.input_dir().join(&name);
        mount_input(&self.root, opened, at.clone())?;
        inputs.push(MountedInput {
            source: source.to_path_buf(),
            name,
        });
        Ok(at)
    }

    /// What the input directory shows, in the order shown.
    pub fn inputs(&self) -> Vec<MountedInput> {
        self.inputs.lock().clone()
    }

    /// Where the paths of an agent inside resolve: beneath this directory and its inputs.
    pub fn scope(&self) -> FileScope {
        FileScope::Confined(Arc::clone(&self.root))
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

/// Refuse a name that is not one normal path component, a path or name that is not showable,
/// and two inputs sharing a name.
fn check_input_names(inputs: &[MountedInput]) -> Result<(), QuarantineError> {
    let mut seen = HashSet::new();
    inputs.iter().try_for_each(|input| {
        if !is_plain_file_name(&input.name) {
            return Err(QuarantineError::InputName {
                path: input.source.clone(),
                name: input.name.clone(),
            });
        }
        if !is_showable(&input.source) || !is_showable(Path::new(&input.name)) {
            return Err(QuarantineError::Unshowable {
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

/// Make an empty mount point of `input`'s kind at `at`, and mount it there for both
/// the in-process readers and the sandbox, from the one descriptor.
fn mount_input(root: &ConfinedRoot, input: OpenedInput, at: PathBuf) -> io::Result<()> {
    if input.is_dir {
        std::fs::create_dir(&at)?;
    } else {
        File::create_new(&at)?;
    }
    root.mount(at, input);
    Ok(())
}

fn cannot_hand_over(source: &Path, error: io::Error) -> QuarantineError {
    QuarantineError::Input {
        path: source.to_path_buf(),
        source: error,
    }
}
