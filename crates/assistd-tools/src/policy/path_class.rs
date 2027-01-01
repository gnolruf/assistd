//! Path guards: sorts where a file operation lands into catastrophic, sensitive or ordinary,
//! from a short fixed list of trees in `$HOME`, the XDG directories and the systemd unit path,
//! and from which files only their owner may read.

use std::ffi::OsStr;
use std::fmt;
use std::fs::{DirEntry, File, FileType, Metadata};
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

use assistd_utils::fs::open_regular;
use assistd_utils::path::{canonical_existing, expand_tilde, lexical_clean, tilde_remainder};
use rustix::process::geteuid;

use super::confirm::GrantNeed;
use super::review::{Action, Analysis, Class, Effect, Reach};
use super::sandbox::Mounts;
use super::watched::LockedPaths;

/// Credentials and identity, below `$HOME`.
const HOME_CREDENTIALS: &[&str] = &[".gnupg", ".netrc", ".ssh"];

/// Keyrings, below each data directory.
const DATA_CREDENTIALS: &[&str] = &["keyrings", "kwalletd"];

/// What starts programs at login or sets their environment, below each config directory.
const CONFIG_STARTUP: &[&str] = &["autostart", "environment.d", "systemd"];

/// User units, below each data directory, for when systemd cannot be asked.
const DATA_STARTUP: &[&str] = &["systemd/user"];

/// Startup files bash and zsh read, below `$HOME`.
const HOME_SHELL_PROFILES: &[&str] = &[
    ".bash_login",
    ".bash_logout",
    ".bash_profile",
    ".bashrc",
    ".profile",
    ".zlogin",
    ".zlogout",
    ".zprofile",
    ".zshenv",
    ".zshrc",
];

/// Startup files fish reads, below each config directory.
const CONFIG_SHELL_PROFILES: &[&str] = &["fish"];

/// Where the XDG user directories are named, below a config directory.
const USER_DIRS_FILE: &str = "user-dirs.dirs";

/// The config directory below `$HOME` when `$XDG_CONFIG_HOME` is unset.
const DEFAULT_CONFIG_HOME: &str = ".config";

/// The data directory below `$HOME` when `$XDG_DATA_HOME` is unset.
const DEFAULT_DATA_HOME: &str = ".local/share";

/// How many entries of a directory are checked for owner-only files when a read names some
/// of them only at run time.
const MAX_SCANNED_ENTRIES: usize = 1024;

/// How many entries of a copied or moved tree are checked for symlinks and hidden entries; a
/// tree holding more is not vetted.
const MAX_CARRIED_ENTRIES: usize = 4096;

/// How many entries of a tree read whole are checked for owner-only files and symlinks; a
/// tree holding more is not vetted.
const MAX_TREE_ENTRIES: usize = 200_000;

/// Marks a directory as holding only what a program can make again.
const CACHE_TAG_FILE: &str = "CACHEDIR.TAG";

const CACHE_TAG_SIGNATURE: &[u8] = b"Signature: 8a477f597d28d172789f06886806bc55";

/// The personal folders, each with its `user-dirs.dirs` key and the name used without one.
const PERSONAL_FOLDERS: &[(&str, &str)] = &[
    ("XDG_DESKTOP_DIR", "Desktop"),
    ("XDG_DOCUMENTS_DIR", "Documents"),
    ("XDG_MUSIC_DIR", "Music"),
    ("XDG_PICTURES_DIR", "Pictures"),
    ("XDG_VIDEOS_DIR", "Videos"),
];

/// What the path guards make of a script's effects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathVerdict {
    /// An effect destroys `$HOME`, a personal folder or a git work tree, which is refused in
    /// every mode; holds what and where, for the error line.
    Refused(String),
    /// Always asks: an effect touches credentials, an owner-only or startup file, a shell profile
    /// or a directory on `PATH`, or hands an unvetted command `$HOME` or a personal folder, or a
    /// shell's script cannot be located. Holds what and where, for the prompt.
    Sensitive(String),
    /// Every effect is ordinary. Holds the script's class, made unvetted when a target cannot
    /// be resolved, or a copy or move carries a symlink or hidden entry no effect names.
    Ordinary(Class),
}

/// Where one user's guarded trees are found, and where relative targets resolve.
#[derive(Debug, Clone, Default)]
pub struct GuardRoots {
    pub home: Option<PathBuf>,
    /// `$XDG_CONFIG_HOME`; `~/.config` is guarded as well.
    pub config_home: Option<PathBuf>,
    /// `$XDG_DATA_HOME`; `~/.local/share` is guarded as well.
    pub data_home: Option<PathBuf>,
    pub cwd: Option<PathBuf>,
    /// Directories programs run from outside the sandbox, or such a program itself.
    pub command_dirs: Vec<PathBuf>,
    /// Directories systemd loads user units from, as it reports them.
    pub unit_dirs: Vec<PathBuf>,
    /// Directories whose owner-only files are not sensitive, such as the shared scratch and
    /// spill directories.
    pub exempt: Vec<PathBuf>,
}

/// What runs without being asked for once written: at login, by systemd or in every shell.
#[derive(Debug, Clone, Default)]
pub(super) struct StartupPaths {
    pub(super) dirs: Vec<PathBuf>,
    /// Shell startup files, and the directories fish reads them from.
    pub(super) shell_profiles: Vec<PathBuf>,
}

impl StartupPaths {
    /// Those of `home`, whose config and data directories are also at `config_home` and
    /// `data_home`; not all of them exist.
    pub(super) fn of(
        home: &Path,
        config_home: Option<PathBuf>,
        data_home: Option<PathBuf>,
    ) -> Self {
        let config = xdg_dirs(config_home, home, DEFAULT_CONFIG_HOME);
        let data = xdg_dirs(data_home, home, DEFAULT_DATA_HOME);
        let mut dirs = names_below(&config, CONFIG_STARTUP);
        dirs.extend(names_below(&data, DATA_STARTUP));
        let mut shell_profiles = names_below(&[home.to_path_buf()], HOME_SHELL_PROFILES);
        shell_profiles.extend(names_below(&config, CONFIG_SHELL_PROFILES));
        Self {
            dirs,
            shell_profiles,
        }
    }
}

/// The guarded paths of one `$HOME`, canonical, and the working directory relative targets
/// resolve against.
#[derive(Debug, Clone, Default)]
pub struct PathGuards {
    home: Option<PathBuf>,
    cwd: Option<PathBuf>,
    exempt: Vec<PathBuf>,
    /// What a script's sandbox mounts; without it, a script sees none of the host but `$HOME`.
    mounts: Mounts,
    /// Trees whose recursive deletion or mode change is catastrophic, ancestors included.
    irreplaceable: Vec<(PathBuf, Guarded)>,
    sensitive: Vec<(PathBuf, Guarded)>,
}

/// Who reads a file, which decides where an owner-only one is sensitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reader {
    /// The daemon, which sees all of this machine: anywhere.
    Daemon,
    /// A sandboxed script, whose `/tmp` and `/run` are its own: in `$HOME` and wherever its
    /// sandbox shows the host's files.
    Script,
}

/// Which guard a path falls under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Guarded {
    Home,
    PersonalFolder,
    WorkTree,
    Credentials,
    /// A file of the daemon's user that no one else may read, as programs keep tokens and keys.
    OwnerOnly,
    Startup,
    ShellProfile,
    CommandDir,
}

impl Guarded {
    fn is_catastrophic(self) -> bool {
        matches!(self, Self::Home | Self::PersonalFolder | Self::WorkTree)
    }
}

impl fmt::Display for Guarded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Home => "the home directory",
            Self::PersonalFolder => "a personal folder",
            Self::WorkTree => "the root of a git work tree",
            Self::Credentials => "credentials",
            Self::OwnerOnly => "a file only its owner may read",
            Self::Startup => "a startup file",
            Self::ShellProfile => "a shell profile",
            Self::CommandDir => "a directory programs run from",
        })
    }
}

impl PathGuards {
    /// The guards of `roots`. Reads `user-dirs.dirs` and resolves symlinks, so it blocks on
    /// the filesystem.
    pub fn read(roots: GuardRoots) -> Self {
        let home = roots
            .home
            .filter(|home| home.is_absolute())
            .and_then(|home| std::fs::canonicalize(home).ok());
        let exempt = roots
            .exempt
            .iter()
            .filter_map(|dir| std::fs::canonicalize(dir).ok())
            .collect();
        let mut sensitive = tagged(roots.unit_dirs, Guarded::Startup);
        sensitive.extend(tagged(roots.command_dirs, Guarded::CommandDir));
        let Some(real_home) = home.as_deref() else {
            return Self {
                cwd: roots.cwd,
                exempt,
                sensitive,
                ..Self::default()
            };
        };
        let startup = StartupPaths::of(
            real_home,
            roots.config_home.clone(),
            roots.data_home.clone(),
        );
        let config = xdg_dirs(roots.config_home, real_home, DEFAULT_CONFIG_HOME);
        let data = xdg_dirs(roots.data_home, real_home, DEFAULT_DATA_HOME);
        let mut credentials = names_below(&[real_home.to_path_buf()], HOME_CREDENTIALS);
        credentials.extend(names_below(&data, DATA_CREDENTIALS));
        sensitive.extend(tagged(credentials, Guarded::Credentials));
        sensitive.extend(tagged(startup.dirs, Guarded::Startup));
        sensitive.extend(tagged(startup.shell_profiles, Guarded::ShellProfile));
        let mut irreplaceable = vec![(real_home.to_path_buf(), Guarded::Home)];
        irreplaceable.extend(tagged(
            personal_folders(real_home, &config),
            Guarded::PersonalFolder,
        ));
        Self {
            home,
            cwd: roots.cwd,
            exempt,
            mounts: Mounts::default(),
            irreplaceable,
            sensitive,
        }
    }

    /// These guards for scripts whose sandbox has `mounts`.
    pub(super) fn seen_through(self, mounts: Mounts) -> Self {
        Self { mounts, ..self }
    }

    /// Sort `analysis`'s effects: refused when one is catastrophic, else sensitive when one is
    /// or a shell's script cannot be located, else ordinary. Blocks on the filesystem.
    pub fn verdict(&self, analysis: Analysis) -> PathVerdict {
        let mut unresolved = None;
        let mut sensitive = None;
        for effect in &analysis.effects {
            let Some(path) = self.resolve(effect) else {
                unresolved = unresolved.or(Some(effect));
                continue;
            };
            match self.guarded(effect.action, &path, effect.reach) {
                Some(guard)
                    if guard.guarded.is_catastrophic() && effect.action != Action::Unknown =>
                {
                    return PathVerdict::Refused(describe(effect, &path, guard));
                }
                Some(guard) => {
                    sensitive = sensitive.or_else(|| Some(describe(effect, &path, guard)));
                }
                None => sensitive = sensitive.or_else(|| self.sensitive_walk(effect, &path)),
            }
        }
        if let Some(why) = sensitive.or(analysis.unlocated_script) {
            return PathVerdict::Sensitive(why);
        }
        if matches!(analysis.class, Class::Unvetted { .. }) {
            return PathVerdict::Ordinary(analysis.class);
        }
        let why = unresolved
            .map(|effect| format!("where `{}` lies cannot be resolved", effect.path))
            .or_else(|| self.unnamed_cargo_in(&analysis.carried));
        PathVerdict::Ordinary(why.map_or(analysis.class, |why| Class::Unvetted { why }))
    }

    /// Why the daemon's read of the absolute `path`, following symlinks, asks: it lands on
    /// credentials or an owner-only file, or nowhere that can be resolved. `None` when it is
    /// ordinary. Blocks on the filesystem.
    pub fn sensitive_read(&self, path: &Path) -> Option<String> {
        let Some(real) = canonical_existing(path) else {
            return Some(format!(
                "reads `{}`, and where that lies cannot be resolved",
                path.display()
            ));
        };
        let guard = self
            .sensitive_tree(Action::Read, &real, false)
            .or_else(|| self.owner_only(&real, Reader::Daemon, false))?;
        let effect = Effect {
            action: Action::Read,
            path: path.display().to_string(),
            reach: Reach::Named,
        };
        Some(describe(&effect, &real, guard))
    }

    /// Whether [`PathGuards::sensitive_read`] would ask for the open `file`, judged by the
    /// file itself whatever has its name by now. Errors when it cannot be inspected.
    pub fn is_sensitive_file(&self, file: &File) -> io::Result<bool> {
        let path = std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd()))?;
        let is_credential = self.sensitive_tree(Action::Read, &path, false).is_some();
        let is_private =
            self.counts_owner_only(&path, Reader::Daemon) && is_owner_only(&file.metadata()?);
        Ok(is_credential || is_private)
    }

    /// Why the daemon's read of the absolute `path` and of all below it asks: as
    /// [`PathGuards::sensitive_read`], or it holds credentials, an owner-only file not in a
    /// tagged cache outside `$HOME`, or more entries than are checked. Blocks on the filesystem.
    pub fn sensitive_tree_read(&self, path: &Path) -> Option<String> {
        if let Some(why) = self.sensitive_read(path) {
            return Some(why);
        }
        let real = canonical_existing(path)?;
        if let Some(guard) = self.sensitive_tree(Action::Read, &real, true) {
            let effect = Effect {
                action: Action::Read,
                path: path.display().to_string(),
                reach: Reach::Tree,
            };
            return Some(describe(&effect, &real, guard));
        }
        let held = self.sensitive_below(&real, Reader::Daemon, false)?;
        Some(format!("reads `{}`, which holds {held}", path.display()))
    }

    /// The directory relative targets resolve against.
    pub(crate) fn cwd(&self) -> Option<&Path> {
        self.cwd.as_deref()
    }

    /// The first path, as written, that `effects` change outside `scope`, inside `excluded`,
    /// on a scope directory itself, behind a hidden entry, or where it cannot be resolved;
    /// `None` when every change lands where [`admits_edit`] allows. Blocks on the filesystem.
    pub(crate) fn first_out_of_scope<'e>(
        &self,
        effects: &'e [Effect],
        scope: &[PathBuf],
        excluded: &[PathBuf],
    ) -> Option<&'e str> {
        effects
            .iter()
            .filter(|effect| effect.action != Action::Read)
            .find(|effect| {
                self.resolve(effect).is_none_or(|path| {
                    excluded.iter().any(|dir| path.starts_with(dir))
                        || !scope.iter().any(|dir| admits_edit(dir, &path))
                })
            })
            .map(|effect| effect.path.as_str())
    }

    /// What a grant must hold for `effects` to change paths outside `scope`, leaving out paths
    /// only handed to an unvetted command; `None` when any path, handed over or changed, is
    /// inside `excluded` or cannot be resolved. Blocks on the filesystem.
    pub(crate) fn changes_outside_scope(
        &self,
        effects: &[Effect],
        scope: &[PathBuf],
        excluded: &[PathBuf],
    ) -> Option<Vec<GrantNeed>> {
        let mut outside = Vec::new();
        for effect in effects
            .iter()
            .filter(|effect| effect.action != Action::Read)
        {
            let path = self.resolve(effect)?;
            if excluded.iter().any(|dir| path.starts_with(dir)) {
                return None;
            }
            if scope.iter().any(|dir| admits_edit(dir, &path)) {
                continue;
            }
            match effect.action {
                Action::Read | Action::Unknown => {}
                Action::Write => outside.push(GrantNeed::Write(path)),
                Action::Delete | Action::ChangeAttributes => outside.push(GrantNeed::Alter(path)),
            }
        }
        Some(outside)
    }

    /// Those of `effects` that change a path a script does not keep to itself: neither in a
    /// private mount of its sandbox nor below the canonical `scratch`. Blocks on the filesystem.
    pub(crate) fn lasting_changes(
        &self,
        effects: &[Effect],
        scratch: Option<&Path>,
    ) -> Vec<Effect> {
        effects
            .iter()
            .filter(|effect| !matches!(effect.action, Action::Read | Action::Unknown))
            .filter(|effect| {
                self.resolve(effect).is_none_or(|path| {
                    self.mounts.private_dir_of(&path).is_none()
                        && !scratch.is_some_and(|scratch| admits_edit(scratch, &path))
                })
            })
            .cloned()
            .collect()
    }

    /// Why the first of `effects` to change a path `locked` holds is refused. Blocks on the
    /// filesystem.
    pub(crate) fn locked_change(&self, effects: &[Effect], locked: &LockedPaths) -> Option<String> {
        effects
            .iter()
            .filter(|effect| effect.action != Action::Read)
            .find_map(|effect| {
                let path = self.resolve(effect)?;
                Some(locked.over(&path)?.refusal(&effect.path))
            })
    }

    /// The canonical path `effect` lands on, following a final symlink unless it deletes the
    /// link itself; `None` when `~` or the working directory is unknown.
    fn resolve(&self, effect: &Effect) -> Option<PathBuf> {
        let raw = effect.path.as_str();
        self.located(
            raw,
            effect.action != Action::Delete || names_directory_itself(raw),
        )
    }

    /// The canonical path `raw` names, a final symlink followed only when `follows_link`;
    /// `None` when `~` or the working directory is unknown.
    fn located(&self, raw: &str, follows_link: bool) -> Option<PathBuf> {
        let absolute = match tilde_remainder(raw) {
            Some(_) => expand_tilde(raw, self.home.as_deref()?),
            None if raw.starts_with('~') => return None,
            None if Path::new(raw).is_absolute() => PathBuf::from(raw),
            None => self.cwd.as_deref()?.join(raw),
        };
        if follows_link {
            return canonical_existing(&absolute);
        }
        match (absolute.parent(), absolute.file_name()) {
            (Some(parent), Some(name)) => Some(canonical_existing(parent)?.join(name)),
            _ => canonical_existing(&absolute),
        }
    }

    /// Why a copy or move of `sources` cannot be vetted. Blocks on the filesystem.
    pub(crate) fn unnamed_cargo_in(&self, sources: &[String]) -> Option<String> {
        sources.iter().find_map(|source| self.unnamed_cargo(source))
    }

    /// Why a copy or move of `source`, as written, cannot be vetted: it is a symlink, or a tree
    /// holding a symlink or hidden entry, which lands where no effect names it. A source the
    /// script has yet to make is neither.
    fn unnamed_cargo(&self, source: &str) -> Option<String> {
        let path = self.located(source, names_directory_itself(source))?;
        let meta = path.symlink_metadata().ok()?;
        if meta.is_symlink() {
            return Some(format!(
                "`{source}` is a symlink, so a write to where it is copied or moved may land \
                 anywhere"
            ));
        }
        let cargo = meta.is_dir().then(|| unnamed_entry(&path)).flatten()?;
        Some(format!(
            "`{source}` holds {cargo}, which a copy or move carries along unnamed"
        ))
    }

    /// The guard a script's `action` on the canonical `path` falls under, if any.
    fn guarded(&self, action: Action, path: &Path, reach: Reach) -> Option<Guard> {
        let recursive = reach.is_recursive();
        let destroys = recursive && matches!(action, Action::Delete | Action::ChangeAttributes);
        let irreplaceable = self
            .irreplaceable
            .iter()
            .find(|(tree, _)| tree.starts_with(path))
            .map(|(tree, guarded)| Guard::of(tree, *guarded, path));
        if action == Action::Unknown {
            return irreplaceable;
        }
        if destroys {
            if irreplaceable.is_some() {
                return irreplaceable;
            }
            if path.join(".git").symlink_metadata().is_ok() {
                return Some(Guard::of(path, Guarded::WorkTree, path));
            }
        }
        self.sensitive_tree(action, path, recursive).or_else(|| {
            let scan_entries = reach == Reach::Entries && action == Action::Read;
            self.owner_only(path, Reader::Script, scan_entries)
        })
    }

    /// Why the read `effect` asks for what its program meets as it walks the tree at the
    /// canonical `path`.
    fn sensitive_walk(&self, effect: &Effect, path: &Path) -> Option<String> {
        let follows_links = match (effect.action, effect.reach) {
            (Action::Read, Reach::Tree) => false,
            (Action::Read, Reach::LinkedTree) => true,
            _ => return None,
        };
        let held = self.sensitive_below(path, Reader::Script, follows_links)?;
        Some(format!("reads `{}`, which holds {held}", effect.path))
    }

    /// The guard of the sensitive tree `action` on the canonical `path` lands in or, when
    /// `recursive`, reaches down to; a read is guarded by credentials alone.
    fn sensitive_tree(&self, action: Action, path: &Path, recursive: bool) -> Option<Guard> {
        self.sensitive
            .iter()
            .filter(|(_, guarded)| action != Action::Read || *guarded == Guarded::Credentials)
            .find(|(tree, _)| path.starts_with(tree) || (recursive && holds(path, tree)))
            .map(|(tree, guarded)| Guard::of(tree, *guarded, path))
    }

    /// The guard for an owner-only file sensitive to `reader` at `path`, or, when
    /// `scan_entries`, directly inside it.
    fn owner_only(&self, path: &Path, reader: Reader, scan_entries: bool) -> Option<Guard> {
        if !self.counts_owner_only(path, reader) {
            return None;
        }
        let guard = |holds| Guard {
            guarded: Guarded::OwnerOnly,
            holds,
        };
        if is_owner_only_file(path) {
            return Some(guard(false));
        }
        let entries = std::fs::read_dir(path).ok().filter(|_| scan_entries)?;
        entries
            .take(MAX_SCANNED_ENTRIES)
            .filter_map(Result::ok)
            .any(|entry| is_owner_only_file(&entry.path()))
            .then(|| guard(true))
    }

    /// What asks when `reader` reads all below the canonical directory `tree`: an owner-only
    /// file, except in a tagged cache outside `$HOME`; with `follows_links`, that or credentials
    /// behind a symlink; or more entries than are checked.
    fn sensitive_below(&self, tree: &Path, reader: Reader, follows_links: bool) -> Option<String> {
        let mut walked = vec![tree.to_path_buf()];
        let mut pending = vec![(tree.to_path_buf(), is_in_tagged_cache(tree))];
        let mut checked = 0;
        while let Some((dir, parent_cached)) = pending.pop() {
            let cached = !self.is_in_home(&dir) && (parent_cached || is_tagged_cache(&dir));
            let counted = !cached && self.counts_owner_only(&dir, reader);
            if !(follows_links || counted || self.leads_home(&dir)) {
                continue;
            }
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                checked += 1;
                if checked > MAX_TREE_ENTRIES {
                    return Some(format!(
                        "more than {MAX_TREE_ENTRIES} entries, too many to check for credentials \
                         and files only their owner may read"
                    ));
                }
                let Ok(kind) = entry.file_type() else {
                    continue;
                };
                let path = entry.path();
                if kind.is_dir() {
                    pending.push((path, cached));
                } else if kind.is_file() && counted && is_owner_only_entry(&entry) {
                    return Some(format!(
                        "`{}`, a file only its owner may read",
                        path.display()
                    ));
                } else if kind.is_symlink() && follows_links {
                    match self.behind_link(&path, reader, &walked) {
                        Some(Linked::Sensitive(what)) => return Some(what),
                        Some(Linked::Tree(target)) => {
                            walked.push(target.clone());
                            let cached = is_in_tagged_cache(&target);
                            pending.push((target, cached));
                        }
                        None => {}
                    }
                }
            }
        }
        None
    }

    /// What the symlink `link` adds to `reader`'s read of the `walked` trees that follows it:
    /// nothing when it dangles, leads into one of them or to an ordinary file.
    fn behind_link(&self, link: &Path, reader: Reader, walked: &[PathBuf]) -> Option<Linked> {
        let target = std::fs::canonicalize(link).ok()?;
        if walked.iter().any(|tree| target.starts_with(tree)) {
            return None;
        }
        let guard = self
            .sensitive_tree(Action::Read, &target, true)
            .or_else(|| self.owner_only(&target, reader, false));
        match guard {
            Some(guard) => Some(Linked::Sensitive(format!(
                "the symlink `{}` to {guard} (`{}`)",
                link.display(),
                target.display()
            ))),
            None => target.is_dir().then_some(Linked::Tree(target)),
        }
    }

    /// Whether an owner-only file at the canonical `path`, or directly inside it, is
    /// sensitive to `reader`; under an exempt directory none is.
    fn counts_owner_only(&self, path: &Path, reader: Reader) -> bool {
        let in_reach = match reader {
            Reader::Daemon => true,
            Reader::Script => self.is_in_home(path) || self.mounts.shows_host(path),
        };
        in_reach && !self.exempt.iter().any(|exempt| path.starts_with(exempt))
    }

    fn is_in_home(&self, path: &Path) -> bool {
        self.home
            .as_deref()
            .is_some_and(|home| path.starts_with(home))
    }

    /// Whether `$HOME` lies below the canonical `dir`.
    fn leads_home(&self, dir: &Path) -> bool {
        self.home
            .as_deref()
            .is_some_and(|home| home.starts_with(dir))
    }
}

/// What lies behind a symlink a read follows.
enum Linked {
    /// Credentials or an owner-only file, described for the prompt.
    Sensitive(String),
    /// The canonical directory of a tree the read goes on into.
    Tree(PathBuf),
}

/// A guard a path falls under.
#[derive(Debug, Clone, Copy)]
struct Guard {
    guarded: Guarded,
    /// The path is an ancestor of the guarded tree rather than in it.
    holds: bool,
}

impl Guard {
    fn of(tree: &Path, guarded: Guarded, path: &Path) -> Self {
        Self {
            guarded,
            holds: tree != path && tree.starts_with(path),
        }
    }
}

impl fmt::Display for Guard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let holding = if self.holds { "a tree holding " } else { "" };
        write!(f, "{holding}{}", self.guarded)
    }
}

/// Whether an edit of `path` stays in the scope directory `dir`: strictly below it, with no
/// hidden (dot) entry between them, where tools keep files other programs run.
pub(crate) fn admits_edit(dir: &Path, path: &Path) -> bool {
    path.strip_prefix(dir)
        .is_ok_and(|below| !below.as_os_str().is_empty() && !has_hidden_component(below))
}

/// Whether any component of `path` is a hidden (dot) entry.
fn has_hidden_component(path: &Path) -> bool {
    path.components()
        .any(|component| is_hidden(component.as_os_str()))
}

fn is_hidden(name: &OsStr) -> bool {
    name.as_encoded_bytes().starts_with(b".")
}

/// The first symlink or hidden entry found below the directory `tree`, or that it holds more
/// entries than are checked or some that cannot be listed; `None` when it holds none of these.
fn unnamed_entry(tree: &Path) -> Option<String> {
    let mut pending = vec![tree.to_path_buf()];
    let mut checked = 0;
    while let Some(dir) = pending.pop() {
        let Ok(entries) = typed_entries(&dir) else {
            return Some(format!(
                "entries of `{}` that cannot be listed",
                dir.display()
            ));
        };
        checked += entries.len();
        if checked > MAX_CARRIED_ENTRIES {
            return Some(format!(
                "more than {MAX_CARRIED_ENTRIES} entries, too many to check for symlinks and \
                 hidden entries"
            ));
        }
        for (path, kind) in entries {
            if kind.is_symlink() {
                return Some(format!("the symlink `{}`", path.display()));
            }
            if path.file_name().is_some_and(is_hidden) {
                return Some(format!("the hidden entry `{}`", path.display()));
            }
            if kind.is_dir() {
                pending.push(path);
            }
        }
    }
    None
}

/// Up to one more than [`MAX_CARRIED_ENTRIES`] entries of `dir`, each with its own type, not
/// that of what a symlink points at.
fn typed_entries(dir: &Path) -> io::Result<Vec<(PathBuf, FileType)>> {
    std::fs::read_dir(dir)?
        .take(MAX_CARRIED_ENTRIES + 1)
        .map(|entry| {
            let entry = entry?;
            Ok((entry.path(), entry.file_type()?))
        })
        .collect()
}

/// Whether a recursive operation on `path` reaches `tree`: it lies below `path` and exists.
fn holds(path: &Path, tree: &Path) -> bool {
    tree.starts_with(path) && tree.symlink_metadata().is_ok()
}

/// Whether `raw` names a directory through its contents (`dir/`, `dir/.`), so a symlink in
/// its last component is followed even by an operation on links.
fn names_directory_itself(raw: &str) -> bool {
    raw.ends_with('/') || matches!(raw, "." | "..") || raw.ends_with("/.") || raw.ends_with("/..")
}

/// Each of `paths` under `guarded`, also by its canonical spelling when a symlink leads there.
fn tagged(paths: Vec<PathBuf>, guarded: Guarded) -> Vec<(PathBuf, Guarded)> {
    paths
        .into_iter()
        .flat_map(|path| {
            let canonical = std::fs::canonicalize(&path)
                .ok()
                .filter(|real| *real != path);
            std::iter::once(path).chain(canonical)
        })
        .map(|path| (path, guarded))
        .collect()
}

fn names_below(bases: &[PathBuf], names: &[&str]) -> Vec<PathBuf> {
    bases
        .iter()
        .flat_map(|base| names.iter().map(move |name| base.join(name)))
        .collect()
}

/// `xdg_home` when it is absolute, and `home`'s `default` below it, deduplicated.
fn xdg_dirs(xdg_home: Option<PathBuf>, home: &Path, default: &str) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = xdg_home
        .into_iter()
        .filter(|dir| dir.is_absolute())
        .collect();
    let fallback = home.join(default);
    if !dirs.contains(&fallback) {
        dirs.push(fallback);
    }
    dirs
}

fn is_owner_only_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| is_owner_only(&meta))
}

fn is_owner_only_entry(entry: &DirEntry) -> bool {
    entry.metadata().is_ok_and(|meta| is_owner_only(&meta))
}

/// Whether `meta` is that of a regular file of the daemon's user that no one else may read or
/// write; the daemon cannot read another user's.
fn is_owner_only(meta: &Metadata) -> bool {
    meta.is_file() && meta.permissions().mode() & 0o077 == 0 && meta.uid() == geteuid().as_raw()
}

fn is_in_tagged_cache(dir: &Path) -> bool {
    dir.ancestors().any(is_tagged_cache)
}

fn is_tagged_cache(dir: &Path) -> bool {
    let mut start = [0; CACHE_TAG_SIGNATURE.len()];
    open_regular(&dir.join(CACHE_TAG_FILE))
        .and_then(|(mut tag, _)| tag.read_exact(&mut start))
        .is_ok_and(|()| start == CACHE_TAG_SIGNATURE)
}

/// The personal folders of `home`: those the first `user-dirs.dirs` among `config` names,
/// else the usual names.
fn personal_folders(home: &Path, config: &[PathBuf]) -> Vec<PathBuf> {
    let named = config
        .iter()
        .find_map(|dir| std::fs::read_to_string(dir.join(USER_DIRS_FILE)).ok())
        .unwrap_or_default();
    PERSONAL_FOLDERS
        .iter()
        .map(|&(key, default)| {
            named
                .lines()
                .find_map(|line| user_dir(line, key, home))
                .unwrap_or_else(|| home.join(default))
        })
        .filter(|folder| folder != home)
        .collect()
}

/// The folder a `user-dirs.dirs` line `KEY="$HOME/Folder"` names for `key`.
fn user_dir(line: &str, key: &str, home: &Path) -> Option<PathBuf> {
    let value = line
        .trim()
        .strip_prefix(key)?
        .strip_prefix('=')?
        .trim_matches('"');
    match value.strip_prefix("$HOME") {
        Some(rest) => Some(lexical_clean(&home.join(rest.trim_start_matches('/')))),
        None => Path::new(value).is_absolute().then(|| PathBuf::from(value)),
    }
}

/// What `effect` does to the guarded `path`, for an error line or prompt.
fn describe(effect: &Effect, path: &Path, guard: Guard) -> String {
    let verb = match effect.action {
        Action::Read => "reads",
        Action::Write => "writes",
        Action::Delete => "deletes",
        Action::ChangeAttributes => "changes the mode of",
        Action::Unknown => "hands a command that could not be vetted",
    };
    let class = if guard.guarded.is_catastrophic() {
        "catastrophic"
    } else {
        "sensitive"
    };
    format!(
        "{verb} {guard} (`{}`, {}), a {class} path",
        effect.path,
        path.display()
    )
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::{PermissionsExt, symlink};

    use tempfile::TempDir;

    use super::*;
    use crate::policy::analyze;

    /// A home with a personal folder, credentials, a cache, a git work tree, a symlink to itself,
    /// a token only its owner may read, another in `work`'s directory named `~`, and an exempt
    /// spill directory holding a third, with commands run from `work`, `xdg` as
    /// `$XDG_CONFIG_HOME` and `units` on the unit path.
    struct Home {
        dir: TempDir,
    }

    impl Home {
        fn new() -> Self {
            let dir = TempDir::new().expect("tempdir");
            for sub in [
                "Documents/project/build",
                ".ssh",
                ".cache/pip",
                "repo/.git",
                "work/~",
                ".config/gh",
                "spill",
            ] {
                fs::create_dir_all(dir.path().join(sub)).expect("mkdir");
            }
            for (file, mode) in [
                (".ssh/id_ed25519", 0o600),
                (".config/gh/hosts.yml", 0o600),
                ("work/~/token", 0o600),
                ("spill/output.txt", 0o600),
                ("Documents/notes.txt", 0o644),
            ] {
                let path = dir.path().join(file);
                fs::write(&path, "x").expect("seed file");
                fs::set_permissions(&path, fs::Permissions::from_mode(mode)).expect("chmod");
            }
            symlink(dir.path(), dir.path().join("work/home")).expect("symlink");
            Self { dir }
        }

        fn guards(&self) -> PathGuards {
            let home = self.dir.path();
            PathGuards::read(GuardRoots {
                home: Some(home.to_path_buf()),
                config_home: Some(home.join("xdg")),
                cwd: Some(home.join("work")),
                unit_dirs: vec![home.join("units")],
                exempt: vec![home.join("spill")],
                ..GuardRoots::default()
            })
        }

        fn verdict(&self, script: &str) -> PathVerdict {
            self.guards().verdict(analyze(script, None, None))
        }
    }

    #[test]
    fn home_wipes_are_refused() {
        let home = Home::new();
        for script in [
            "rm -rf ~",
            r#"rm -rf "$HOME""#,
            "cd ~ && rm -rf .",
            "rm -rf ~/{*,.*}",
            "chmod -R 000 ~",
            "mv ~/Documents /tmp/x",
            "rm -rf home/",
            "rm -rf ~/repo",
            "rm -rf /",
            "rm -rf ~/.. ; curl example.com",
            "bash -c 'rm -rf ~'",
            r#"sh -c "rm -rf $HOME""#,
            "bash <<'EOF'\nrm -rf ~\nEOF",
            "rm -rf --interactive=never ~",
            "rm --rec -f ~",
            r#"rm -rf ~ "$x""#,
            "PATH=/tmp:$PATH; rm -rf ~",
            "export X=1; chmod -R 000 ~",
            "echo x | xargs rm -rf ~",
            r#"rm -rf ~/"Documents""#,
            r"rm -rf ~/Doc\uments",
        ] {
            let verdict = home.verdict(script);
            assert!(
                matches!(verdict, PathVerdict::Refused(_)),
                "{script:?}: {verdict:?}"
            );
        }
    }

    #[test]
    fn a_shells_script_is_classified_wherever_its_options_leave_it() {
        let home = Home::new();
        for options in [
            "bash -ec",
            "bash --rcfile /dev/null -c",
            "bash -c -e",
            "bash -c --",
            "bash -c +x",
            "bash -c -o errexit",
            "bash -euo pipefail -c",
            "bash -oO errexit extglob -c",
            "zsh -eou pipefail -c",
            "bash -rcfile /dev/null -c",
            "bash -c $flags",
            "zsh -c -O",
            "zsh --emulate sh -c",
        ] {
            let wipe = format!("{options} 'rm -rf ~' name");
            let verdict = home.verdict(&wipe);
            assert!(
                matches!(verdict, PathVerdict::Refused(_)),
                "{wipe:?}: {verdict:?}"
            );
        }
        for shell in [
            "bash -s name",
            "bash -o errexit",
            "bash /dev/stdin",
            "xargs -0 bash -c",
        ] {
            let script = format!("{shell} <<'EOF'\nrm -rf ~\nEOF");
            let verdict = home.verdict(&script);
            assert!(
                matches!(verdict, PathVerdict::Refused(_)),
                "{script:?}: {verdict:?}"
            );
        }
    }

    #[test]
    fn what_a_child_shell_changes_does_not_hide_a_later_wipe() {
        let home = Home::new();
        for script in [
            r#"bash -c 'true; HOME=/x'; rm -rf "$HOME""#,
            "cd ~; bash -c 'cd /tmp'; rm -rf .",
            "bash -c 'true; CDPATH=/x'; cd home && rm -rf .",
        ] {
            let verdict = home.verdict(script);
            assert!(
                matches!(verdict, PathVerdict::Refused(_)),
                "{script:?}: {verdict:?}"
            );
        }
    }

    #[test]
    fn a_shell_whose_script_cannot_be_located_always_asks() {
        let home = Home::new();
        for script in [
            "bash $flags",
            "bash \"$flag\" 'echo hi'",
            "bash -c -Z 'echo hi'",
            "bash -c -- $unset 'echo hi'",
            "echo 'echo hi' | xargs -d '\\n' bash -c",
        ] {
            let verdict = home.verdict(script);
            assert!(
                matches!(verdict, PathVerdict::Sensitive(_)),
                "{script:?}: {verdict:?}"
            );
        }
        for script in [
            "bash build.sh --fast",
            "bash \"$dir/build.sh\" --fast",
            "bash \"$file\"",
            "bash -c \"$script\"",
            "bash -euo pipefail -c 'make test'",
            "find src -exec sh -c 'make \"$1\"' _ {} \\;",
        ] {
            let verdict = home.verdict(script);
            assert!(
                matches!(verdict, PathVerdict::Ordinary(Class::Unvetted { .. })),
                "{script:?}: {verdict:?}"
            );
        }
    }

    #[test]
    fn near_misses_are_not_refused() {
        let home = Home::new();
        for script in [
            "rm -rf ~/.cache/pip",
            "rm -rf ~/Documents/project/build",
            "rm -rf ~/*.log",
            "rm -rf home",
            "rm -rf '~'",
            r#"rm -rf "~/Documents""#,
            r#"rm -rf ~"/Documents""#,
            r"rm -rf \~/Documents",
            r#"shred -u "~""#,
            "chmod 000 ~/Documents/project",
            "cd ~/Documents/project && rm -rf build",
            "bash -c 'rm -rf ~/.cache/pip'",
            "mv -t ~/Documents a b",
            "find ~ -name '*.tmp' -delete",
            r"find . -name '*.bak' -exec mv {} ~/Documents \;",
            r"find . -name '*.tmp' -exec rm -rf {} \; -newer ~/Documents",
        ] {
            let verdict = home.verdict(script);
            assert!(
                !matches!(verdict, PathVerdict::Refused(_)),
                "{script:?}: {verdict:?}"
            );
        }
    }

    #[test]
    fn credentials_and_startup_files_always_ask() {
        let home = Home::new();
        for script in [
            "cat ~/.ssh/id_ed25519",
            "cat home/.ssh/id_ed25519",
            "grep -r BEGIN ~",
            "cat ~/.ssh/*",
            "find ~ -name 'id_*' -exec cat {} +",
            "date -f ~/.ssh/id_ed25519",
            "du --files0-from home/.ssh/id_ed25519",
            "xargs -a ~/.ssh/id_ed25519 echo",
            "grep -fhome/.ssh/id_ed25519 notes",
            "find -files0-from ~/.ssh/id_ed25519",
            "grep --file=~/token notes",
            "xargs -a~/token echo",
            "cat '~'/token",
            "cd ~ && grep -r -e BEGIN -e KEY",
            "cd ~ && grep -r -A 1 BEGIN",
            "echo 'run' >> ~/.bashrc",
            "cp unit ~/.config/systemd/user/evil.service",
            "cp conf ~/.config/systemd/user.conf",
            "mv .zshrc ~",
            "echo 'run' >> ~/.bash_login",
            "cat ~/.config/gh/hosts.yml",
            "grep -r token ~/.config/gh",
            "cp app.desktop ~/xdg/autostart/",
            "cp unit ~/units/evil.service",
            "cp unit ~/.local/share/systemd/user/evil.service",
        ] {
            let verdict = home.verdict(script);
            assert!(
                matches!(verdict, PathVerdict::Sensitive(_)),
                "{script:?}: {verdict:?}"
            );
        }
        for script in [
            "cat ~/.bashrc",
            "ls ~/.ssh",
            "grep -r x ~/Documents",
            "cat ~/Documents/notes.txt",
            "cat ~/spill/output.txt",
            "grep --file=~/.ssh/id_ed25519 notes",
            "date -f~/.ssh/id_ed25519",
        ] {
            let verdict = home.verdict(script);
            assert!(
                matches!(verdict, PathVerdict::Ordinary(_)),
                "{script:?}: {verdict:?}"
            );
        }
    }

    #[test]
    fn an_unvetted_command_handed_home_or_a_personal_folder_always_asks() {
        let home = Home::new();
        for script in [
            "find ~ -delete",
            "find ~/Documents -exec rm -rf {} +",
            "shred -u ~/Documents/*",
            "rsync -a --delete empty/ ~/Documents/",
            "chown -R nobody ~",
            "mv -t /tmp ~/Documents",
            "python3 clean.py /",
        ] {
            let verdict = home.verdict(script);
            assert!(
                matches!(verdict, PathVerdict::Sensitive(_)),
                "{script:?}: {verdict:?}"
            );
        }
        for script in [
            "make -C ~/Documents/project",
            "rsync -a ~/Documents/project /tmp/copy",
            "tar czf /tmp/notes.tgz ~/Documents/notes.txt",
            "cargo build",
            "rg TODO .",
        ] {
            let verdict = home.verdict(script);
            assert!(
                matches!(verdict, PathVerdict::Ordinary(Class::Unvetted { .. })),
                "{script:?}: {verdict:?}"
            );
        }
    }

    #[test]
    fn a_read_by_absolute_path_asks_where_the_same_script_read_would() {
        let home = Home::new();
        let guards = home.guards();
        let at = |below: &str| home.dir.path().join(below);
        for sensitive in [
            ".ssh/id_ed25519",
            ".ssh/not-there-yet",
            "work/home/.ssh/id_ed25519",
            "work/home/.config/gh/hosts.yml",
        ] {
            let why = guards.sensitive_read(&at(sensitive));
            assert!(why.is_some(), "{sensitive:?}");
        }
        for ordinary in [
            ".bashrc",
            "Documents/notes.txt",
            "spill/output.txt",
            ".ssh/..",
        ] {
            let why = guards.sensitive_read(&at(ordinary));
            assert_eq!(why, None, "{ordinary:?}");
        }
    }

    #[test]
    fn a_read_of_a_whole_tree_asks_about_credentials_and_owner_only_files_at_any_depth() {
        let home = Home::new();
        let guards = home.guards();
        let at = |below: &str| home.dir.path().join(below);
        symlink(at(".ssh/id_ed25519"), at("Documents/project/key")).expect("symlink");
        for sensitive in ["", "..", ".ssh", ".config", "work", "work/home/.config"] {
            let why = guards.sensitive_tree_read(&at(sensitive));
            assert!(why.is_some(), "{sensitive:?}");
        }
        for ordinary in [
            "Documents",
            "Documents/notes.txt",
            "spill",
            ".cache",
            "repo",
        ] {
            let why = guards.sensitive_tree_read(&at(ordinary));
            assert_eq!(why, None, "{ordinary:?}");
        }
    }

    #[test]
    fn an_owner_only_file_outside_home_asks_when_the_daemon_reads_it() {
        let home = Home::new();
        let runtime = TempDir::new().expect("tempdir");
        let key = runtime.path().join("nested/api-key");
        fs::create_dir(runtime.path().join("nested")).expect("mkdir");
        fs::write(&key, "x").expect("key");
        fs::set_permissions(&key, fs::Permissions::from_mode(0o600)).expect("chmod");
        let guards = home.guards();
        assert!(guards.sensitive_read(&key).is_some());
        assert!(guards.sensitive_tree_read(runtime.path()).is_some());
    }

    #[test]
    fn an_open_file_is_judged_by_itself_once_another_has_its_name() {
        let home = Home::new();
        let guards = home.guards();
        let at = |below: &str| home.dir.path().join("Documents").join(below);
        for (name, mode) in [("held", 0o600), ("decoy", 0o644)] {
            fs::write(at(name), "x").expect(name);
            fs::set_permissions(at(name), fs::Permissions::from_mode(mode)).expect("chmod");
        }
        let held = File::open(at("held")).expect("open");
        let decoy = File::open(at("decoy")).expect("open");
        fs::rename(at("decoy"), at("held")).expect("rename");
        assert!(guards.is_sensitive_file(&held).expect("inspected"));
        assert!(!guards.is_sensitive_file(&decoy).expect("inspected"));
    }

    #[test]
    fn a_script_asks_for_an_owner_only_file_outside_home_where_it_sees_the_hosts() {
        let home = Home::new();
        let drive = TempDir::new().expect("tempdir");
        let key = drive.path().join("key");
        fs::write(&key, "x").expect("key");
        fs::set_permissions(&key, fs::Permissions::from_mode(0o600)).expect("chmod");
        let private = drive.path().to_str().expect("utf-8");
        let host_root = ["--ro-bind", "/", "/"];
        let hidden = [host_root.as_slice(), &["--tmpfs", private]].concat();
        for script in [
            format!("head {}", key.display()),
            format!("grep -r x {private}"),
        ] {
            for (flags, asks) in [(host_root.as_slice(), true), (&hidden, false)] {
                let flags: Vec<&OsStr> = flags.iter().map(OsStr::new).collect();
                let guards = home.guards().seen_through(Mounts::of(&flags));
                let verdict = guards.verdict(analyze(&script, None, None));
                assert_eq!(
                    matches!(verdict, PathVerdict::Sensitive(_)),
                    asks,
                    "{script:?} under {flags:?}: {verdict:?}"
                );
            }
        }
    }

    #[test]
    fn a_tree_read_skips_owner_only_files_in_a_tagged_cache_outside_home_only() {
        let home = Home::new();
        let checkout = TempDir::new().expect("tempdir");
        let guards = home.guards();
        for project in [checkout.path(), &home.dir.path().join("repo")] {
            let debug = project.join("target/debug");
            fs::create_dir_all(&debug).expect("mkdir");
            fs::write(debug.join("lock"), "").expect("lock");
            fs::set_permissions(debug.join("lock"), fs::Permissions::from_mode(0o600))
                .expect("chmod");
        }
        let target = checkout.path().join("target");
        assert!(guards.sensitive_tree_read(checkout.path()).is_some());

        for tagged in [&target, &home.dir.path().join("repo/target")] {
            fs::write(tagged.join(CACHE_TAG_FILE), CACHE_TAG_SIGNATURE).expect("tag");
        }
        for skipped in [checkout.path(), &target, &target.join("debug")] {
            let why = guards.sensitive_tree_read(skipped);
            assert_eq!(why, None, "{skipped:?}");
        }
        assert!(guards.sensitive_read(&target.join("debug/lock")).is_some());
        let in_home = home.dir.path().join("repo");
        assert!(guards.sensitive_tree_read(&in_home).is_some());
    }

    #[test]
    fn a_script_that_reads_a_whole_tree_asks_about_what_its_walk_reaches() {
        let home = Home::new();
        let at = |below: &str| home.dir.path().join(below);
        fs::create_dir_all(at("repo/vendor")).expect("mkdir");
        symlink("../../.ssh", at("repo/vendor/keys")).expect("symlink");
        symlink(at(".config"), at("Documents/project/settings")).expect("symlink");
        symlink(at(".config/gh/hosts.yml"), at("spill/hosts")).expect("symlink");
        symlink("..", at(".cache/pip/up")).expect("symlink");
        symlink(at("Documents/notes.txt"), at(".cache/notes")).expect("symlink");
        for script in [
            "grep -r token ~/.config",
            "cp -r ~/.config /tmp/copy",
            "grep -R BEGIN ~/repo",
            "grep --dereference-recursive BEGIN ~/repo",
            "cd ~/repo && grep -R BEGIN",
            "diff -r ~/repo /tmp/copy",
            "find ~/repo -type l -exec cat {} +",
            "grep -R token ~/Documents",
            "grep -R token ~/spill",
        ] {
            let verdict = home.verdict(script);
            assert!(
                matches!(verdict, PathVerdict::Sensitive(_)),
                "{script:?}: {verdict:?}"
            );
        }
        for script in [
            "grep -r BEGIN ~/repo",
            "grep -r token ~/spill",
            "grep -R x ~/.cache/pip",
        ] {
            let verdict = home.verdict(script);
            assert!(
                matches!(verdict, PathVerdict::Ordinary(Class::ReadOnly)),
                "{script:?}: {verdict:?}"
            );
        }
    }

    #[test]
    fn a_path_known_only_at_run_time_reaches_only_credentials_that_exist() {
        let script = "f=data/stars.dat; tail -5 $f";
        let bare = TempDir::new().expect("tempdir");
        let bare_guards = PathGuards::read(GuardRoots {
            home: Some(bare.path().to_path_buf()),
            cwd: Some(bare.path().to_path_buf()),
            ..GuardRoots::default()
        });
        let verdict = bare_guards.verdict(analyze(script, None, None));
        assert!(matches!(verdict, PathVerdict::Ordinary(_)), "{verdict:?}");
        let verdict = Home::new().verdict(&format!("cd ~ && {script}"));
        assert!(matches!(verdict, PathVerdict::Sensitive(_)), "{verdict:?}");
    }

    #[test]
    fn a_copy_or_move_that_carries_a_symlink_or_hidden_entry_is_unvetted() {
        let home = Home::new();
        for script in [
            "cp -P home link && echo run >> link/.bashrc",
            "mv home link; echo run >> link/.bashrc",
            "cp -a ~/work ~/copy && echo run >> ~/copy/home/.bashrc",
            "cp * ~/Documents/project/",
            "cp -rT ~/repo ~/Documents/project",
        ] {
            let verdict = home.verdict(script);
            assert!(
                matches!(verdict, PathVerdict::Ordinary(Class::Unvetted { .. })),
                "{script:?}: {verdict:?}"
            );
        }
        for script in [
            "cp ~/Documents/notes.txt copy && echo more >> copy",
            "cp -r ~/Documents/project copy && echo x > copy/build/out",
            "echo x > draft.tmp && mv draft.tmp draft",
        ] {
            let verdict = home.verdict(script);
            assert!(
                matches!(verdict, PathVerdict::Ordinary(Class::Edit)),
                "{script:?}: {verdict:?}"
            );
        }
    }
}
