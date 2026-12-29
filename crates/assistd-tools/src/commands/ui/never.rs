//! The windows `ui` never reads or acts in, whatever was granted: terminals, windows that
//! hold one, and prompts for one of the user's secrets.

use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use assistd_accessibility::{AccessibilityClient, AccessibilityError, Role, State, Tree};
use assistd_wm::is_terminal_class;

use super::TREE_LIMITS;
use super::lines::{Place, places};
use super::seat::Sent;
use super::windows::WindowRow;
use crate::policy::on_blocking_pool;

/// Lower-case parts of the names of apps that ask the user for a secret.
const SECRET_PROMPT_MARKS: &[&str] = &[
    "polkit",
    "policykit",
    "soteria",
    "pinentry",
    "gcr-prompter",
    "keyring",
    "kwalletd",
    "ksecretd",
    "askpass",
    "kdesu",
    "lxqt-sudo",
    "nm-applet",
];

/// Programs that show any dialog a script asks for, one for a password among them.
const DIALOG_PROGRAMS: [&[u8]; 2] = [b"zenity", b"kdialog"];

/// The device a program opens to run a shell in a terminal it draws.
const PTY_MASTER: &str = "ptmx";

/// Why a window is never read or acted in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NeverTarget {
    Terminal,
    SecretPrompt,
}

impl NeverTarget {
    pub(super) fn of_app(app: &str) -> Option<Self> {
        let lowered = app.to_lowercase();
        if is_terminal_class(app) {
            Some(Self::Terminal)
        } else if SECRET_PROMPT_MARKS
            .iter()
            .any(|mark| lowered.contains(mark))
        {
            Some(Self::SecretPrompt)
        } else {
            None
        }
    }

    /// What the app of `row` is by its name, or else by its process.
    pub(super) async fn of_window(row: &WindowRow) -> Option<Self> {
        if let Some(never) = Self::of_app(&row.app) {
            return Some(never);
        }
        Self::of_running(row.pid).await
    }

    /// What the process `pid` is now, whatever name its app gives.
    pub(super) async fn of_running(pid: Option<u32>) -> Option<Self> {
        let pid = pid?;
        on_blocking_pool(move || Self::of_process(pid)).await
    }

    /// Reads `/proc`, so it blocks. A process of another user tells nothing.
    fn of_process(pid: u32) -> Option<Self> {
        let arguments = fs::read(process_dir(pid).join("cmdline")).unwrap_or_default();
        if asks_for_password(&arguments) {
            Some(Self::SecretPrompt)
        } else if runs_terminal(pid) {
            Some(Self::Terminal)
        } else {
            None
        }
    }

    /// [`Self::Terminal`] when the window whose tree is `tree` has a terminal in it that is
    /// not hidden, as one in a background tab is.
    pub(super) fn of_tree(tree: &Tree) -> Option<Self> {
        let holds_terminal = tree.nodes.iter().zip(places(tree)).any(|(element, place)| {
            let node = &element.node;
            node.role == Role::Terminal
                && (place != Place::Hidden || node.states.contains(State::Focused))
        });
        holds_terminal.then_some(Self::Terminal)
    }

    /// [`Self::Terminal`] when any terminal is in `subtree`, the tree below an element.
    /// Without the window around it nothing tells a hidden terminal from one scrolled out.
    pub(super) fn of_subtree(subtree: &Tree) -> Option<Self> {
        let mut nodes = subtree.nodes.iter();
        nodes
            .any(|element| element.node.role == Role::Terminal)
            .then_some(Self::Terminal)
    }
}

impl fmt::Display for NeverTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Terminal => "a terminal or holds one",
            Self::SecretPrompt => "a prompt for one of the user's secrets",
        })
    }
}

/// Why no key is sent to a window that has the focus.
#[derive(Debug)]
pub(super) enum KeysRefused {
    Never(NeverTarget),
    /// The window holds more than was read, and what has its focus is in the rest.
    FocusUnread,
    Unreadable(AccessibilityError),
}

/// Read the window of `sent` and its process as they are now, and refuse the keys unless no terminal in it can
/// take them.
pub(super) async fn keys_miss_terminals(
    client: &AccessibilityClient,
    sent: Sent<'_>,
) -> Result<(), KeysRefused> {
    let tree = client
        .tree(&sent.window.frame, TREE_LIMITS)
        .await
        .map_err(KeysRefused::Unreadable)?;
    if let Some(never) = NeverTarget::of_tree(&tree) {
        return Err(KeysRefused::Never(never));
    }
    if let Some(never) = NeverTarget::of_running(sent.window.pid).await {
        return Err(KeysRefused::Never(never));
    }
    let is_partial = tree.stopped.is_some() || tree.unreadable > 0;
    if sent.element.is_none() && is_partial && !has_focused_element(&tree) {
        return Err(KeysRefused::FocusUnread);
    }
    Ok(())
}

fn has_focused_element(tree: &Tree) -> bool {
    tree.nodes
        .iter()
        .any(|element| element.node.states.contains(State::Focused))
}

/// Whether `arguments`, a process's command line as `/proc` holds it, is that of a dialog
/// program told to ask for a password.
fn asks_for_password(arguments: &[u8]) -> bool {
    let mut arguments = arguments.split(|byte| *byte == 0);
    let program = arguments
        .next()
        .and_then(|program| Path::new(OsStr::from_bytes(program)).file_name());
    program.is_some_and(|program| DIALOG_PROGRAMS.contains(&program.as_bytes()))
        && arguments.any(is_password_option)
}

/// Whether `argument` is an option such as `--password`, `--newpassword`,
/// `--add-password=Label` or `--hide-text`, which hides what is typed into an entry.
fn is_password_option(argument: &[u8]) -> bool {
    let name = argument.split(|byte| *byte == b'=').next();
    name.is_some_and(|name| {
        name == b"--hide-text" || (name.starts_with(b"-") && name.ends_with(b"password"))
    })
}

/// Whether the process, or one below it that runs the same executable, as the helpers of an
/// Electron app do, holds the master side of a pty. A program started from a terminal holds
/// only the other side.
fn runs_terminal(pid: u32) -> bool {
    holds_pty_master(pid)
        || executable(pid).is_some_and(|executable| a_helper_runs_terminal(pid, &executable))
}

fn a_helper_runs_terminal(pid: u32, program: &Path) -> bool {
    children(pid)
        .into_iter()
        .filter(|child| executable(*child).is_some_and(|running| running == program))
        .any(|child| holds_pty_master(child) || a_helper_runs_terminal(child, program))
}

fn holds_pty_master(pid: u32) -> bool {
    let Ok(open_files) = fs::read_dir(process_dir(pid).join("fd")) else {
        return false;
    };
    open_files
        .flatten()
        .filter_map(|open| fs::read_link(open.path()).ok())
        .any(|file| file.file_name() == Some(OsStr::new(PTY_MASTER)))
}

fn children(pid: u32) -> Vec<u32> {
    let Ok(threads) = fs::read_dir(process_dir(pid).join("task")) else {
        return Vec::new();
    };
    threads
        .flatten()
        .filter_map(|thread| fs::read_to_string(thread.path().join("children")).ok())
        .flat_map(|of_thread| {
            let pids = of_thread.split_whitespace().map(str::parse);
            pids.filter_map(Result::ok).collect::<Vec<u32>>()
        })
        .collect()
}

fn executable(pid: u32) -> Option<PathBuf> {
    fs::read_link(process_dir(pid).join("exe")).ok()
}

fn process_dir(pid: u32) -> PathBuf {
    PathBuf::from(format!("/proc/{pid}"))
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::{BufRead, BufReader};
    use std::process::{Child, Command, Stdio};

    use assistd_accessibility::test_support::node_ref;
    use assistd_accessibility::{Node, Offers, StateSet, TreeNode};

    use super::*;

    #[test]
    fn terminals_and_prompts_for_secrets_are_never_targets() {
        for terminal in [
            "kitty",
            "foot",
            "org.kde.konsole",
            "com.mitchellh.ghostty",
            "assistd-tui",
        ] {
            assert_eq!(
                NeverTarget::of_app(terminal),
                Some(NeverTarget::Terminal),
                "{terminal}"
            );
        }
        for prompt in [
            "polkit-gnome-authentication-agent-1",
            "org.kde.polkit-kde-authentication-agent-1",
            "hyprpolkitagent",
            "lxqt-policykit-agent",
            "Pinentry-gtk-2",
            "org.gnupg.pinentry-qt",
            "gcr-prompter",
            "org.gnome.keyring.SystemPrompter",
            "kwalletd6",
            "org.kde.ksshaskpass",
        ] {
            assert_eq!(
                NeverTarget::of_app(prompt),
                Some(NeverTarget::SecretPrompt),
                "{prompt}"
            );
        }
        for target in ["firefox", "org.gnome.Nautilus", "zenity", ""] {
            assert_eq!(NeverTarget::of_app(target), None, "{target}");
        }
    }

    #[test]
    fn a_dialog_program_is_a_secret_prompt_only_when_told_to_ask_for_a_password() {
        for prompt in [
            "zenity\0--password\0",
            "/usr/bin/zenity\0--forms\0--add-password=Login\0",
            "zenity\0--entry\0--hide-text\0--text=Passphrase\0",
            "kdialog\0--title\0Mount\0--newpassword\0Key\0",
        ] {
            assert!(asks_for_password(prompt.as_bytes()), "{prompt:?}");
        }
        for other in [
            "zenity\0--info\0--text=Change your password\0",
            "zenity\0--entry\0--text\0password\0",
            "firefox\0--password\0",
            "",
        ] {
            assert!(!asks_for_password(other.as_bytes()), "{other:?}");
        }
    }

    /// A shell whose child, a shell too, holds a pty master until its input ends.
    fn shell_over_a_pty_holder() -> Child {
        let mut shell = Command::new("sh")
            .args(["-c", "sh -c 'exec 3<>/dev/ptmx; echo held; read _'; true"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("sh starts");
        let mut told = String::new();
        BufReader::new(shell.stdout.take().expect("a pipe"))
            .read_line(&mut told)
            .expect("the shell answers");
        assert_eq!(told, "held\n");
        shell
    }

    #[test]
    fn a_pty_master_held_by_a_process_or_its_own_helper_is_a_terminal() {
        let this_process = std::process::id();
        let mut shell = shell_over_a_pty_holder();
        assert_eq!(
            NeverTarget::of_process(shell.id()),
            Some(NeverTarget::Terminal),
            "a helper that runs the same executable holds it"
        );
        assert_eq!(
            NeverTarget::of_process(this_process),
            None,
            "another program below it holds one"
        );
        drop(shell.stdin.take());
        shell.wait().expect("the shell ends");

        let _master = File::open("/dev/ptmx").expect("a pty");
        assert_eq!(
            NeverTarget::of_process(this_process),
            Some(NeverTarget::Terminal)
        );
    }

    #[test]
    fn a_terminal_in_a_window_counts_unless_it_is_in_a_background_tab() {
        let window_with = |states: &[State]| {
            let node = |role, states: &[State], path| Node {
                reference: node_ref(":1.7", path),
                role,
                name: String::new(),
                states: states.iter().copied().collect::<StateSet>(),
                actions: Vec::new(),
                offers: Offers::default(),
            };
            let frame = node(Role::Frame, &[State::Showing], "/frame");
            let page = node(Role::DocumentWeb, states, "/page");
            let terminal = node(Role::Terminal, states, "/terminal");
            Tree {
                nodes: [(frame, None), (page, Some(0)), (terminal, Some(1))]
                    .into_iter()
                    .map(|(node, parent)| TreeNode { node, parent })
                    .collect(),
                stopped: None,
                unreadable: 0,
            }
        };

        let shown = window_with(&[State::Showing, State::Visible]);
        let in_background_tab = window_with(&[State::Visible]);

        assert_eq!(NeverTarget::of_tree(&shown), Some(NeverTarget::Terminal));
        assert_eq!(NeverTarget::of_tree(&in_background_tab), None);
        assert_eq!(
            NeverTarget::of_subtree(&in_background_tab),
            Some(NeverTarget::Terminal),
            "one scrolled out looks the same without the window around it"
        );
    }
}
