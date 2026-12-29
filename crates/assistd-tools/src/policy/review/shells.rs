//! Where a shell run by a command finds its script: in an argument, on its stdin or in a file.

use super::paths::is_stdin_path;
use super::program;
use crate::policy::shell::Word;

const SHELLS: &[&str] = &["ash", "bash", "dash", "ksh", "mksh", "sh", "zsh"];

/// Of [`SHELLS`], those whose `-O` takes a value, as `-o` does, wherever it is in a cluster; to
/// zsh `-O` is a flag.
const SHOPT_SHELLS: &[&str] = &["bash", "sh"];

/// Short options that take no value in any of [`SHELLS`] that has them.
const FLAGS: &str = "abefhiklmnprtuvxBCDEHP";

/// Long options whose value is the next word.
const LONG_VALUES: &[&str] = &["--emulate", "--init-file", "--rcfile"];

/// A long option to bash and a cluster holding `c` to the other shells.
const AMBIGUOUS_RCFILE: &str = "-rcfile";

/// Characters an expansion that may produce any text starts with.
const EXPANSION_STARTS: &[char] = &['$', '`', '*', '?', '[', '{'];

/// Where a shell finds the script it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ShellScript<'w> {
    /// This argument is the script.
    Inline(&'w str),
    Stdin,
    File,
    /// Any argument may be the script, or something else supplies it.
    Unlocated,
}

/// What an argument is to a shell still reading options.
enum Argument {
    Operand,
    OptionsEnd,
    Options(Options),
    /// An option not known to mean the same to every shell.
    Unknown,
}

/// The options one argument gives.
#[derive(Default)]
struct Options {
    /// `-c`: the first operand is the script.
    command_string: bool,
    /// `-s`: the script is on stdin, whatever the operands.
    stdin: bool,
    /// How many of the next words are its options' values.
    values: usize,
}

/// Where the shell `command` runs finds its script; `None` when it runs no shell.
pub(super) fn shell_script(command: &[Word]) -> Option<ShellScript<'_>> {
    let (shell, args) = command.split_first()?;
    let shell = program(&shell.text);
    SHELLS
        .contains(&shell.as_str())
        .then(|| locate(&shell, args))
}

fn locate<'w>(shell: &str, args: &'w [Word]) -> ShellScript<'w> {
    let mut command_string = false;
    let mut stdin = false;
    let mut rest = args;
    while let Some((word, after)) = rest.split_first() {
        if may_become_option(word) && (word.splits || !after.is_empty()) {
            return ShellScript::Unlocated;
        }
        match read_argument(shell, &word.text) {
            Argument::Operand => break,
            Argument::OptionsEnd => {
                rest = after;
                break;
            }
            Argument::Unknown => return ShellScript::Unlocated,
            Argument::Options(options) => {
                command_string |= options.command_string;
                stdin |= options.stdin;
                let (values, after_values) = after.split_at(options.values.min(after.len()));
                if values.iter().any(|value| value.splits) {
                    return ShellScript::Unlocated;
                }
                rest = after_values;
            }
        }
    }
    match rest.first() {
        Some(operand) if !stdin && may_vanish(operand) => ShellScript::Unlocated,
        Some(script) if command_string => ShellScript::Inline(&script.text),
        None if command_string => ShellScript::Unlocated,
        Some(file) if !stdin && !is_stdin_path(&file.text) => ShellScript::File,
        _ => ShellScript::Stdin,
    }
}

/// Whether `word` may turn out to be an option, or a different one, at run time.
fn may_become_option(word: &Word) -> bool {
    let text = word.text.as_str();
    (word.dynamic && text.starts_with(['-', '+']))
        || (word.dynamic_name && text.starts_with(EXPANSION_STARTS))
}

/// Whether `word` may expand to no word at all, leaving its place to the next one.
fn may_vanish(word: &Word) -> bool {
    word.splits && word.text.starts_with(EXPANSION_STARTS)
}

fn read_argument(shell: &str, text: &str) -> Argument {
    if matches!(text, "-" | "--") {
        return Argument::OptionsEnd;
    }
    if text == AMBIGUOUS_RCFILE {
        return Argument::Unknown;
    }
    if text.starts_with("--") {
        return Argument::Options(Options {
            values: usize::from(LONG_VALUES.contains(&text)),
            ..Options::default()
        });
    }
    match text.strip_prefix(['-', '+']) {
        Some(cluster) => read_cluster(shell, cluster).map_or(Argument::Unknown, Argument::Options),
        None => Argument::Operand,
    }
}

/// The options in `cluster`; `None` when one is not listed, or follows one that takes a value
/// in a shell outside [`SHOPT_SHELLS`]: those read each value from the next words, and zsh reads
/// it from the rest of this one.
fn read_cluster(shell: &str, cluster: &str) -> Option<Options> {
    let values_follow = SHOPT_SHELLS.contains(&shell);
    let mut options = Options::default();
    for option in cluster.chars() {
        if options.values > 0 && !values_follow {
            return None;
        }
        match option {
            'c' => options.command_string = true,
            's' => options.stdin = true,
            'o' => options.values += 1,
            'O' if values_follow => options.values += 1,
            _ if FLAGS.contains(option) => {}
            _ => return None,
        }
    }
    Some(options)
}
