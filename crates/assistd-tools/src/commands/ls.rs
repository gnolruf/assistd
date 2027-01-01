//! `ls`: list directories and files as type, size and name rows.

use std::fs::{Metadata, ReadDir};
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use thiserror::Error;

use crate::chain::{EntriesSpent, EntryBudget, Word};
use crate::command::{Command, CommandError, CommandInput, CommandOutput, Hint, Usage};
use crate::policy::{FileScope, on_blocking_pool};

/// `ls [-al] [PATH]...`: list each PATH (default CWD) as sorted
/// `<type>\t<size>\t<name>` rows, without following symlinks.
#[derive(Debug)]
pub struct LsCommand;

#[async_trait]
impl Command for LsCommand {
    fn name(&self) -> &'static str {
        "ls"
    }

    fn summary(&self) -> &'static str {
        "list directories or files (type, size, name); -a for dot-entries"
    }

    fn usage(&self) -> Usage {
        Usage::new(
            "[-al] [PATH]...",
            "List directory entries alphabetically, one per line, formatted as \
         `<type>\\t<size>\\t<name>`. `<type>` is `dir`, `file`, or `symlink`; \
         `<size>` is bytes from the entry's (symlink-preserving) metadata. \
         A PATH that is not a directory prints one row for that path. \
         With several PATHs, non-directory rows come first, then each \
         directory under a `PATH:` header, each group sorted by path. \
         Defaults to the daemon's CWD if PATH is omitted. \
         A directory too large for the call's limit on entries read is an error.\n\
         \n\
         Flags:\n  \
           -a  include dot-entries (hidden by default)\n  \
           -l  long format (already the only format; accepted for familiarity)\n",
        )
    }

    async fn run(&self, input: CommandInput) -> Result<CommandOutput, CommandError> {
        let (show_hidden, paths) =
            parse_flags(&input.args).map_err(|what| CommandError::usage(what, "ls -al PATH"))?;
        let working_dir = [Word::bare(".")];
        let paths = if paths.is_empty() {
            &working_dir
        } else {
            paths
        };
        let [path] = paths else {
            return Ok(list_many(&input, paths, show_hidden).await);
        };
        let (Listing::Directory(rows) | Listing::Single(rows)) =
            list_path(&input, path, show_hidden).await?;
        Ok(CommandOutput::ok(rows.into_bytes()))
    }
}

enum Listing {
    Directory(String),
    Single(String),
}

#[derive(Debug, Error)]
enum ListError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    EntriesSpent(#[from] EntriesSpent),
}

impl ListError {
    fn into_command_error(self, path: &Word) -> CommandError {
        match self {
            Self::Io(error) => CommandError::io(path, &error),
            Self::EntriesSpent(spent) => CommandError::failed(
                format_args!("{path}: listing it reads {spent}"),
                Hint::Try,
                "bash \"ls -U DIR | head\" for some of its names, or a call of its own if this \
                 one read other directories",
            ),
        }
    }
}

/// Whether `-a` is among the leading flag words, and the paths after them.
fn parse_flags(argv: &[Word]) -> Result<(bool, &[Word]), String> {
    let mut show_hidden = false;
    let mut flag_words = 0;
    for arg in argv {
        let Some(flags) = arg.text.strip_prefix('-').filter(|flags| !flags.is_empty()) else {
            break;
        };
        for ch in flags.chars() {
            match ch {
                'a' => show_hidden = true,
                'l' => {}
                other => return Err(format!("unknown flag '-{other}'")),
            }
        }
        flag_words += 1;
    }
    Ok((show_hidden, &argv[flag_words..]))
}

fn kind_and_size(md: &Metadata) -> (&'static str, u64) {
    let file_type = md.file_type();
    let kind = if file_type.is_symlink() {
        "symlink"
    } else if file_type.is_dir() {
        "dir"
    } else {
        "file"
    };
    (kind, md.len())
}

async fn list_many(input: &CommandInput, paths: &[Word], show_hidden: bool) -> CommandOutput {
    let mut out = CommandOutput::ok(Vec::new());
    let mut files = Vec::new();
    let mut directories = Vec::new();
    for path in paths {
        match list_path(input, path, show_hidden).await {
            Ok(Listing::Single(row)) => files.push((path.as_str(), row)),
            Ok(Listing::Directory(rows)) => directories.push((path.as_str(), rows)),
            Err(error) => {
                out.stderr.extend_from_slice(error.line("ls").as_bytes());
                out.exit_code = error.exit;
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(b.0));
    directories.sort_by(|a, b| a.0.cmp(b.0));
    for (_, row) in files {
        out.stdout.extend_from_slice(row.as_bytes());
    }
    for (path, rows) in directories {
        if !out.stdout.is_empty() {
            out.stdout.push(b'\n');
        }
        out.stdout
            .extend_from_slice(format!("{path}:\n{rows}").as_bytes());
    }
    out
}

async fn list_path(
    input: &CommandInput,
    path: &Word,
    show_hidden: bool,
) -> Result<Listing, CommandError> {
    let scope = input.scope.clone();
    let entries = input.entries.clone();
    let target = PathBuf::from(path.as_str());
    on_blocking_pool(move || read_listing(&scope, &entries, &target, show_hidden))
        .await
        .map_err(|error| error.into_command_error(path))
}

fn read_listing(
    scope: &FileScope,
    entries: &EntryBudget,
    path: &Path,
    show_hidden: bool,
) -> Result<Listing, ListError> {
    let reader = match scope.read_dir(path) {
        Ok(reader) => reader,
        Err(e) if e.kind() == ErrorKind::NotADirectory => {
            return Ok(Listing::Single(file_row(scope, path)?));
        }
        Err(e) => return Err(e.into()),
    };
    let mut rows = read_rows(scope, entries, path, reader, show_hidden)?;
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(Listing::Directory(
        rows.into_iter()
            .map(|(name, kind, size)| format!("{kind}\t{size}\t{name}\n"))
            .collect(),
    ))
}

fn file_row(scope: &FileScope, path: &Path) -> io::Result<String> {
    let md = scope.symlink_metadata(path)?;
    let (kind, size) = kind_and_size(&md);
    Ok(format!("{kind}\t{size}\t{}\n", path.display()))
}

/// A row per entry `reader` yields of the directory `dir`, each measured as `scope`
/// resolves it, so that an input mounted there is what is measured.
fn read_rows(
    scope: &FileScope,
    entries: &EntryBudget,
    dir: &Path,
    reader: ReadDir,
    show_hidden: bool,
) -> Result<Vec<(String, &'static str, u64)>, ListError> {
    let mut rows = Vec::new();
    for entry in reader {
        entries.spend_one()?;
        let file_name = entry?.file_name();
        let name = file_name.to_string_lossy().into_owned();
        if !show_hidden && name.starts_with('.') {
            continue;
        }
        let (kind, size) = scope
            .symlink_metadata(&dir.join(&file_name))
            .map_or(("file", 0), |md| kind_and_size(&md));
        rows.push((name, kind, size));
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tempfile::tempdir;

    use super::*;
    use crate::TurnContext;
    use crate::command::run_rendered;
    use crate::policy::ConfinedRoot;

    async fn run_ls(args: &[&str]) -> CommandOutput {
        run_ls_in(FileScope::Host, args).await
    }

    async fn run_ls_in(scope: FileScope, args: &[&str]) -> CommandOutput {
        run_rendered(
            &LsCommand,
            CommandInput {
                args: args.iter().copied().map(Word::bare).collect(),
                stdin: None,
                scope,
                turn: TurnContext::default(),
                entries: EntryBudget::default(),
            },
        )
        .await
    }

    #[tokio::test]
    async fn ls_emits_type_size_name_rows() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("alpha"), b"hi").unwrap();
        std::fs::write(dir.path().join("zebra"), b"longer content here").unwrap();
        std::fs::create_dir(dir.path().join("nested")).unwrap();
        let out = run_ls(&[&dir.path().to_string_lossy()]).await;
        assert_eq!(out.exit_code, 0);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let lines: Vec<&str> = stdout.lines().collect();
        let &[alpha, nested, zebra] = lines.as_slice() else {
            panic!("expected three rows: {stdout}");
        };
        assert_eq!(alpha, "file\t2\talpha");
        assert!(
            nested.starts_with("dir\t") && nested.ends_with("\tnested"),
            "{nested}"
        );
        assert_eq!(zebra, "file\t19\tzebra");
    }

    #[tokio::test]
    async fn ls_hides_dot_entries_until_dash_a() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("visible"), b"x").unwrap();
        std::fs::write(dir.path().join(".hidden"), b"x").unwrap();
        let path = dir.path().to_string_lossy().into_owned();

        let plain = run_ls(&[&path]).await;
        assert_eq!(plain.stdout, b"file\t1\tvisible\n");

        for flags in ["-la"] {
            let all = run_ls(&[flags, &path]).await;
            assert_eq!(all.exit_code, 0, "{flags}");
            assert_eq!(
                String::from_utf8_lossy(&all.stdout),
                "file\t1\t.hidden\nfile\t1\tvisible\n",
                "{flags}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ls_reports_symlink_without_following() {
        let dir = tempdir().unwrap();
        let target = dir.path().join("target.txt");
        std::fs::write(&target, b"hello").unwrap();
        std::os::unix::fs::symlink(&target, dir.path().join("link")).unwrap();
        let out = run_ls(&[&dir.path().to_string_lossy()]).await;
        assert_eq!(out.exit_code, 0);
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            format!(
                "symlink\t{}\tlink\nfile\t5\ttarget.txt\n",
                target.as_os_str().len()
            )
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ls_puts_file_rows_before_directory_listings() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("inner"), b"x").unwrap();
        let other = tempdir().unwrap();
        let file = other.path().join("notes.txt");
        std::fs::write(&file, b"hello").unwrap();
        let dir = dir.path().to_string_lossy().into_owned();
        let file = file.to_string_lossy().into_owned();

        let out = run_ls(&[&dir, &file]).await;
        assert_eq!(out.exit_code, 0, "{out:?}");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            format!("file\t5\t{file}\n\n{dir}:\nfile\t1\tinner\n")
        );
    }

    #[tokio::test]
    async fn ls_measures_a_mounted_input_and_not_its_mount_point() {
        let root = tempdir().unwrap();
        let root = root.path().canonicalize().unwrap();
        let input = root.join("input");
        std::fs::create_dir(root.join("home")).unwrap();
        std::fs::create_dir(&input).unwrap();
        std::fs::write(input.join("notes.txt"), b"").unwrap();
        let host = tempdir().unwrap();
        let notes = host.path().join("notes.txt");
        std::fs::write(&notes, b"hello").unwrap();
        let confined = ConfinedRoot::open(root.clone(), root.join("home")).unwrap();
        let handed = FileScope::Host.open_input(&notes).unwrap();
        confined.mount(input.join("notes.txt"), handed);
        let scope = FileScope::Confined(Arc::new(confined));

        let out = run_ls_in(scope, &[&input.to_string_lossy()]).await;
        assert_eq!(String::from_utf8_lossy(&out.stdout), "file\t5\tnotes.txt\n");
    }

    #[tokio::test]
    async fn ls_keeps_listing_after_a_missing_path() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("present"), b"x").unwrap();
        let dir = dir.path().to_string_lossy().into_owned();

        let out = run_ls(&["/definitely/not/here", &dir]).await;
        assert_eq!(out.exit_code, 1);
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            format!("{dir}:\nfile\t1\tpresent\n")
        );
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("/definitely/not/here"),
            "{out:?}"
        );
    }
}
