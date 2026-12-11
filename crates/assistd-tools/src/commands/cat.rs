//! `cat`: print text files or stdin, refusing binary files and asking before sensitive ones.

use std::num::NonZeroUsize;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use assistd_utils::binary::{SNIFF_LEN, sniff_binary};
use assistd_utils::text::human_size;
use async_trait::async_trait;

use crate::chain::OUTPUT_MAX;
use crate::chain::Word;
use crate::command::{Command, CommandError, CommandInput, CommandOutput, Hint, Usage};
use crate::commands::{read_regular_file, read_regular_head, reads_of};
use crate::policy::{ConfirmationGate, FileScope, ReadPolicy, SandboxInfo};
use crate::presentation::{ReadRoom, count_lines};

const NAME: &str = "cat";

const FROM_FLAG: &str = "--from";

const USAGE_HINT: &str = "cat -n FILE, cat -b FILE or cat --from N FILE";

/// `cat [-bn] [--from N] [FILE]...`: concatenate files, or echo stdin if none are
/// given. Binary files are rejected so their bytes stay out of the context,
/// and a sensitive file's content is read only once the user agrees. One file
/// read for the model comes a result's worth at a time.
#[derive(Debug)]
pub struct CatCommand {
    policy: ReadPolicy,
}

impl CatCommand {
    /// A `cat` command that asks `gate` before reading a file `sandbox`'s path guards
    /// call sensitive.
    pub fn new(sandbox: Arc<SandboxInfo>, gate: Arc<dyn ConfirmationGate>) -> Self {
        Self {
            policy: ReadPolicy { sandbox, gate },
        }
    }

    /// Read as `input` asks: one text file a page of `page_room` at a time, and
    /// whole when there is none because another stage reads it.
    async fn read(
        &self,
        input: CommandInput,
        page_room: Option<ReadRoom>,
    ) -> Result<CommandOutput, CommandError> {
        let (flags, files) =
            parse_flags(&input.args).map_err(|what| CommandError::usage(what, USAGE_HINT))?;

        if files.is_empty() {
            let Some(stdin) = input.stdin else {
                return Ok(CommandOutput::usage(self.help()));
            };
            if flags.metadata_only {
                return Ok(CommandOutput::ok(describe(
                    &stdin,
                    stdin.len() as u64,
                    None,
                )));
            }
            return Ok(CommandOutput::ok(number_if(stdin, &flags)));
        }

        if !flags.metadata_only {
            self.policy
                .authorize(&input.turn, NAME, &input.scope, &files)
                .await?;
        }
        if let ([file], false) = (files.as_slice(), flags.metadata_only) {
            return read_one_file(&input.scope, file, &flags, page_room).await;
        }
        let mut out = Vec::new();
        let mut read = Vec::new();
        for path in files {
            let chunk = if flags.metadata_only {
                read_metadata(&input.scope, path).await?
            } else {
                read.push(path.as_str());
                read_text(&input.scope, path).await?
            };
            out.extend_from_slice(&chunk);
            if out.len() > OUTPUT_MAX {
                break;
            }
        }
        let accesses = reads_of(&input.scope, read).await;
        Ok(CommandOutput::ok(number_if(out, &flags)).touching(accesses))
    }
}

#[derive(Default)]
struct Flags {
    metadata_only: bool,
    number_lines: bool,
    from_line: Option<NonZeroUsize>,
}

impl Flags {
    fn first_line(&self) -> usize {
        self.from_line.map_or(1, NonZeroUsize::get)
    }
}

/// The lines of a file one read showed, counted from 1, and how many the file has.
#[derive(Debug, Clone, Copy)]
struct ShownLines {
    first: usize,
    last: usize,
    total: usize,
}

#[async_trait]
impl Command for CatCommand {
    fn name(&self) -> &'static str {
        NAME
    }

    fn summary(&self) -> &'static str {
        "read text files or stdin, a long file a page at a time; binary rejected"
    }

    fn usage(&self) -> Usage {
        Usage::new(
            "[-bn] [--from N] [FILE]...",
            "Concatenate files, or echo stdin if no files given. Binary files \
         are rejected so their raw bytes don't pollute the model's context. \
         Credentials and files in $HOME only their owner may read ask the user \
         first; a refusal exits 126.\n\
         \n\
         One file that is too long for one result is printed a page at a time: \
         a `[note]` on stderr names the lines shown and how many the file has, \
         and gives the `cat --from N` command that prints what follows. Run \
         that command, and the one each later note gives, until a note says \
         the file has ended. In a pipeline the next stage gets the whole file.\n\
         \n\
         Flags:\n  \
           -b        print metadata (mime, size) instead of content (safe for binary files)\n  \
           -n        prefix each output line with its line number, counted from 1\n  \
           --from N  start at line N of the one FILE, counted from 1\n\
         \n\
         Exit 1 when N is past the last line of the file.\n\
         \n\
         For image files, use `see PATH` to attach them as a vision input.\n",
        )
    }

    /// Reading the piped input, or only files written as absolute paths below a
    /// directory the sandbox keeps free of this machine's data, reads none of it.
    fn reads_host(&self, args: &[Word]) -> bool {
        let host_free = &self.policy.sandbox.protected.host_free;
        parse_flags(args).map_or(true, |(_, files)| {
            !files
                .iter()
                .all(|file| written_below(file.as_str(), host_free))
        })
    }

    async fn run(&self, input: CommandInput) -> Result<CommandOutput, CommandError> {
        self.read(input, None).await
    }

    async fn run_paged(
        &self,
        input: CommandInput,
        room: ReadRoom,
    ) -> Result<CommandOutput, CommandError> {
        self.read(input, Some(room)).await
    }
}

/// The text file at `path` from the line `flags` start at: all of it for another
/// stage, else what `page_room` holds, with a note on stderr unless that is the
/// whole file. A line too long for a page is left to the result's own cut.
async fn read_one_file(
    scope: &FileScope,
    path: &Word,
    flags: &Flags,
    page_room: Option<ReadRoom>,
) -> Result<CommandOutput, CommandError> {
    let bytes = read_text(scope, path).await?;
    let accesses = reads_of(scope, [path.as_str()]).await;
    let total = count_lines(&String::from_utf8_lossy(&bytes));
    let first = flags.first_line();
    let rest = from_line(&bytes, first).ok_or_else(|| past_the_end(path, first, total))?;
    let text = number_from(rest.to_vec(), flags, first);
    let Some(room) = page_room else {
        return Ok(CommandOutput::ok(text).touching(accesses));
    };
    let readable = String::from_utf8_lossy(&text);
    let page = room.head_of(&readable);
    let cut_inside_a_line = page.len() < readable.len() && !page.ends_with('\n');
    let shown = ShownLines {
        first,
        last: (first + count_lines(&page)).saturating_sub(1),
        total,
    };
    if cut_inside_a_line || (shown.first == 1 && shown.last == shown.total) {
        return Ok(CommandOutput::ok(text).touching(accesses));
    }
    Ok(CommandOutput {
        stdout: page.into_bytes(),
        stderr: shown_note(path, flags, shown).into_bytes(),
        accesses,
        ..CommandOutput::default()
    })
}

/// `bytes` from its line `first`, counted from 1; `None` when it has no such line,
/// which an empty file's first line is not.
fn from_line(bytes: &[u8], first: usize) -> Option<&[u8]> {
    let Some(newlines_before) = first.checked_sub(2) else {
        return Some(bytes);
    };
    let newline = bytes
        .iter()
        .enumerate()
        .filter(|(_, byte)| **byte == b'\n')
        .map(|(index, _)| index)
        .nth(newlines_before)?;
    Some(&bytes[newline + 1..]).filter(|rest| !rest.is_empty())
}

fn past_the_end(path: &Word, first: usize, total: usize) -> CommandError {
    CommandError::failed(
        format_args!("line {first} is past the end of {path}, which has {total} lines"),
        Hint::Use,
        format_args!("cat {} to read it from the top", quoted(path)),
    )
}

/// The note a paged read of `path` leaves on stderr: the lines `shown` and the
/// command that continues after them.
fn shown_note(path: &Word, flags: &Flags, shown: ShownLines) -> String {
    let ShownLines { first, last, total } = shown;
    if last == total {
        return format!(
            "[note] {NAME}: showed lines {first}-{last} of {total}. That is the end of the file\n"
        );
    }
    let next = last + 1;
    let numbering = if flags.number_lines { "-n " } else { "" };
    format!(
        "[note] {NAME}: showed lines {first}-{last} of {total}; lines {next}-{total} are NOT \
         shown. {}: cat {numbering}{FROM_FLAG} {next} {} for what follows\n",
        Hint::Use,
        quoted(path),
    )
}

/// `path` in double quotes, so one with spaces stays a single argument.
fn quoted(path: &Word) -> String {
    format!("\"{path}\"")
}

async fn read_metadata(scope: &FileScope, path: &Word) -> Result<Vec<u8>, CommandError> {
    let (head, size) = read_regular_head(scope, path.as_str(), SNIFF_LEN as u64)
        .await
        .map_err(|e| CommandError::io(path, &e))?;
    Ok(describe(&head, size, Some(path.as_str())))
}

async fn read_text(scope: &FileScope, path: &Word) -> Result<Vec<u8>, CommandError> {
    let bytes = read_regular_file(scope, path.as_str())
        .await
        .map_err(|e| CommandError::io(path, &e))?;
    let Some(mime) = sniff_binary(&bytes) else {
        return Ok(bytes);
    };
    let size = human_size(bytes.len() as u64);
    Err(if mime.starts_with("image/") {
        CommandError::failed(
            format_args!("binary image file ({size}): {path}"),
            Hint::Use,
            format_args!("see {path}"),
        )
    } else {
        CommandError::failed(
            format_args!("binary {mime} file ({size}): {path}"),
            Hint::Use,
            format_args!("cat -b {path}"),
        )
    })
}

fn number_if(bytes: Vec<u8>, flags: &Flags) -> Vec<u8> {
    number_from(bytes, flags, 1)
}

/// `bytes` with each line prefixed by its number, the first being `first`, when
/// `flags` ask for numbers.
fn number_from(bytes: Vec<u8>, flags: &Flags, first: usize) -> Vec<u8> {
    if !flags.number_lines {
        return bytes;
    }
    let mut out = Vec::with_capacity(bytes.len() + bytes.len() / 16);
    for (index, line) in bytes.split_inclusive(|b| *b == b'\n').enumerate() {
        out.extend_from_slice(format!("{}\t", first + index).as_bytes());
        out.extend_from_slice(line);
    }
    out
}

/// The flags and files of `argv`. `--from` is refused unless there is exactly one
/// file whose text is to be printed.
fn parse_flags(argv: &[Word]) -> Result<(Flags, Vec<&Word>), String> {
    let mut flags = Flags::default();
    let mut files = Vec::with_capacity(argv.len());
    let mut args = argv.iter();
    while let Some(arg) = args.next() {
        if arg.text == FROM_FLAG {
            flags.from_line = Some(parse_from_line(args.next())?);
            continue;
        }
        let Some(letters) = arg.text.strip_prefix('-').filter(|l| !l.is_empty()) else {
            files.push(arg);
            continue;
        };
        for ch in letters.chars() {
            match ch {
                'b' => flags.metadata_only = true,
                'n' => flags.number_lines = true,
                other => return Err(format!("unknown flag '-{other}'")),
            }
        }
    }
    if flags.from_line.is_some() && (files.len() != 1 || flags.metadata_only) {
        return Err(format!("{FROM_FLAG} reads the text of exactly one FILE"));
    }
    Ok((flags, files))
}

fn parse_from_line(value: Option<&Word>) -> Result<NonZeroUsize, String> {
    let raw = value.map_or("", Word::as_str);
    raw.parse()
        .map_err(|_| format!("{FROM_FLAG} takes a line number from 1, got '{raw}'"))
}

/// Whether `file` is, as written, an absolute path below one of `dirs` with no `..` to
/// leave it by.
fn written_below(file: &str, dirs: &[PathBuf]) -> bool {
    let path = Path::new(file);
    !path.components().any(|part| part == Component::ParentDir)
        && dirs.iter().any(|dir| path.starts_with(dir))
}

fn describe(head: &[u8], size: u64, path: Option<&str>) -> Vec<u8> {
    let mime = infer::get(head).map_or_else(
        || {
            if sniff_binary(head).is_some() {
                "application/octet-stream".into()
            } else {
                "text/plain".into()
            }
        },
        |t| t.mime_type().to_string(),
    );
    let prefix = path.map_or_default(|p| format!("{p}: "));
    format!("{prefix}{mime}\n{prefix}{size} bytes\n").into_bytes()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tempfile::{TempDir, tempdir};

    use super::*;
    use crate::TurnContext;
    use crate::Unattended;
    use crate::command::{run_paged_rendered, run_rendered};
    use crate::commands::{
        FILE_READ_MAX, RecordingGate, hold_fifo_open, make_fifo, test_cat, test_sandbox,
    };
    use crate::fixtures::PNG_BYTES;

    async fn run_cat(args: &[&str], stdin: Option<&[u8]>) -> CommandOutput {
        run_cat_as(&test_cat(), args, stdin).await
    }

    async fn run_cat_as(cat: &CatCommand, args: &[&str], stdin: Option<&[u8]>) -> CommandOutput {
        run_rendered(
            cat,
            CommandInput {
                args: args.iter().copied().map(Word::bare).collect(),
                stdin: stdin.map(<[u8]>::to_vec),
                scope: FileScope::Host,
                turn: TurnContext::default(),
            },
        )
        .await
    }

    async fn run_cat_paged(args: &[&str], room: ReadRoom) -> CommandOutput {
        run_paged_rendered(
            &test_cat(),
            CommandInput {
                args: args.iter().copied().map(Word::bare).collect(),
                stdin: None,
                scope: FileScope::Host,
                turn: TurnContext::default(),
            },
            room,
        )
        .await
    }

    fn write_file(dir: &TempDir, name: &str, bytes: &[u8]) -> String {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn only_an_absolute_path_that_stays_below_a_host_free_directory_is_written_below_it() {
        let host_free = [PathBuf::from("/data/relays-host-free")];
        let below = |file: &str| written_below(file, &host_free);

        assert!(below("/data/relays-host-free/s/relay-1.txt"));
        assert!(below("/data/relays-host-free/s/relay-1.out/*.csv"));
        assert!(!below("/data/relays-host-free/../relays/s/relay-1.txt"));
        assert!(!below("/data/relays-host-free-of-mine/notes.txt"));
        assert!(!below("/data/relays/s/relay-1.txt"));
        assert!(!below("relays-host-free/s/relay-1.txt"));
        assert!(!below("~/relays-host-free/s/relay-1.txt"));
    }

    #[tokio::test]
    async fn cat_asks_before_a_credentials_path_and_a_refusal_reads_nothing() {
        let home = std::env::var("HOME").expect("HOME is set");
        let key = format!("{home}/.ssh/assistd-test-key-that-does-not-exist");
        let dir = tempdir().unwrap();
        let ordinary = write_file(&dir, "notes.txt", b"notes\n");
        let gate = RecordingGate::new(false);
        let cat = CatCommand::new(test_sandbox(), gate.clone());

        let read = run_cat_as(&cat, &[&ordinary], None).await;
        assert_eq!(read.stdout, b"notes\n");
        assert!(gate.prompts().is_empty(), "{:?}", gate.prompts());

        let refused = run_cat_as(&cat, &[&ordinary, &key], None).await;
        assert_eq!(refused.exit_code, 126, "{refused:?}");
        assert!(refused.stdout.is_empty(), "{refused:?}");
        let requests = gate.requests();
        let [request] = requests.as_slice() else {
            panic!("expected one prompt: {requests:?}");
        };
        assert_eq!(request.tool, "cat");
        assert_eq!(request.script, format!("cat {ordinary:?} {key:?}"));
        assert_eq!(request.unattended, Unattended::Never);

        let described = run_cat_as(&cat, &["-b", &key], None).await;
        assert_eq!(described.exit_code, 1, "{described:?}");
        assert_eq!(gate.prompts().len(), 1, "metadata alone does not ask");
    }

    #[tokio::test]
    async fn cat_pages_one_long_file_for_the_model_and_says_how_to_continue() {
        let dir = tempdir().unwrap();
        let text: String = (1..=10).map(|i| format!("line {i}\n")).collect();
        let path = write_file(&dir, "long.txt", text.as_bytes());
        let room = ReadRoom {
            bytes: 1024,
            lines: 4,
        };

        let first = run_cat_paged(&[&path], room).await;
        assert_eq!(first.stdout, b"line 1\nline 2\nline 3\nline 4\n");
        assert_eq!(
            String::from_utf8(first.stderr).unwrap(),
            format!(
                "[note] cat: showed lines 1-4 of 10; lines 5-10 are NOT shown. \
                 Use: cat --from 5 \"{path}\" for what follows\n"
            )
        );

        let last = run_cat_paged(&["-n", "--from", "9", &path], room).await;
        assert_eq!(last.stdout, b"9\tline 9\n10\tline 10\n");
        assert_eq!(
            String::from_utf8(last.stderr).unwrap(),
            "[note] cat: showed lines 9-10 of 10. That is the end of the file\n"
        );

        let piped = run_cat(&[&path], None).await;
        assert_eq!(piped.stdout, text.as_bytes());
        assert!(piped.stderr.is_empty(), "{piped:?}");

        let past_the_end = run_cat_paged(&["--from", "11", &path], room).await;
        assert_eq!(past_the_end.exit_code, 1, "{past_the_end:?}");
        let two_files = run_cat_paged(&["--from", "2", &path, &path], room).await;
        assert_eq!(two_files.exit_code, 2, "{two_files:?}");
    }

    #[tokio::test]
    async fn cat_n_numbers_lines_across_files() {
        let dir = tempdir().unwrap();
        let a = write_file(&dir, "a.txt", b"one\ntwo\n");
        let b = write_file(&dir, "b.txt", b"three\n");
        let out = run_cat(&["-n", &a, &b], None).await;
        assert_eq!(out.exit_code, 0);
        assert_eq!(out.stdout, b"1\tone\n2\ttwo\n3\tthree\n");
    }

    #[tokio::test]
    async fn cat_rejects_binary_image_file() {
        let dir = tempdir().unwrap();
        let path = write_file(&dir, "photo.png", PNG_BYTES);
        let out = run_cat(&[&path], None).await;
        assert_eq!(out.exit_code, 1);
        assert!(out.stdout.is_empty(), "must not leak bytes on rejection");
        assert_eq!(
            String::from_utf8_lossy(&out.stderr),
            format!(
                "[error] cat: binary image file ({}B): {path}. Use: see {path}\n",
                PNG_BYTES.len()
            )
        );
    }

    #[tokio::test]
    async fn cat_b_prints_metadata_for_binary() {
        let dir = tempdir().unwrap();
        let path = write_file(&dir, "photo.png", PNG_BYTES);
        let out = run_cat(&["-b", &path], None).await;
        assert_eq!(out.exit_code, 0);
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            format!("{path}: image/png\n{path}: {} bytes\n", PNG_BYTES.len())
        );
    }

    #[tokio::test]
    async fn cat_refuses_a_device_file() {
        let out = run_cat(&["/dev/null"], None).await;
        assert_eq!(out.exit_code, 1);
        assert_eq!(
            String::from_utf8_lossy(&out.stderr),
            "[error] cat: /dev/null: not a regular file (device, pipe, or socket). Check: ls -l /dev/null\n"
        );
    }

    async fn assert_cat_refuses_fifo_promptly(fifo: &str) {
        for args in [vec![fifo], vec!["-b", fifo]] {
            let out = tokio::time::timeout(Duration::from_secs(5), run_cat(&args, None))
                .await
                .unwrap_or_else(|_| panic!("cat {args:?} blocked on a FIFO"));
            assert_eq!(out.exit_code, 1, "{args:?}");
            assert_eq!(
                String::from_utf8_lossy(&out.stderr),
                format!(
                    "[error] cat: {fifo}: not a regular file (device, pipe, or socket). \
                     Check: ls -l {fifo}\n"
                ),
                "{args:?}"
            );
        }
    }

    #[tokio::test]
    async fn cat_refuses_a_fifo_with_no_writer() {
        let dir = tempdir().unwrap();
        let fifo = make_fifo(dir.path());
        assert_cat_refuses_fifo_promptly(&fifo).await;
    }

    #[tokio::test]
    async fn cat_refuses_a_fifo_held_open_by_a_writer() {
        let dir = tempdir().unwrap();
        let fifo = make_fifo(dir.path());
        let _ends = hold_fifo_open(&fifo);
        assert_cat_refuses_fifo_promptly(&fifo).await;
    }

    fn oversized_file() -> (TempDir, String) {
        let dir = tempdir().unwrap();
        let path = dir.path().join("huge.log");
        std::fs::File::create(&path)
            .unwrap()
            .set_len(FILE_READ_MAX + 1)
            .unwrap();
        let path = path.to_string_lossy().into_owned();
        (dir, path)
    }

    #[tokio::test]
    async fn cat_refuses_a_file_over_the_read_limit() {
        let (_dir, path) = oversized_file();
        let out = run_cat(&[&path], None).await;
        assert_eq!(out.exit_code, 1);
        assert!(out.stdout.is_empty());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("read limit"), "{stderr}");
        assert!(stderr.contains(&format!("tail -n 200 {path}")), "{stderr}");
    }

    #[tokio::test]
    async fn cat_stops_reading_files_once_output_passes_output_max() {
        let dir = tempdir().unwrap();
        let half = vec![b'a'; OUTPUT_MAX / 2 + 1];
        let first = write_file(&dir, "first.txt", &half);
        let second = write_file(&dir, "second.txt", &half);
        let never_read = dir.path().join("missing.txt");
        let out = run_cat(&[&first, &second, &never_read.to_string_lossy()], None).await;
        assert_eq!(out.exit_code, 0, "{}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.stdout.len(), 2 * half.len());
    }
}
