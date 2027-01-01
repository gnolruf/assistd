# Security policy

## Reporting a vulnerability

Report vulnerabilities privately through
[GitHub's private vulnerability reporting](https://github.com/gnolruf/assistd/security/advisories/new).
Do not open a public issue or pull request for them.

In scope is anything that lets the model, an MCP server, a web page, or
another local user do something assistd is meant to stop, for example:

- running a command the permission mode should have asked about
- escaping the bubblewrap sandbox or the write allowlist
- reaching the daemon socket from another user account
- crashing or wedging the daemon from model output or IPC input

Include the version (`assistd --version`), a reproduction, and what an
attacker gains. Fixes are developed in a private fork attached to the advisory and disclosed when
the patched release is out.

## How commands are gated

`bash` scripts pass through layers, each a floor for the next:

- **Classifier.** Sorts a script as read-only, an edit of the literal
  paths it names, or unvetted, using short lists of programs whose
  effects are known. Anything it cannot vet is unvetted. A program the
  user approved with "always allow" counts as vetted for the runs the
  approval covers.
- **Path guards.** Resolve every `bash` and `write` target: destroying `$HOME`, a personal
  folder or a git work tree is refused; touching credentials, owner-only
  files, startup files, shell profiles or `PATH` directories always
  asks, as does a recursive read that reaches an owner-only file at any
  depth or, when it follows symlinks, credentials behind one. Outside
  `$HOME`, a recursive read skips owner-only files in a directory tagged
  as a cache (`CACHEDIR.TAG`), such as cargo's `target`; naming one still
  asks. `cat` and `see`, which read in the daemon rather than the
  sandbox, put each file through the same check before reading it, so
  credentials and owner-only files ask there too, also in `/tmp`, `/run`
  and `/proc`: a script has its own, the daemon sees the host's. `ls` and `cat -b`
  show names, sizes and types without asking, as `ls` in a script does.
- **Permission modes.** Manual asks for every edit and unvetted script;
  Accept-edits also runs edits inside `tools.write.writable_paths`; the
  opt-in Auto puts the rest, plus unapproved app launches and MCP tool
  calls, to the safety judge. Once an agent has read this machine, each of
  its web fetches and each of its calls to an MCP server that reaches the
  network asks, in every mode and whatever was approved for good. Two
  things are let through: what a remote MCP server returned may go back to
  that server unasked, and a web sub-agent handed none of this machine's
  data is asked about once, when the main agent that read some starts it,
  showing its task; it then fetches from approved hosts unasked.
  `web search` queries never ask.
  A new web host always asks, as does a
  launch that hands a file or URL to an app that takes URLs.
- **Safety judge.** A one-shot model verdict in Auto mode; it asks the
  user whenever it is unsure, fails or times out.
- **Sandbox.** Every command runs under bubblewrap, with a read-only
  root, no network unless configured, and assistd's own config, data and
  state, the paths tasks watch and the program directories (those on
  `PATH`, `~/bin`, `~/.local/bin`, any existing `~/*/bin`, and those of the
  configured model server, search and MCP server programs, with the
  directory of every symlink on the way to one) read-only,
  also inside a configured extra bind or overlay. What such a program loads
  from another directory is not covered, nor is a symlink on the way to a
  `PATH` directory. No command reaches the kernel keyring or makes a user
  namespace; an MCP server can make one. Such a bind also keeps
  login startup entries, systemd user configuration and existing shell
  profiles read-only, but a symlink inside it can still be replaced and a
  missing shell profile created.
  A script the classifier sorted as read-only, with no approved program
  in it, also gets `$HOME` and any configured extra bind or overlay
  read-only, and no extra device bind, so one it misread fails instead of
  changing files.
  Without `bwrap` no tools are offered.

## Supported versions

Only the latest release and `main` receive security fixes.
