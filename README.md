<h1 align="center">
  <img src="docs/assets/logo.svg" alt="assistd" width="380">
</h1>

<p align="center">
  <a href="https://github.com/gnolruf/assistd/actions/workflows/ci.yml"><img src="https://github.com/gnolruf/assistd/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/gnolruf/assistd/actions/workflows/codeql.yml"><img src="https://github.com/gnolruf/assistd/actions/workflows/codeql.yml/badge.svg?branch=main" alt="CodeQL"></a>
  <a href="https://github.com/gnolruf/assistd/releases/latest"><img src="https://img.shields.io/github/v/release/gnolruf/assistd" alt="Latest release"></a>
  <a href="https://aur.archlinux.org/packages/assistd"><img src="https://img.shields.io/aur/version/assistd" alt="AUR version"></a>
</p>

A model agent daemon for Linux system management. `assistd` runs and manages an inference server,
exposes a Unix-socket IPC protocol to clients (one-shot CLI, ratatui chat TUI,
window-manager bindings), and integrates with the running compositor for context-aware behavior.

## Features

- **Tools and pipelines.** A single `run` tool exposes shell-shaped
  commands (`cat`, `grep`, `wc`, `head`, `tail`, `sort`, `uniq`, `bash`,
  `see`, `screenshot`, `web`, `wm`, …) the model composes with `|`,
  `&&`, `||`, `;`, plus `~` and glob expansion. `web` both fetches
  pages as readable text and, with a local SearXNG installed, searches
  the web ([web search](docs/web-search.md)). With folders indexed
  (`[documents]`), `search` finds them by meaning and by keyword and
  `docs` reads what it finds: text, HTML, PDFs, office files and e-books. Scanned
  PDF pages are read by an optional OCR model (`[documents.ocr]`) while
  the daemon is drowsy ([document search](docs/documents.md)).
  That one `search` also covers saved memories, the messages of
  earlier sessions and the files and web pages those sessions touched,
  in one ranking ([search](docs/search.md)). Alongside `run`,
  `remember` saves facts.
- **Voice in/out.** Push-to-talk and hands-free
  [wake-word listening](docs/voice/wake-word.md) via Parakeet speech-to-text,
  with the wake phrase found by a keyword spotter and tested in the chat
  TUI's `/wakeword`; spoken responses through a sherpa-onnx voice (Piper or
  Kokoro), streamed sentence by sentence so playback starts before the
  model has finished, and interruptible by talking over them.
- **Vision when the model has it.** `see photo.png` and `screenshot`
  attach images to the next turn whenever the loaded model has a
  vision projector, and an image you mention as `@photo.png` in the chat
  goes with your message; capability is detected at runtime.
- **MCP-compatible.** Connect stdio or remote
  [Model Context Protocol](https://modelcontextprotocol.io) servers
  under `[[mcp.servers]]`, signing OAuth ones in with `assistd mcp login`;
  their tools register into the same registry the LLM sees, namespaced
  as `mcp__<server>__<tool>` (see [MCP servers](docs/mcp.md)).
- **Sub-agents you define.** The model hands large or untrusted work to
  a sub-agent in a disposable sandbox. Beside the built-in kinds, each
  TOML file in `~/.config/assistd/agents/` defines one: when to pick
  it, what it may reach, and its prompt. `@name` in a chat message, or a
  task's Agent row, hands the work to the one you choose
  (see [sub-agents](docs/agents.md)).
- **Coarse presence.** `Active → Drowsy → Sleeping`. On NVIDIA GPUs
  the daemon watches VRAM and drops to `Sleeping` when another process
  (a game, a second model runner) claims the GPU, freeing all of its
  VRAM; with `[sleep] gpu_auto_wake` it wakes once that process exits.
- **Compositor-aware.** Native i3 and Sway backends; active-window
  context can be injected automatically into every turn.
- **Persistent memory.** Sessions, saved memories and tasks are kept
  in SQLite, with branching and undo. A new session is given the
  memories and past sessions nearest its first prompt, and `search`
  finds the rest. The search index and its vectors sit in two files of
  their own that the daemon rebuilds when they are lost
  ([database](docs/database.md)).

### Prerequisites

- Rust toolchain, stable channel (selected by `rust-toolchain.toml`;
  rustup installs it automatically on first build).
- `cmake`, `clang`, `pkg-config` and the ALSA headers (`alsa-lib` /
  `libasound2-dev`) to build.
- `llama-server` from `llama.cpp` on your `$PATH`, build b9688 or newer
  for it to download the model itself. The daemon spawns it as a child
  process.
- `bubblewrap`, `prlimit` and `choom` from `util-linux`, and a systemd
  user session for `systemd-run --user --scope`. Without them the model
  gets no tools.

Optional: `espeak-ng` for TTS with Piper voices, `grim` (Wayland) or `maim` (X11) for
screenshots, and SearXNG's `searxng-run` for web search (`searxng-git`
on the AUR; enable with `[search] enabled = true`, see
[web search](docs/web-search.md)).

On Arch, the `assistd` and `assistd-git` AUR packages install the
binary and a systemd user unit (`systemctl --user enable --now assistd`).

### 1. Build

```sh
cargo build --release
```

The build downloads sherpa-onnx's prebuilt libraries from its GitHub
release; set `SHERPA_ONNX_ARCHIVE_DIR` to a directory holding
`sherpa-onnx-v2.0.1-linux-x64-shared-lib.tar.bz2` to build offline.
`libsherpa-onnx-c-api.so` and `libonnxruntime.so` land beside the binary
in `target/release/`; if you copy `assistd` elsewhere, put them in the
same directory or in `../lib/assistd/` relative to it.

Speech-to-text runs on the CPU (about 80 ms for a short command). GPU
transcription needs a binary built against sherpa-onnx's CUDA libraries:
install `cuda` (13.x) and `cudnn`, extract
`sherpa-onnx-v2.0.1-cuda-13.x-cudnn-9.x-onnxruntime1.28.2-linux-x64-gpu.tar.bz2`
from the sherpa-onnx release somewhere permanent, and point every build at
it. sherpa-onnx's build script reruns whenever `SHERPA_ONNX_LIB_DIR`
changes, so a single build with it set does not stick: a later build
without it quietly switches back to the CPU libraries. Set it once in
`~/.cargo/config.toml`, with an absolute path:

```toml
[env]
SHERPA_ONNX_LIB_DIR = "/home/you/.local/share/sherpa-onnx/cuda/lib"
```

Then set `[voice.transcription] prefer_gpu = true`. Parakeet holds up to
about 2.6 GB of VRAM beside the model for as long as voice input runs,
asleep or not, so check that the model leaves that much free; if it does
not, the model's next allocation fails and llama-server exits with
`CUDA error: out of memory`. A CUDA build also puts
`libonnxruntime_providers_cuda.so` and `libonnxruntime_providers_shared.so`
in `target/release/`; copy them with the binary, as the AUR packages do not.
Builds never remove them, so delete them by hand when going back to the CPU
libraries.

### 2. Configure

```sh
assistd init-config
```

This writes the annotated [sample config](config/config.sample.toml)
to `~/.config/assistd/config.toml`. Every key in it is commented out,
so the built-in defaults apply and keep up with later releases; they
are runnable as-is. Uncomment a key to set it, for example to:

- swap `[model] name` for a different Hugging Face GGUF
  (`owner/repo:quant`),
- change `[model] gpu_layers` if VRAM is tight, or pass extra server
  flags through `[model] custom_args`,
- enable voice (`[voice] enabled = true`) or TTS
  (`[voice.synthesis] enabled = true`),
- index folders for the model to search (`[documents]`, see
  [document search](docs/documents.md)).

`init-config` refuses to overwrite an existing file.

### 3. Run the daemon

```sh
assistd daemon
```

The socket opens at once; the model downloads (when `llama-server` has
not cached it) and loads in the background, and queries wait for it. The
chat window and the tray show how far a download has got. Logs go to stdout at
`info`; set `RUST_LOG` to change that.

### 4. Open the chat TUI

```sh
assistd chat
```

The TUI is a long-lived client onto the running daemon; while no
daemon is listening its status line shows the daemon offline, and it
connects once one starts. Only one chat may be open at a time, since every chat
drives the daemon's single conversation.

Type a prompt such as `what time is it?` and press Enter. The reply
streams in, each tool call is shown as it runs, and a command that
needs confirmation asks first. When the assistant needs decisions from
you, it shows up to four questions, each with options and a last row for
an answer of your own, and sends your answers once you submit them.

`/settings` in the chat, or `assistd settings` on its own, opens the
config in an editable panel, one section at a time, with
its detailed keys behind an "advanced" toggle. A saved change takes
effect when the program that reads the key restarts, and saving names
which: the daemon for most keys, the tray for its notifications,
the chat for its theme (`/settings` applies a theme as it
closes). Saving refuses to replace a file that was edited elsewhere
since the panel opened, and offers to reload or overwrite it.

## Window-manager integration

assistd binds no keys itself. Push-to-talk, presence toggling and the
TUI scratchpad are bindings in your compositor config that run
`assistd` commands. Start with the
[shared setup page](docs/wm/README.md), then the [i3](docs/wm/i3.md)
or [Sway](docs/wm/sway.md) guide.

## CLI surface

A non-exhaustive tour. `assistd --help` is the canonical reference.

| Command                  | What it does                                                  |
|--------------------------|---------------------------------------------------------------|
| `assistd daemon`         | Run the daemon (foreground).                                  |
| `assistd init-config`    | Write the sample config to `~/.config/assistd/config.toml`.   |
| `assistd chat`           | Interactive ratatui TUI.                                      |
| `assistd settings`       | Edit `config.toml` in a terminal panel (also `/settings` in chat). |
| `assistd sleep` / `drowse` / `wake` | Jump to a specific presence state.                 |
| `assistd ptt-start/stop` | Push-to-talk: bind to a key's press and release.              |
| `assistd listen-toggle`  | Toggle [wake-word listening](docs/voice/wake-word.md).        |
| `assistd voice-toggle`   | Toggle TTS playback.                                          |
| `assistd voice-skip`     | Abort the current spoken response.                            |
| `assistd interrupt`      | Stop every running and queued turn, and its speech; [bind it](docs/wm/README.md) if the model may type into your windows. |
| `assistd search …`       | [Search](docs/search.md) past sessions, the files and pages they touched, saved memories and indexed documents at once; `--in` names the kinds. |
| `assistd memory …`       | Inspect or mutate persistent memory; see `memory --help`.     |
| `assistd documents …`    | [Document search](docs/documents.md): show what is indexed (`status`), walk the indexed folders now (`reindex`), or `search` them. |
| `assistd tray`           | System tray icon and desktop notifications.                   |
