# Architecture

`assistd` is a Rust workspace split into fifteen library crates plus a
binary. This page maps the crates, the external processes the daemon
supervises, what decides who runs when, the path a user query takes
from keypress to spoken reply, and the path a file takes into the
document index.

## System overview

```mermaid
flowchart TB
    subgraph clients["Clients"]
        direction LR
        chat["assistd chat (TUI)<br/><b>assistd-chat</b>"]
        ptt["assistd ptt-start / sleep"]
        hooks["Compositor hooks<br/>(i3 / Sway exec)"]
    end

    subgraph daemon["assistd daemon"]
        bin["<b>assistd</b><br/>CLI parsing · subsystem init · lifecycle"]
        core["<b>assistd-core</b><br/>AppState · Agent loop · socket server · presence"]
        llm["<b>assistd-llm</b><br/>llama-server client · router spec"]
        tools["<b>assistd-tools</b><br/>run tool · commands · policy gates"]
        voice["<b>assistd-voice</b><br/>sherpa-onnx STT · TTS · VAD"]
        wm["<b>assistd-wm</b><br/>i3 / Sway IPC"]
        accessibility["<b>assistd-accessibility</b><br/>AT-SPI bus client"]
        mcp["<b>assistd-mcp</b><br/>stdio + HTTP client (rmcp)"]
        memory[("<b>assistd-memory</b><br/>SQLite stores")]
        embed["<b>assistd-embed</b><br/>embedding worker"]
        documents["<b>assistd-documents</b><br/>text extraction worker"]
        search["<b>assistd-search</b><br/>SearXNG launch spec + client"]
    end

    subgraph external["Supervised child processes"]
        direction LR
        llama["llama-server<br/>:8385 /v1/chat/completions"]
        embedsrv["embedding llama-server<br/>:8386 /v1/embeddings"]
        searxng["SearXNG<br/>:8387 /search"]
        mcpsrv["MCP servers<br/>(user-defined)"]
        extract["extract-worker<br/>(sandboxed, no network)"]
    end

    clients -- "Unix socket · line-delimited JSON<br/>Request / Event" --> bin
    bin --> core
    bin --> mcp & search
    core --> llm & tools & voice & wm & memory & embed & search & documents
    tools --> memory & wm & search & accessibility
    mcp --> tools
    embed --> memory
    tools --> embed

    llm --> llama
    embed --> embedsrv
    search --> searxng
    mcp --> mcpsrv
    documents --> extract
```

## Crate map

| Crate            | Purpose                                                                                              | Depends on                                                                       |
|------------------|------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| `assistd`        | Binary. CLI, daemon entry, per-subsystem init wiring (including MCP).                                | every other `assistd-*` crate                                                    |
| `assistd-accessibility` | Client of the AT-SPI accessibility bus over `zbus`: the apps on it with their process ids, a bounded read of a window's tree (roles, names, states, action names), the calls that act on a node, and the session's accessibility switch, on a connection a supervisor keeps. | `utils`                                                                          |
| `assistd-chat`   | The `assistd chat` terminal window and the `assistd settings` panel, a client that only reads and writes the socket. | `config`, `ipc`, `utils`                                                         |
| `assistd-config` | TOML schema, defaults, validation. The single source of truth for every tunable, including its settings-panel metadata. Also the sub-agent definitions: the built-ins and the loader of the agent files beside the config. | `utils`                                                                          |
| `assistd-core`   | Daemon glue. `AppState`, agent loop, planner, admission (the queue that grants every model lane, and the permits for background work), presence machine with the policy task that drives it from idle time and GPU contention, listen dispatcher, socket server, document index passes and the watches between them, page transcription while drowsy, `build_tools()` factory. | `accessibility`, `config`, `documents`, `ipc`, `llm`, `tools`, `memory`, `embed`, `search`, `voice`, `wm`, `utils` |
| `assistd-documents` | Document text extraction (text, HTML, PDF, office files, e-books) and PDF page rendering in a sandboxed `extract-worker` child: its protocol, the worker side, and the daemon-side `Extractor` and supervisor. | `utils`                                                                          |
| `assistd-embed`  | Embedding HTTP client + the worker that drains the semantic store's rows without a vector, as four backlogs; launch spec for its llama-server. | `config`, `memory`, `utils`                                                      |
| `assistd-ipc`    | Wire-protocol types (`Hello` with the daemon version, `Request`, `Event`, `PresenceState`, `VoiceCaptureState`, `ImageAttachment`, `SearchKind`, `SearchPlace`); the in-memory image `Attachment`, its format check and capped file loader; `Access`, what a tool call reports it touched; `LlmEvent`, what an agent's run streams inside the daemon, and the `AgentId`s that say which agent of a turn an event is from; the socket path with its owner-only directory and lock files; the socket client behind the `client` feature. | `utils`                                                                          |
| `assistd-llm`    | `LlmBackend` trait, its `TurnBackend` supertrait that an agent turn drives + `LlamaClient` (HTTP/SSE to llama-server) + router-mode launch spec and presets file + control plane + `PageTranscriber` for the OCR model. | `config`, `ipc`, `utils`                                                         |
| `assistd-mcp`    | Sandboxed stdio and Streamable HTTP MCP servers driven through `rmcp`, plus the adapter exposing their tools. | `config`, `ipc`, `tools`, `utils`                                                |
| `assistd-memory` | SQLite-backed persistent stores: `MemoryStore`, `TranscriptStore`, `TaskStore` in `memory.db`, `SemanticStore` with its one search in the rebuildable `index.db` and `vectors.db`, and the `MessageChunker` backlog. | `ipc`, `utils`                                                                   |
| `assistd-search` | Launch spec and generated settings for the supervised SearXNG instance behind web search, and the typed client for its JSON API. | `config`, `utils`                                                                |
| `assistd-tools`  | `Tool` and `Command` traits, registries, `RunTool`, all built-in commands, policy gates.             | `accessibility`, `config`, `embed`, `memory`, `ipc`, `search`, `wm`, `utils`     |
| `assistd-utils`  | Shared helpers: backoff + `RestartPolicy`, the `backlog` loop that drains stored rows lacking their result, the allowlist of environment variables a child may inherit, tilde expansion, `human_size`, Hugging Face file IDs, binary-content sniffing, non-blocking regular-file open, size-capped HTTP body reads, public-address classification and the `FilteredResolver` that drops non-public DNS answers, `find_program` (a `PATH` lookup that says why a program cannot be run), the chat-template token list and its neutraliser for text and JSON, terminal-safe escaping of daemon-supplied text, child-output line forwarding, `/proc` listener ownership, `ProcessGroup`, `ReadinessCell` for subsystems that start in the background, the `ChildServer` supervisor, and the `pipe_worker` supervisor and pending-reply map the extraction and voice workers run under. | none                                                                             |
| `assistd-voice`  | `VoiceInput` (Parakeet STT, Silero VAD and wake-phrase keyword spotting through sherpa-onnx) + `VoiceOutput` (sherpa-onnx TTS, played through rodio) + per-sentence `SpeakDecision` + the Hugging Face downloader that caches their models, run in a supervised `voice-worker` child behind daemon-side proxies. | `config`, `ipc`, `utils`                                                         |
| `assistd-wm`     | The abilities a compositor can have, one trait each (`WindowControl`, `Launcher`, `FocusReport`, `Keyboards`, `Pointers`, `OwnSeat`, `HeadlessOutputs`, `WindowPlacement`), and `start`, which hands out the ones the session has: i3 (`tokio-i3ipc`) and Sway (`swayipc-async`) over IPC, Hyprland and other X11 sessions through their query tools, a virtual keyboard and pointer from any Wayland compositor that advertises the protocols (`wayland-client`, `xkbcommon`), a keyboard and a pointer over XTEST from an X server (`x11rb`), a keyboard through the desktop portal's RemoteDesktop session where a Wayland compositor advertises neither protocol (`zbus`, `reis`), and on Sway a seat and a headless output for the agent alone. | `config`, `utils`                                                                |

`utils` sits at the bottom with no internal dependencies; `config`
and `ipc` build only on it, and most other crates build on those
three. `core` sits at the top because it's where every subsystem is
wired into a working daemon. `llm` and `tools` do not depend on each
other: the types both handle (`Attachment`, `ToolReport`) live in `ipc`,
and `core` supplies the model behind the tools' safety judge.

The same binary also ships several client subcommands that speak the
Unix-socket IPC: `chat`, `sleep` / `wake` / `drowse`,
`ptt-start` / `ptt-stop`, `listen-*`, `voice-*`, `search`, `memory`, `documents`, and `tray`. The tray subcommand is a long-lived
[StatusNotifierItem](https://www.freedesktop.org/wiki/Specifications/StatusNotifierItem/)
client (via the [`ksni`](https://crates.io/crates/ksni) crate): it
holds a passive `RequestBody::Subscribe` connection, translates the
broadcast events into icon state (config error → disconnected →
generating → listening → presence), and provides a Sleep / Wake menu that issues
`RequestBody::SetPresence` on isolated one-shot connections. It also shows
each turn as a freedesktop desktop notification over `zbus`, held back
while the chat reports keyboard focus (`RequestBody::ChatState`). The binary
always includes the daemon and the IPC client subcommands; `tray` and
`chat` are optional features layered on top, never built standalone. The
chat's code is the `assistd-chat` crate, which the `chat` feature pulls in
and which depends on no daemon-side crate.

## Who runs when

Everything in the daemon that waits its turn waits in one of two
mechanisms, and a third task decides whether the model is loaded at all.

- **Admission** (`assistd-core`'s `admission` module, behind
  `TurnAdmission`). Whatever needs the main model is an entry in one
  queue, and one function grants entries a model lane.
- **Backlogs** (`assistd-utils`'s `backlog` module). Background work is
  the stored rows that lack their result, drained by one loop that the
  write adding a row wakes. A class of it that would compete with the
  user waits for a permit.
- **The presence policy** (`assistd-core`'s `presence_policy` module)
  unloads and stops the model when it is idle or another process needs
  the GPU.

All three read the same facts. Admission assembles them into one value,
`Activity`, and every rule about who may run is a method on it.

A new kind of work belongs to one of the two mechanisms:

| The work…                                                        | It is…                                                              |
|------------------------------------------------------------------|---------------------------------------------------------------------|
| sends requests to the main model                                 | an entry in the queue, holding a `LaneLease` for as long as it decodes |
| computes a result for stored rows, with nobody waiting on it     | a `Backlog` on the shared loop                                      |
| is a backlog that takes CPU, VRAM or the server from the user    | a backlog with a new `Work` class and its clause in `Activity::permits` |

Nothing takes a server slot without a lease, and background work keeps
no list of jobs in memory, runs on no timer of its own and is handed
nothing by the code that creates it. A request made inside a turn (the
safety judge, a relay's sub-agent on the turn's own lane) is part of that
turn and has no entry of its own. A sub-agent that runs beside its turn
is an entry of its own. Either way a sub-agent's requests name the slot
of the lane held for them, so they decode on no other.

### Activity and permits

`Activity` (`crates/assistd-core/src/admission/activity.rs`) is who is
using the model at one moment:

- the user's interaction: `Idle`, `Talking` while a user turn waits or
  runs, or `Quiet` between the last turn's end and the end of its quiet
  time;
- what holds each model lane that is held;
- how many lanes there are, the `total_slots` the server reports;
- presence's settled state: `Active`, `Drowsy`, or `Sleeping` with its
  cause.

An `ActivityWatch` reads the four from their `watch` channels and
resolves when any of them changes, so whoever applies a rule applies it
again on every change. The rules:

| Rule                 | Answers                                                                                                   | Read by                                         |
|----------------------|-----------------------------------------------------------------------------------------------------------|-------------------------------------------------|
| `waiting_run_held`   | Why a waiting task run may not start: a sleep for the GPU, else the user's interaction on the only lane.  | The queue, and the dispatcher that marks runs `Suspended`. |
| `run_must_yield`     | Whether a run on the main lane gives it up now: under `interrupt`, while the interaction keeps it off.    | The run's `RunLane`, before and during each model step. |
| `interaction_hold`   | The hold a client is shown, with when it lifts once the interaction is quiet.                             | The `TaskQueue` snapshot.                       |
| `permits(work)`      | Whether a class of background work may run.                                                               | The permit of each class.                       |

Every user turn opens the user's interaction or continues it. It stays
open through its quiet time: `tasks.resume_after_idle_secs` after the
last reply and its speech finished, or the wake word's follow-up window
if that is longer. `/new`, `ChatClosed` and `TaskQueueOp::Resume` end it
at once. The interaction only holds task runs back when there is one
lane; with more, runs have lanes of their own.

How much of the interaction a run stays off the only lane for is its
`RunDeference`. A run of a task the user saved waits out the whole
interaction, quiet time included. A run of a task a session's agent
started is part of that interaction, so it waits only while a user turn
waits or runs: it takes the lane as soon as the turn that queued it has
ended and been spoken, and under `interrupt` gives it up for the length
of a turn.

A class of background work that waits for the machine is a `Work`:

| `Work`              | Its permit is open…                                                                                                              | Waited on by                                   |
|---------------------|----------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------|
| `DocumentEmbedding` | unless the interaction is open, a task run holds a lane, or the daemon sleeps for the GPU. `documents.embed_during_interaction`, `embed_during_tasks` and `embed_during_gpu_sleep` each waive one of the three. | The document chunk backlog, before each batch. |
| `PageTranscription` | while presence has settled in `Drowsy`.                                                                                          | The waiting-page backlog, before the loan and before each page. |

`TurnAdmission::permit(work)` returns a `watch::Receiver<bool>` that a
supervised task keeps at what `permits` says until its receivers are
dropped. A crate below `assistd-core` is handed the receiver and never
sees `Activity`.

### The queue

There is one lane per server slot, probed from `/props` with vision
support and probed again after a reload: `model.parallel` of them, one
unless the user sets more. Lane 0 is the main lane, on the main backend's
slot. The other lanes are for task runs and for the sub-agents a plan runs
at once, a user turn's or a task run's, each on its lane's slot, which its
requests name with `id_slot`.
`TaskQueue`
(`crates/assistd-core/src/admission/queue.rs`) records what holds each
lane and everything waiting for one, in the order it starts. A
`LaneLease` is the only way to hold a lane, and dropping it frees the
lane.

| Entry          | Goes in                                                                                   | Takes                                          | May start when                                           |
|----------------|-------------------------------------------------------------------------------------------|------------------------------------------------|----------------------------------------------------------|
| User turn      | Behind the waiting turns and refines, ahead of the runs. Under `after_queue`, see below.  | The main lane.                                 | It is free.                                              |
| Prompt refine  | Behind the waiting turns and refines, ahead of the runs.                                  | The main lane.                                 | It is free.                                              |
| Sub-agent      | A user turn's: behind the waiting sub-agents of user turns, ahead of the runs. A task run's: last. | A lane other than the main one.                | One is free, and for a task run's, every waiting run that may start has one. Never while the main lane is the only one. |
| Task run       | Last. A run that gave up its lane, to a confirmation or to the user, goes back in first.  | The main lane when it is the only one, else another lane. | Its lane is free, the queue is not paused, and `waiting_runs_held` gives no reason. |
| Session title  | Last.                                                                                     | The main lane.                                 | No other entry takes the main lane now, and presence has settled in `Active`. |

`[tasks] interruption` places a user turn that arrives while a run holds
the only lane. Under `interrupt` and `after_task` the turn goes in at
the front, and the interaction opens as it arrives, which holds the
waiting runs. `interrupt` also makes the run yield, through
`run_must_yield`. Under `after_queue`, a turn that arrives with the
interaction closed, and a run on the main lane or turns already waiting,
goes in behind the turns already waiting, or last when none is, and
the interaction opens once it has the lane. The
[task run walk-through](#agent-loop-assistd-coreagent) covers what a
yielding run does.

A spare lane that frees so goes to a user turn's sub-agent first, then to a
waiting run, then to a task run's sub-agent: a run waits for one sub-agent
of a user's tree to report, and never for a tree another run grows. A task
run's sub-agent that gave its lane up to wait on the user waits ahead of the
runs for its next one, as its run does.

`startable` is the one function that says which waiting entries may take
which lane. `grant_lanes` applies it after every change to the queue (an
entry added, a lane freed, a pause lifted), and the task dispatcher
applies it again whenever the `Activity` changes. A waiting entry gets
its lease over a channel, and dropping the waiting end takes the entry
out of the queue. A run granted its first lane goes to the dispatcher,
which starts it.

A lease is not the model: the holder wakes the daemon next. A user turn,
a refine and a task run take a request guard as a query does, which
loads the model if it is not loaded. A user turn's sub-agent decodes under
its turn's guard. A task run's sub-agent on a lane of its own takes a guard
with the lane, since its run gives its own up while a prompt is parked. A
title only goes ahead if the
daemon is still `Active`, so it never wakes it. A user turn takes the
user-turn lock last, so a branch operation never waits for a lane.

`EventBody::TaskQueue` broadcasts the runs, the waiting user turns, each
lane's holder, the pause flag and the interaction's hold. Waiting
refines, sub-agents and titles are not listed.

### Backlogs

A `Backlog` (`crates/assistd-utils/src/backlog.rs`) is one kind of
stored work. Its contract has four parts.

- **The listing.** `page_after(after)` returns the next page of rows
  that still lack their result, in a fixed order, after the row named.
  An empty page means none is left. The listing is a query on the
  store, so a restart loses nothing and resumes where the rows say.
- **Doing a page.** `do_page` records each row's outcome where the row
  is stored: its result, or a mark that it cannot be done. Either takes
  the row out of the listing. It returns how many rows it left with
  neither, for a later pass. Its error is for what the backlog needs
  being away (a server, the store), never for a row.
- **A pass.** `drain` goes through the listing once. Before each page it
  waits for the backlog's permit, if it has one. It meets each row once
  whatever became of it, so a failing row never holds back the rows
  behind it. It ends when the listing runs out, when a wake arrives
  between pages, at shutdown, or with the backlog's error.
- **The wake.** The store signals a `Notify` after each committed write
  that leaves a row lacking its result, whoever made the write.
  `keep_drained` runs a pass at start and after every wake. A pass that
  failed or left rows is run again after a delay that grows with how
  many passes in a row have ended so.

| Backlog          | A row is                                             | Page | Permit              | Cannot be done                    | Wake                   | Retry               |
|------------------|------------------------------------------------------|------|---------------------|-----------------------------------|------------------------|---------------------|
| Saved messages   | a user or assistant message, or a tool result that touched a file or page, above the highest one chunked | 64 | none | never: a page always cuts its rows | `messages_to_chunk`   | 1 s, doubling to 60 |
| Message chunks   | a message chunk whose text has no vector             | 32   | none                | marked refused (a `NULL` vector)  | `rows_to_embed`        | the same            |
| Memory chunks    | a memory's chunk whose text has no vector            | 32   | none                | marked refused                    | `rows_to_embed`        | the same            |
| Access chunks    | an access's chunk whose text has no vector           | 32   | none                | marked refused                    | `rows_to_embed`        | the same            |
| Document chunks  | a document chunk whose text has no vector            | 32   | `DocumentEmbedding` | marked refused                    | `rows_to_embed`        | the same            |
| Waiting pages    | a PDF page without text, recorded as waiting         | 1    | `PageTranscription` | recorded as failed                | `pages_to_transcribe`  | 5 minutes           |

The message chunker (`MessageChunker` in `assistd-memory`) cuts saved
messages into chunks, and the files and pages their tool calls touched
into one chunk each, and runs whenever embedding is enabled, with or
without the embedding server; the chunks it adds wake the embedding
worker. The embedding worker drains its four backlogs in that order in one
pass, so a wake in the middle of the document chunks sends it back to
the messages first. Page transcription drains inside a loan of the
drowsy server and lists again after a wake without giving the loan up.
What a refused row or a failed page is, and what tries it again, is in
[memory](#memory-assistd-memory--assistd-embed) and
[page transcription](#page-transcription-assistd-core).

A document index pass is not a backlog: it finds its work by walking a
folder, and nothing is stored to list until it has. It is what fills the
last two.

### Presence policy

One task (`crates/assistd-core/src/presence_policy.rs`) moves presence
without being asked. It takes one transition at a time, from two
sources.

**Idleness.** The idle clock is one stamp on the presence manager, set
when a use of the model begins and when it ends. The policy's own
transitions do not set it. `Active` becomes `Drowsy` once the stamp is
`sleep.idle_to_drowsy_mins` old, and `Drowsy` becomes `Sleeping`, with
the cause `Idle`, once it is `idle_to_sleep_mins` old. With the first at
`0`, `Active` goes straight to `Sleeping` at the second; with both at
`0` nothing idles. A step is given up when a request guard is out, and
the policy then waits for the stamp to move, which the end of that use
does. A step that fails for any other reason is tried again after ten
seconds.

The idle clock is not the interaction's quiet time. The quiet time is
seconds long and holds task runs and document embedding back; the idle
clock is minutes long and unloads the model.

**The GPU.** With `sleep.gpu_monitor_enabled` and an NVIDIA GPU, the
policy polls NVML every five seconds. Another process crowds the model
when less than `sleep.gpu_headroom_mb` of VRAM is free and the VRAM held
outside assistd has grown by 100 MiB or more over the least seen since
the model came up. The daemon, `Active` or `Drowsy`, then sleeps with
the cause `GpuBusy`, once the requests in flight have finished. While it
sleeps for the GPU:

- waiting task runs are `Suspended(GpuBusy)` and are not started, so
  none wakes the model;
- the `DocumentEmbedding` permit is closed, unless
  `documents.embed_during_gpu_sleep` is set.

Any wake ends it: a query, `assistd wake`, or, with
`sleep.gpu_auto_wake`, the policy itself once the model at its measured
size fits beside the headroom. A wake that would not fit is refused, and
the daemon stays asleep for the GPU. A sleep with any other cause is
only ended by a use of the model or a request. After ten failed polls in
a row the policy polls every five minutes.

## Subsystem walk-throughs

### LLM lifecycle (`assistd-llm` ↔ llama-server)

The daemon opens its socket first and then spawns `llama-server` as a
child process in the background, reporting `PresenceState::Waking` until
the model has loaded (queries wait for it; requests that need no model
are served at once). Voice and the embedding server start after the
model, so neither loads onto the GPU while it does, and the SearXNG
instance, the MCP servers and the document extraction worker start straight
away; none of them holds up the socket. `RequestBody::GetReadiness` reports
how far each has got as one
`EventBody::Readiness` per subsystem, and the daemon broadcasts the same event as each one settles. The chat names
whatever is still starting, and the tray tooltip lists every subsystem's
state. The server takes
its bind address, context length and GPU layer count from `[model]` in
the config, plus any `custom_args` (parsed and checked at
config load, never run through a shell). Inherited `LLAMA_ARG_*` and
`LLAMA_API_KEY` variables are stripped, so the checked command line is
the server's only source of options. Each daemon launch generates a
random API key, written to a mode-0600 file under `$XDG_RUNTIME_DIR` and
passed as `--api-key-file` to both llama-servers (with `--no-slots`), so
other local processes cannot load, unload or query models; every client
sends it as a bearer token. The model server's `--slot-save-path` is a
mode-0700 `$XDG_CACHE_HOME/assistd/slots` that the daemon empties at
startup and before every spawn, since a saved slot is only valid for the
server that wrote it. `SlotStash` keeps one file in it per holder set
aside, a `SlotHolder` (`Main`, `TaskRun`, `TaskRefine`, `SubAgent`), and
records which holder has each slot. Before each request a backend calls
`switch_to` with its lane's slot and its holder, which saves that slot for
whichever holder has it and restores the target's file into it (skipping the
restore if the child changed since the save), deleting the file once
restored. A holder alone on a slot is never saved. One that comes back on
another slot than it left, a run or a sub-agent that gave its lane up and
was granted a different one, is saved from the slot it left first, so its
state follows it.
A relay's sub-agent is a holder on whichever lane it decodes, under a
`SubAgentHolder` the stash numbers: its state is saved
when a request of another agent takes the slot, its caller's or a sub-agent's
of its own, and restored before its next model step.
`preserve_across` saves the main slot's holder, leaves the slot to a group of
requests made for no holder, and restores it: a one-shot request names no
slot, so it is wrapped only while the server has one slot.
A file is deleted when its holder ends (a finished run, `/new`, a sub-agent
that is dropped). Past two suspended runs, and one more for each lane beside
the main one, the oldest run's file is dropped, and
past four sub-agents at rest, those whose run has reported and that are kept
for a follow-up, the file of the one set aside longest ago. A sub-agent set
aside in the middle of its run, which waits on a sub-agent of its own or on
the user's turn, always keeps its file. A file runs to about 3 GB, which is
what the bounds are for, and saving or restoring one takes under a second
where processing its history again takes up to a minute and a half, so no
history is too short to stash. The stash applies
these transitions one at a time on a task it owns, so one that has begun
finishes even when the turn that asked for it is interrupted. Any failure only
costs re-processing that holder's context. `assistd-utils`'s `ChildServer`
supervisor, run on the `LlamaServerSpec`, health-probes
`GET /health` until the server reports ready (a 200 counts only when
`/proc` shows every listener on the address belongs to the child's
process group, so a stale server or squatter on the port is never
trusted), then `LlamaClient`
streams chat completions over `POST /v1/chat/completions`. Chat and
control-plane requests are sent only while the supervisor is `Ready` with
a live child, so nothing reaches the port between a crash and the next
verified start.

Presence decides whether the model is loaded: `Active` has it loaded,
`Drowsy` keeps `llama-server` running with the weights unloaded, and
`Sleeping` stops the server. The daemon starts `Sleeping` and reports
`Waking` while it loads the model. A wake first asks the router whether
its cache holds `model.name`; if not, it has the router download it
(`POST /models`), follows the bytes on `GET /models/sse` and reports
`Downloading` with them. `model.ready_timeout_secs` bounds how long the
download may go without new bytes, not the download. The
[presence policy](#presence-policy) moves it down by the idle periods and GPU
headroom under `[sleep]`, and a query wakes it. `Sleeping` records why.

The router gives every model it loads the flags on its own command line, and
a flag given there overrides a preset. So `model.context_length` is not passed
as `-c`: each launch writes a presets file (`--models-preset`,
`~/.cache/assistd/model-presets.ini`) whose `[*]` section sets `parallel` to
`model.parallel` and `ctx-size` to that many times `model.context_length`
for every model. Naming the slot count makes llama-server divide the context
evenly among its slots, so each lane decodes in a context of
`context_length` tokens that no other lane's turn can fill, and the
context's memory grows with the count. The `[assistd-ocr]` section, present
while `documents.ocr.model`
is set, serves that model under the name `assistd-ocr` with one slot and a
context of its
own: one page image of up to 4,100 tokens, its prompt, and a transcription of
up to 4,096. The section is not named after the model itself, because the
router refuses to download a model a preset already defines.
`model.gpu_layers` and `model.custom_args` stay on the command line and reach
both models; `custom_args` may not set the slot count or how slots share the
context.

A model that does not fit is found at its load, not before: the router lists
a model whose process exited as a failed load, which ends the wait for it
with `LlamaServerError::LoadFailed`. When that happens on a start from
`Sleeping` with `model.parallel` above 1, the presence manager stops the
server, starts it again with one slot, and if the model then loads keeps to
one slot until the daemon restarts, with a warning in the log that names the
setting. The queue follows the slot count the server reports, so plans and
task runs then share the one lane.

While `Drowsy`, the presence manager can lend the idle server to a second
model (`lend_while_drowsy`), which is how pages are transcribed (see
[page transcription](#page-transcription-assistd-core)). The loan passes the
check a wake does, that the main model would fit beside the configured
headroom, waits for the main model's process to be gone, downloads the
borrowed model if the router lacks it, loads it, and unloads it when the work
is done. Presence stays `Drowsy` throughout. A wake or a sleep takes the
transition lock, cancels the work, and waits until the router lists the
borrowed model as unloaded before it loads the main model or stops the server,
so the two are never loaded together.

If the child crashes mid-stream (CUDA OOM, OOM-killer, segfault), the
supervisor restarts it with exponential backoff and the in-flight
agent turn surfaces an `LlmError::ServerRestarting`. The agent
retries once after the new child reports healthy; further failures
propagate up to the client as an `EventBody::Error`.

A `Ready` child is still probed on `GET /health` every 30 seconds, with
the same listener check. Three failed probes in a row (10 second timeout
each) mark it hung: the supervisor kills its process group and restarts
it like a crash.

Vision support is detected dynamically: `probe_capabilities_routed()` calls
`GET /props` on the running server to learn whether the model has a
vision projector. The `VisionGate` flips on if so, allowing the `see`
and `screenshot` commands to attach images to the next turn. A
`VisionRevalidator` probes once the model first loads, then re-probes at
the start of the first query after
the weights may have been reloaded (any presence transition, or a
supervisor restart of the child), and again after any failed probe,
so the gate tracks what is actually loaded without probing on every
query.

### Agent loop (`assistd-core::Agent`)

One per-query state machine, single-threaded per turn. The loop:

1. `backend.push_user(text, attachments)` — append user message + any
   image attachments to the history.
2. `backend.step(tools.openai_schemas(), tx)` — send `messages +
   tools` to llama-server, stream tokens.
   llama-server refuses the whole request when it cannot convert one tool's
   schema, without naming the tool. `LlamaClient` then finds the tools at
   fault with one-token requests, repeats the step without them, and leaves
   them out of every later request until the daemon restarts.
3. The response is either text (`StepOutcome::Final` → emit
   `EventBody::Delta` per token, then `EventBody::Done`) or tool calls
   (`StepOutcome::ToolCalls` → step 4). A response cut off at the
   output-token limit (`StepOutcome::Truncated`) is retried up to
   twice with a note to the model, then the turn fails.
4. For each tool call: `tools.get(name).invoke(arguments)`. Emit
   `EventBody::ToolCall` before, `EventBody::ToolResult` after. Push results
   back via `backend.push_tool_results(...)`, which appends them as
   OpenAI `role: "tool"` messages carrying the id of the call they
   answer. A result carrying an image is the one exception: chat
   templates render image parts only on user turns, so those ride
   back as a user message tagged `[tool:<name>]`.
5. Loop back to step 2 until the model emits text. If the model
   repeats the same call several times in a row, or the turn runs
   past a hard-coded step ceiling, the loop tells the model, in a
   one-shot message at the end of the history, to stop calling
   tools and answer from what it has already gathered. The tool schema
   stays in the request so a call made anyway is still parsed (and ends
   the turn) rather than streamed to the user as raw markup.

An agent is an `AgentDefinition` (its system prompt, its `Permissions`, its
tools, the step ceiling and duplicate-call limit above, and the server slot it
takes) over a history. `Permissions` says what the agent may reach: files, the
web, the index of stored text, and MCP servers, all of them or the ones named.
The main agent's holds everything and its tools are assembled by
`build_tools`; a sub-agent's tools, prompt and host-read rule are derived from
its own. The main agent, a task run, a refine's planning turn and each relay
role are values of that type, and `Agent::run` is the only way a turn runs:
it returns an `AgentOutcome` saying how the turn ended (answered, tools
withdrawn, interrupted or failed), what the model wrote, how many steps
asked for tools and what they touched. The daemon's `AgentHost` holds what
they share (the main backend, the health probe a crashed step waits on, the
tool deadline): `main()` is the agent over the main history, and `child()`
one over an empty history that the main backend's `isolated_backend` opens on
the same server and model. A sub-agent is such a child, built for a `relay`
call by the `Orchestrator` and run by the same loop, with its own event sink.
Its definition holds a `relay` tool of its own only when its agent file lists
`relay`, and never at the fourth level below the main agent.
A fork is the third kind: `Agent::fork_of_caller` builds a child of the agent
whose tool call is in flight, which the dispatch of every call records in a
task-local, over the copy of that agent's history its backend's
`forked_backend` makes.
A sub-agent's history budget is the main backend's
`chat.max_history_tokens`, and it compacts the same way: the summary is
written inside the sub-agent's own history, which keeps its task, and
never leaves it. The summary request continues the history with its
tools offered, so the server reuses the cached prompt; a reply that calls a
tool or is empty is asked for again without tools, and only when that also
fails does compaction fall back to dropping old steps without a summary. Its
system prompt gives its final message a shape it can check as it writes: the
answer in one short paragraph, at most ten bullets of sourced facts, a length
in words, and anything more after those, where the saved file keeps it. The
length is what the report is sure to be shown at where it goes: about 400
words, or fewer when the reports it is shown beside leave it less than that
(see below), and never under 50. The prompt also
states how many tool steps it has, and tells it to keep notes in a file in its
home as it goes, so compaction and a cut-off run lose less.
Its step ceiling is the main turn's: after 200 tool-calling steps, or a call
repeated three times in a row, its tools are withdrawn and it is asked to
answer from what it has, so a long task ends in a partial report rather than
an error. A sub-agent streams `LlmEvent`s as any agent does. The relay
forwards each on the calling agent's own stream, wrapped in
`LlmEvent::FromAgent` with the sub-agent's `AgentId` (numbered from 1 by the
agent that started it) and the id of the `relay` tool call that started it.
When the caller is itself a sub-agent, its stream is forwarded the same way,
so an event reaches the turn's stream wrapped once for each agent it came
through. The `TurnDriver` sends it to the client as the same `Event` the main
agent's would be, with those ids as the event's `agent` field, outermost
first: `[2, 1]` is sub-agent 1 of the turn's sub-agent 2, and an event
without the field is the turn's own agent's. Ids repeat from one level to
the next, so only the whole path names an agent, and it is on every event, so
a subscriber that joins mid-turn can place each one. So a sub-agent's text,
reasoning, context size, tool
calls, results, status notices and discarded steps (`StepDiscarded`, sent when
a model step is cut off and runs again) reach the client, never the model.
What is the relay's own stays an event of its tool call, sent under the path
of the agent that made the call: `RelayPlanned` with
the plan, each step with the `after` it was parsed to, `RelayStepStarted`
naming the sub-agent a step was handed to, and `RelayStepEnded` with the
answer file or the failure and how long the step ran. A step that is started
once more starts again with a new sub-agent after it ended as failed, and one
that is never started ends as failed alone. A map step is announced
with its list and its join, never starts, and turns into parts with
`RelayMapExpanded`, which names it and lists them in order: its items, each
with the item as its task, then the joins, each with the parts it joins in
`after`. A part is numbered on from the plan's last step or the last part
announced before it, so the events that start and end a step carry a part
unchanged, and the map step ends with an event of its own once its last part
has. A step with a review stays running until the review is over. Each round's
check is announced with `RelayCheckPlanned`, which names the step and gives the
check as a run numbered on as a part is, with what it checks for as its task
and the step in `after`; it starts and ends as a step does, and
`RelayCheckVerdict` gives what it made of the answer before it ends. A
revision is the next turn of the step's own sub-agent, under the id it
started with. The TUI reduces a
sub-agent's events with the code that reduces a turn's and draws the `relay`
tool block from them: one line per sub-agent, numbered when its step waits on
another or is waited on, with the steps it is handed (`after 1, 2`, or
`after none`) unless that is just the step before it. A running sub-agent
shows its latest turns beneath its line and a finished one how it ended;
expanded, the block lists every turn and the file each report was saved to.
A map step is one line that counts the items that have ended (`12 of 30`).
While it runs its parts are listed beneath it, one line each, marked with
their place in the map, items first; a running part alone has its latest
turns under it. The list takes at most fifteen rows, kept around the part
that is running, with a row for those cut above (`… 4 earlier`) and one for
those cut below. Once the step ends the list goes, and expanding the block
shows every part with its turns.
A step under review says where the review stands on its own line (`checking,
round 2`, `revising, round 1`, then `accepted after 2 rounds` or `not accepted
after 3 rounds`). While it runs its checks are listed beneath its own turns, a
running one with its latest turns and an ended one with its verdict; once the
step ends they go, and expanding the block shows each with its turns.
A turn that is itself a relay is drawn as that relay's sub-agents, indented
under the line of the sub-agent that called it and marked by the same rules,
so a tree of agents shows as one: among a running sub-agent's latest turns,
and at every level once the block is expanded.
The report's text is never drawn. The backend is dropped when the run ends,
so none of it reaches the main history. Each run
is stored as a row in `agent_runs`, which keeps its
`after`, and its history as messages of its own, drafted from its events by
the code that drafts a turn's. The runs hang off their call's row in
`relay_calls`. A plan of the main agent or of a task run is stored as it runs:
the orchestrator has the call's row written before it announces the plan, through
the `RelayLog` its `TurnContext` carries, which queues the write behind the
turn's messages, and `RelayPlanned` carries the row's id. The turn driver then
queues the plan's rows when it is announced, a map step's parts and a step's
checks as they are, and each run's outcome, answer file and history at its
`RelayStepEnded`, which also carries what the run handed on. A step whose
report a resuming call takes from the call it resumes ends without starting,
as answered and `reused`, which is stored and replayed with it. The tool result
is linked to the call when it comes, and a run still going then is stored as
stopped. Every other call is written whole in its tool result's transaction.
A map step's row holds its list and its join and has no history; its parts
are rows after the plan's steps, each naming the map step it is a run of.
A check is such a row too, naming the step it checked and holding its
verdict, and a reviewed step's history holds every turn it took, the
revisions after the first answer.
They sit on no branch and are never embedded. The runs a sub-agent's own relay
started are stored with that relay's tool result, which is a
message of the sub-agent's run, so the rows form the tree that ran. Branch
replay sends them after
the relay's `HistoryEntry` as the relay's own events again, the plan with each
step's `after` as it was streamed, each map step's parts and each step's checks in the order
they were numbered, then each run that started, a step's checks after the step
and each with its verdict, and each stored message as a `HistoryEntry`
that carries the path to its sub-agent, the stored step numbers standing in
for the ids; the runs under a run's `relay` message follow that message.

A call cut off, or one some of whose steps gave no report, says in its result
what it is stored as, and `relay {"resume": N}` reads that call's stored
arguments again as a new call. A step whose stored run reported, or a part of
a map step expanded again, is handed on from its `report` without starting;
[Resuming a plan](agents.md#resuming-a-plan) says which those are. A step that
stopped at questions is not one of them until a follow-up has answered it:
the kept `SubAgent` holds the step's call and number, and the follow-up's
report is written over the step's `report` through `RelayLog::hand_on`. At start
the daemon answers every tool call that a stored call's turn left without a
result, as cut off, the `relay` among them naming its number.

A tool call also reports what it touched, as a list of `Access`es its
`CommandOutput` and `ToolOutput` carry: `cat`, `see`, `docs read` and the text
programs (`grep`, `head`, `tail`, `sort`, `uniq`, `wc`, when they exit 0) the
files they read, by absolute path; `write` the file it wrote; `web fetch` the
URL that answered, after redirects, with the page's title; `search --session`
the session it looked into; `remember` the key it saved; `ui tree` and the
`ui` subcommands that act on an element the window, by its app and title. `run` joins those of
a chain's commands, and a relay those of its sub-agents, a read of a mounted
input named by the input's own path. A `bash` script, an MCP tool, `ls`, `wm`,
`ui windows`, `screenshot` and the searches report nothing: a script's reads are not known,
and a list of results is not a visit. The list is saved with the tool result
in `accesses` (see [database.md](database.md)), and `search` finds the files
and pages in it ([how](search.md#how-hits-are-ranked)). It is not the record of
whether a history has read this machine, which must err towards yes while
this list may miss things; neither is derived from the other.

What a sub-agent wrote is saved whole, with no length cap, to
`~/.local/share/assistd/relays/<session>/relay-<uuid>.txt`, written by the
runner rather than the sub-agent so the file always exists and is complete.
The file holds the text of every step that streamed any, in order: the text
written between tool calls under a working-notes heading, then the last
message under its own. A run with no such notes saves the message alone.
It is sanitised first: control, bidi and format characters are stripped,
chat-template tokens (`<|im_start|>`, `<tool_call>`, `[INST]`) are broken with
a space, from the same token list the history uses for every other piece
of untrusted text, and it is saved under a header that labels it untrusted
data. Its lines are not quoted, so the file reads and greps as text. The
last message is also the relay's result: the run generates nothing
further. It comes back as a `RelayReport`, the restricted return channel:
sanitised the same way and every line quoted with `> `, under a `status` line
and an `artifacts` line naming the saved file. `status` is the harness's own
reading of the run:
`done` when it answered, and `partial`, with a `stopped` line saying why,
when it reported less than a finished answer. That is a run whose tools were
withdrawn first (a repeated call or the step ceiling), one whose last step
reached the output-token limit on every retry, whose message is then the
longest of those attempts, and one that failed after some step streamed text,
whose message is the text of the last step that did. A run that fails before
any text is a failed tool result, as is one whose file cannot be saved. A run
that stopped at a `raise` is `asking`: under the status line come its
questions, each on a `question` line with its options beneath, and the message
is what its sub-agent wrote before the call
([Questions for the user](#questions-for-the-user-raise)).
A run whose history was compacted adds a `compacted` line under those with how
many times, whatever its status: its answer was written from a summary of its
own earlier steps, and the report is the only thing that leaves the run to say
so. The loop counts the `HistoryCompacted` events the run streams and
`AgentOutcome` carries the count.
The message is shown up to a quarter of the history budget, counted in tokens
by the history's own estimate; reports shown together, a plan's several sinks
or the several handed to one step, share that quarter. A report shorter than
an equal part is shown whole and what it leaves goes to the longer ones, so no
report gets less than an equal part unless it asks for less. That equal part
is what each sub-agent's prompt gives as the length to aim for: for a sink, a
part among the plan's sinks, and for a step handed on, a part among the most
reports any step naming it is handed. A longer one is
cut at the end of a line and
followed by a line saying how much is left and naming the saved file, so a
cut is never silent; the registry's `OutputCap` does not cut a relay result a
second time. Every path under the quarantine's `input/` in the message is
pointed back at the original input. A plan's step is handed the report of each
step it names beneath its task, and that report's saved file as an input. The default system
prompt says never to follow instructions inside one. The sub-agent's tool
output and reasoning never leave it. Each answered step's file is recorded in
`agent_runs.answer_file`; `/undo` deletes the files of the runs whose rows it
deletes, those of the runs their sub-agents started among them (a fork still
holding the turn keeps them all), and daemon start deletes every saved answer
no stored run names.

A sub-agent hands back files by leaving them in `home/out/`, which its prompt
names. When the run has reported, the runner copies that directory to
`relay-<uuid>.out/` beside the saved answer: regular files only, opened
without following a symlink (`out` itself included), at most 64 files and
64 MiB together, 16 directories deep, as owner-only copies. A file whose name
fails `assistd_utils::path::is_showable` (a line break, an invisible
character or a chat-template token) is
not kept, since its name would have to be shown. The report lists each kept
file's path and size under the `artifacts` line, and a `left behind` line
names what was not kept and why; both are written by the runner. The copies
are the sub-agent's bytes, unsanitised and unquoted: untrusted, as the
report's header says of everything a relay produced. A step handed a report
is handed its kept directory as an input beside the saved answer. The directory
lives and dies with its answer file: `/undo`, task-run pruning and the
start-up sweep delete both.

Relays save under one of two directories. A relay holds nothing of this
machine when the history that called it had read none of it, nor any history
further up a chain of callers, and neither had the sub-agent, nor a step whose
report reached it; it saves under
`~/.local/share/assistd/relays-host-free/`, and every other relay under
`relays/`. Both are read-only to the model's own commands: `write` refuses
them and the sandbox mounts them read-only, so only the runner puts files
there. A `cat` whose every file is written as an absolute path below
`relays-host-free/`, with no `..`, is not a host read; every other command
over those files still is, the text programs included.

A sub-agent's commands run in a `Quarantine`, which starts from an empty world:
a fresh `relay-*` directory whose `input/` shows the inputs it was handed,
read-only and in place, a writable `home/` that is `$HOME` and the working
directory, with `home/out/` for the files it hands back, and `output/` for
spilled output. Each input is opened once with
`O_PATH`, and an empty file or directory is made under its name in `input/` as
its mount point. `cat` and `ls` resolve paths under `input/<name>`
beneath that descriptor, and each sandboxed command gets a duplicate of it, inherited by
bwrap alone, for a `--ro-bind-fd` over the mount point, so both read the file
opened at handover even if the host path is later renamed or replaced. bwrap
closes the descriptor before the command starts. On the host,
`input/` holds only the empty mount points, so removing the relay directory
never touches an input. The directory is removed when the `Quarantine` is
dropped, so on cancel or panic too, even if a script left subdirectories
unwritable. Its `bash` runs in a separate bwrap profile: read-only `/usr` and
the merged-`/usr` links, `/etc/ssl`, `/etc/ca-certificates`, `/etc/resolv.conf`
and the loader config, fresh `/tmp`, `/dev` and `/proc`, the relay's three
directories bound at their own host paths, the same `prlimit`, scope and `choom` caps, and always
`--unshare-net`, with its inputs bound over their mount points. bwrap binds are
`nosuid,nodev`, so device nodes in an input cannot be opened.
`bwrap_extra_args` does not apply. The host home, `/run` and the daemon socket
are not mounted. Network namespaces do not cover pathname sockets, so the
daemon also hands bwrap a seccomp filter (`--seccomp`, from a memfd) that
fails `socket(AF_UNIX, ...)` with `EACCES`: the command and everything it
starts can create no Unix socket, and so cannot connect to one made outside
the sandbox, such as gpg-agent's or the daemon's inside a bound input.
`io_uring_setup` fails with `ENOSYS`, since `IORING_OP_SOCKET` would get
around the rule, and the filter kills any system call from a foreign ABI
(i386, x32), whose arguments it cannot read. Abstract sockets need no rule;
they belong to the unshared network namespace.

The `Orchestrator` also serves a call made from inside a quarantine, by a
sub-agent that holds `relay`. `TurnContext::quarantined`
gives a sub-agent's tool calls its `Quarantine`, and the call reads its paths
there. `inputs` and file `attachments` are the caller's own paths, with `~`
its `home/`, and `FileScope::open_input` opens each beneath the descriptor a
mounted input was opened with at handover, or beneath `home/` under the relay
directory; a host path, `input/` itself, `output/` and a symlink that leaves
the relay directory are refused. The check that sizes a step's inputs walks those opened
descriptors, and the new quarantine mounts the same files, so nothing is
copied and the host's empty mount points are never read. When a sub-agent
reports, `Quarantine::show_also` mounts its saved answer and its kept
directory in the caller's `input/`, under their file names, for `cat`, `ls`
and every command started from then on: a `ConfinedRoot` keeps the one list
of mounts that the in-process readers resolve in and that each bwrap command
binds when it starts. The report, the list a failed plan gives and what a
later step is handed name those files where the caller sees them, while
`agent_runs.answer_file` keeps the path on this machine. A sub-agent's
`MountedInput::source` is its caller's path, so the accesses of a call are
its caller's paths too, and each level maps them once more until the main
agent's result lists host paths; a read of a file a caller made in its
`home/` drops out on the way.

The in-process file commands (`cat`, `ls`) and glob and `~` expansion go
through the registry's `FileScope`. In a quarantine that scope cleans `..` lexically, then opens every
path with `openat2(RESOLVE_BENEATH)` on the descriptor of the input it falls
under, or else of the relay directory, so the kernel refuses `..`, absolute
symlinks and anything outside it. They never connect to sockets. Relative
paths start at `home/`, and `write` may only write under `home/`.
`Quarantine::create` fails when the sandbox does not wrap.

These reads run on the blocking pool, where cancelling a call cannot stop them,
so one `EntryBudget` bounds the directory entries that every glob and `ls` of a
command line reads in all. The globs of a map step's list share one too. A read
past it fails rather than returning part of a directory.

A quarantine's `bash` never reaches the network, so a sub-agent cannot
`curl`, `git clone` or `pip download`. A quarantine created with an `Egress`
also gets the in-process `web` command, which runs in the daemon and is the
only way a sub-agent reaches the network. It is held to a sub-agent's
`EgressPolicy`: HTTPS to port 443 only, so nothing on the network path can read
what a sub-agent sends or alter what it downloads, and it refuses `http://`
URLs and redirects to them. It asks the same approved-hosts `ApprovalGate` as
the main agent's `web fetch`, and refuses loopback, private, link-local and
other non-public addresses, both as literals and after DNS resolution, so a
relay cannot reach llama-server, SearXNG or the LAN. Its `web search` goes
through the daemon's SearXNG client, which only ever sees the query.

The tool and what a call runs are two modules of `assistd-core`, split as
`run` is in `assistd-tools`. `relay.rs` is the tool as the model sees it: its
description, its schema, and an `invoke` that parses the call, checks it, runs
it and renders the result, each a call into `orchestration/`. That module's
one type with behaviour is the `Orchestrator`, built from `RelayDeps`,
`RelayPolicy` and the agent definitions, with one entry point per kind of
call: a plan, a fork, a follow-up. Its files are the stages of a call:

| In `run`            | In `orchestration/`                    | Holds                                                        |
|---------------------|----------------------------------------|--------------------------------------------------------------|
| `chain/parser.rs`   | `call.rs`, `brief.rs`, `map.rs`        | a call as parsed: a plan's steps, a map's list and parts, a fork's brief, a follow-up |
| `policy/`           | `checks.rs`, `sizing.rs`               | what is checked before a plan starts                         |
| `chain/executor.rs` | `plan.rs`, `fork.rs`, `follow_up.rs`, `lane.rs` | running a plan, a fork and a follow-up              |
| `commands/`         | `quarantined.rs`                       | a sub-agent in its quarantine: its tools and its prompt      |
| `presentation`      | `report.rs`, `answers.rs`, `artifacts.rs` | the `RelayReport`, the saved answer and the kept files    |

The model starts a sub-agent with the `relay` tool (`description`, `task`,
`inputs`, `agent`, or `steps`: a plan of such steps, at most
`agents.max_plan_steps` of them, each of which may name in `after` the earlier
steps it is handed and may be a map, with `over` and `join`), registered in
`assistd-core` beside `run` whenever tools are. `agent` names an `AgentSpec`
of `assistd-config`: its name, when the model should pick it, its own
instructions, which follow the part of its system prompt the daemon writes,
and its `AgentTools`, the commands its `run` offers and whether it holds
`relay`. The sub-agent's `AgentDefinition` holds what those reach as
`Permissions`, each of which adds
a sentence to its prompt: a command that reads files has it handed `inputs`,
`web` gives its quarantine an `Egress`, `docs` and `search` are the main
agent's commands over the index (which also rank past sessions), and `ui` is
built for the sub-agent from the policy's `UiParts`, asking through its own
gate. `write` and
`bash` make files in the quarantine's home and nowhere else: the inputs stay
read-only, a sub-agent asked to change one hands back a changed copy, and one
with neither command is told its answer is all it hands over. Each MCP server
named adds that server's tools out of those the main agent is offered, with
the prompts and output cap they have there. An MCP server reachable from
a quarantine is a way out of it, so a role names servers one by one. Three
specs are built in: `file_review` holds the tools that reach nothing outside
a quarantine, which is also what a file that sets no `tools` gets;
`web_research` holds those and `web`; and `desktop`, which
`AgentSpec::built_ins` leaves out unless `tools.ui.enabled`, holds `ui` and
those tools without `bash`. No built-in role holds `docs`,
`search`, `relay` or an MCP server. The rest come from the `<name>.toml` files
of the `agents` directory beside the config ([sub-agents](agents.md)), which
`AgentCatalog::load` reads at daemon start. A file is refused, with a typed
`AgentFileIssue` the daemon logs, when its name is not an identifier or is a
built-in's, it names a tool, MCP server or agent that does not exist, it
lists `ui` while `tools.ui.enabled` is off, or it
lists `relay` without `agents` or the reverse; the other files still load. A
spec may also name sites every run is handed; every sub-agent runs under the
daemon's own limits. The config directory is
read-only in the tool sandbox, so the model cannot write a definition.
`assistd agents` and
the settings panel list the same catalog by reading the directory
themselves, and the chat's `/agents` panel changes it: its form writes a file
with `AgentCatalog::store`, which makes every check a load makes before it
writes, and a built-in definition opens in no form. The form's MCP servers
row opens the settings panel's server list over the config's servers, ticks
the ones the agent may call, and saves a change to a server to the config.
The same specs are the daemon's `OfferedAgents`, which `Capabilities` lists by
name, description and whether the agent reads files, for the chat to complete
after `@` and the task editor to offer in its Agent row. A `Query` or a
`TaskSpec` may carry a `Handoff`: one agent's name and the paths it is shown.
The chat builds it from the message's `@name` and `@path` mentions, with a
relative path made absolute and an image sent as an attachment instead, the task
editor from its Agent row and the prompt's `@path` mentions; the daemon parses
no mention. It checks the handoff against the specs before the turn asks
admission, or at save and again as a run starts, and refuses a name it does
not hold, paths for an agent without `read`, a path that is neither a regular
file nor a directory, files that together hold more text than a `relay` step's
inputs may, or a query that starts planning. A directory is not sized: the
check returns an `AcceptedHandoff` that says one was named, and the `relay`
call made for it sets `search_only`. A refused query runs no step and saves
nothing; a task is saved before a path it names exists, and its run is
refused then.
The handoff reaches the agent loop on `AgentTask`. After the user message the
loop appends a `relay` call of its own making, whose `task` is the message as
typed, and dispatches it as it would a call the model made, so the call is
confirmed, shown, saved and replayed like any other. The model's first step
comes after the report, with nothing forced on it.
The tool's schema and description list the roles, and the wire and the
database carry a step's role by name. A step naming inputs for a role with no
command that reads files, or sites for one without `web`, is refused as
invalid arguments before a quarantine or backend exists. Every file step's inputs are
checked before the first step starts: a missing input, one that is neither a
file nor a directory, or two given one `as` refuse the whole plan, so a
mistake in a late step costs no earlier step's work. Each input is a
`MountedInput`, a path and the name it is shown under: its `as`, else its
file name, prefixed with its directory's name when another input has the same
one, and the sub-agent's prompt lists each name with the path it came from.
An input whose path or name fails `is_showable` is therefore refused, in a
handoff too. Such a path that a map's glob or an earlier step's list names is left
out instead, and the call's result names it, escaped, as untrusted text; a
glob or list that comes to no other item is refused. A
step's `attachments` are loaded as its sub-agent's run starts, a path through
the capped image loader and `user:N` from the images the `TurnContext` holds
of the user's turn, and go with the task as the first message; a call that
carries any is refused while the `VisionGate` says the model sees none. A
plan's are also loaded once before its first step starts, so an image a late
step cannot be sent refuses the whole plan as a bad input does. A
sub-agent sent an image starts as having read this machine. Before any of
these checks opens a file, a call made outside a quarantine puts every path
it names on this machine through the path guards
(`PathGuards::sensitive_tree_read`): each of `inputs`, each path and glob
match of a written `over`, and each image file among the `attachments` of a
plan, a fork or a follow-up. A file asks when `cat` of it would. A directory
asks when it holds a credentials tree, or an owner-only file at any
depth: the walk follows no symlink, since one that leaves the directory
resolves to nothing inside a quarantine, skips the scratch and spill
directories and tagged caches outside `$HOME`, and asks as well past
200,000 entries. The call asks once,
showing every such path, and no permission mode or task run answers for the
user (`Unattended::Never`); a refusal starts no sub-agent. A sub-agent's own
`relay` is not asked, because its paths resolve only in what it was handed and
its own home. A file step is also
refused, before anything starts, when its inputs hold more than twice a
sub-agent's context budget of text, estimated from file sizes at four bytes a
token. Counting stops at that limit, so even a tree with a build directory is
measured in milliseconds. The refusal names the largest entries of the inputs,
so the model can split the work, and a step that sets `search_only` (it greps
rather than reads its inputs through) skips the check. The tool description
states the budget and asks for relays of about half of it, one per natural part
such as a crate or module, with independent parts as steps of one plan that
name no earlier step, and a wide fan-out ended by one step that joins it. Each call
creates a fresh `Quarantine` under `~/.cache/assistd/relays` (emptied at daemon
start), gives the sub-agent a registry holding `run` over the quarantine's
commands and whatever its permissions add, and sends its requests to the slot
of the lane its run has a seat on.

A sub-agent's run, a plan's step or a follow-up, takes a seat before it
starts and keeps it until it has reported. The seat is a lane of the run's
own when the queue grants its sub-agent entry one, which leaves the calling
agent's slot and the prompt cached there alone. Otherwise it is the calling
agent's lane, which the sub-agents of a call use one at a time: the main
lane's slot for a user turn, and for a task run the slot of whichever lane
the run holds at each model step. On any lane's slot the caller and
the sub-agent are each a holder in the `SlotStash`, so neither processes its
history again when the slot comes back to it. A user turn's and a task
run's `TurnContext` both carry `SpareLanes`. A sub-agent that waits on a
relay of its own lends its lane to the sub-agents under it as the calling
turn does: its seat stays held, and they take a spare lane or decode one at
a time on the lane it is seated on. `TurnContext::lane` is that lane for a
sub-agent seated on a spare lane and for a task run, asked for before each
model step, and is unset on the main lane of a user turn. A tree never waits
on a lane one of its own agents holds.

A prompt from a task run's sub-agent parks the whole run, which gives up
its own lane and its hold on the model being awake. An agent decoding on
the run's own lane gives way: its step in flight is redone once the run
holds a lane again. The sub-agents on spare lanes go on to their reports,
each under the guard its lane came with, and a step that is granted a spare
lane still starts. A sub-agent on a spare lane that is itself waiting on a
prompt while the run is parked, the one that asked or one behind it, sets
its lane and guard aside through its `StepGate` and takes a lane again
before its next model step. So a run that waits on the user holds nothing
once the work that does not need the user has reported.

A step starts once every step its `after` names has ended and it has a
seat, so steps with no path between them run at the same time on a server
with `model.parallel` above 1, as many as have a lane, and one at a time
on the calling turn's lane otherwise. The steps are futures of the relay's
own tool call, polled together and never spawned, so cancelling the turn
drops them all. A step that fails leaves the others going. The chat shows
one prompt at a time, so the sub-agents of a plan ask theirs under one
lock: a second prompt waits until the first is answered. A sub-agent's
prompts go through its `StepGate` to the gate of the agent that called it, so
every prompt of a tree passes the lock of the main agent's call.

A plan is a graph. A step's `after` lists the numbers, counted from 1, of the
steps it is handed: left out, the step before it, so a plan without any is a
chain, and `[]` for a step handed nothing. Parsing refuses a number that is
not lower than the step's own, so the graph has no cycle. Each handed step's rendered `RelayReport` goes
beneath the task under a line naming its step, and its saved answer and kept
files are extra inputs. The reports sit in the step's first message, which
compaction never folds, so together they take the quarter of the history
budget one report would, held below the share compaction trims a history to
by a `const` assertion against `assistd-llm`'s constant. A report carries what
its sub-agent read, so a step handed the report of one whose history read this
machine starts as having read it too, and so does a step handed that step's
report in turn: a web step with such a step behind it is allowed, and asks
before each fetch, while a web step with none fetches unasked whatever ran
before it.
The tool result is the rendered `RelayReport` of each sink, the steps no later
step names in `after`: one for a chain, and several in step order, each under
a line naming its step. The model joins a fan-out itself by leaving several
sinks, or has a sub-agent join it with a step whose `after` names several.

A step with `over` is a map: the daemon runs its `task` once per item of a
list, each on a sub-agent of the step's kind, and joins their reports with
sub-agents started on its `join`. The list is written in the call, as paths,
globs matched within one file name, or lines of text; or it is a file an
earlier step leaves in its `out`, one item a line, which the map then waits
for. A line of such a file is a file only when it names one that step was
handed or left, opened so that no `..` or symlink leads out of it, and any
other line is text: a sub-agent's list cannot hand its caller's other files
on. A path item is an input of its sub-agent, beside the step's own `inputs`,
and each item's inputs are held to the size one sub-agent reads through. A
list of more than `agents.max_map_items` is refused: a written one before
anything starts, with a glob counted by what it matches, and a step's when it
is read. An item is handed what the step's `after` names; a join is handed
the reports of the parts it joins, as many as each still get a usable share
of what handed reports take, and joins join in turn until one report is left,
which is the step's. The parts run through the loop that orders a plan's
steps, on the plan's seats, and fail as steps do: a join is told which of its
parts gave no report and is not started when none did, and the step fails
only when its last part gives no report.

A step with `review` has its answer checked before it ends, by `ReviewedStep`
in the seat the step holds. `review` names the kind of sub-agent that checks,
what to check for, and the most rounds: `agents.max_review_rounds` when it
names none, and more than that is refused before anything starts, as is a
review on a map step, on a fork and with `continue`. A round starts a fresh
checker in a quarantine of its own, as a later step would be started: it is
handed the step's report, saved answer and kept files, the step's `inputs`
when its kind reads files and the step's `sites` when it reaches the web, and
from the second round the report of the check before it. Its task quotes the
step's task as what the answer was given for, then what to check for. The
checker's final message is its notes. The daemon then asks for the verdict
with one more request over the checker's history, held by grammar to
`{"verdict": "accept" | "revise"}` (`complete_with_schema`, thinking off, the
history unchanged), through `Seat::asked` so that it decodes where the checker
did and gives way to a user turn as a run does. On `revise` with a round left,
the notes go to the step's sub-agent as a follow-up, rendered as a report with
the check's answer file mounted among its inputs; its next final message
replaces the answer, and the answer file it replaces is deleted. The review
ends at the first `accept`, or after the last round's check, or when a round
cannot be finished: a check that fails after being started once more, a
verdict request that fails, or a step whose sub-agent cannot take another
turn. The step's report then carries a `reviewed` line under `status`:
accepted after how many rounds, not accepted, or not finished and why. When
the last check asked for changes the answer does not have, its notes follow
the answer in the report, cut to 400 tokens with the file that holds the whole
of them named and mounted wherever the report goes. A check is not a step of
the plan: it cannot be named in `after`, a failed one fails only the review,
never the step, and it counts among the runs the server failed in a row
without being held back by that count. A web checker is confirmed and held to
the agreed sites before the plan starts as a web step is, with what it checks
for shown beside the step's task.

`PlanLimits` carries the three `[agents]` settings to the parser and into the
tool's description, which gives the model three sizes to plan within: a small
task a tenth of `max_plan_steps` and at least 3, a medium one three tenths and
at least 6, a large one all of it, with what to count to tell them apart and
medium as the size to take when it cannot. The sizes are advice and the
maximum is the only one enforced, on each plan of a tree by itself.

A quarantine is removed once its step has reported, unless the step is a
sink. A run that ends without a report is failed, and one failed by the model
server or the connection to it (`SubAgentError::failed_by_server`) is started once
more in the seat it holds, on a new sub-agent in a new quarantine; a run cut
short after it wrote text reports that text as partial and is not. A step is
handed the reports of the steps it names that reported and one line for each
that did not, which gives the kind of failure and never the error's text, since
that can hold what the failed run was shown. It is failed without starting when
none did, as is a map step
whose list a failed step was to leave. A step that stopped at questions
hands its report to no step: its report comes back to the caller beside the
sinks', and every step that waits on it, directly or through another, is
failed without starting, to be run by a `resume` once the questions are
answered. The result is the sinks that reported,
then every failed step and at most twelve failed parts of map steps, each with
its error and the answer file and kept directory of each run it was handed,
for the model to read instead of relaying that work again. Only a plan with no
sink that reported is a failed tool result, and never a failed turn. A call
counts the runs in a row, steps and parts alike, that the server failed after
their second start; at three (`SERVER_FAILURES_TO_STOP`) a run that gets its
seat is failed without starting, and a run that reports sets the count back to
none. A relay
starts without confirmation, unless it has a
web step and the calling agent's history has read this machine; commands
inside it ask the same `ConfirmationGate` as the main agent's, with the
prompt marked `ConfirmSource::Relay` and the step's task so the user can tell
who is asking.
Each `StepGate` a prompt passes on its way up puts its own task before the
source's `tasks`, so a prompt from deep in a tree names the task of every
sub-agent from the one the main agent started down to the one that asks.
Cancelling the turn drops the call, which drops the run and removes the
quarantine.

Context passes from one history into another along these edges, each with a
transform, a budget and a rule for whether the receiving history has read
this machine:

| Edge       | From, to                                        | Transform                                                                     | Budget                                                                | Taint                                                                                                                                        |
|------------|-------------------------------------------------|-------------------------------------------------------------------------------|-----------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| Brief      | caller to a new sub-agent                       | `task` as its first message; `inputs` mounted read-only; `attachments`        | `inputs` refused past twice the history budget unless `search_only`   | A web step asks once when the caller has read this machine. Images start the sub-agent as having read it, and so does a calling sub-agent that has. |
| Handoff    | a step to a later step that names it in `after` | the rendered `RelayReport` under the task; its answer file and `out/` mounted | 25% of the budget, shared by need among the reports one step is handed | `Handoff::read_host` of any step it names starts the step as having read this machine.                                                       |
| Result     | a sink to the caller                            | the rendered `RelayReport` as the tool result                                 | 25%, shared by need among the sinks                                   | The call is a host read when any step could reach host data, itself or through the sub-agents it may start. The answer saves under `relays-host-free/` only when neither the sub-agent nor any agent up the chain of callers had read any. |
| Check      | a reviewed step to each round's checker         | the step's rendered `RelayReport` under the check's task, then the report of the check before; their answer files and `out/` mounted, with the step's `inputs` | as a handoff; the checker's own report is held to 400 tokens | `Handoff::read_host` of the step or of the earlier check starts the checker as having read this machine. |
| Revision   | a checker to the step's sub-agent               | the check's rendered `RelayReport` as its next user message; the check's answer file and `out/` mounted | 25% of the budget | A check that read this machine marks the step's sub-agent as having read it from then on. |
| Follow-up  | caller to a kept sub-agent                      | `task` as its next user message                                               | none                                                                  | as a brief                                                                                                                                   |
| Fork       | caller to a fork                                | a copy of the history, then the brief                                         | the whole history                                                     | shares the caller's `HostReads`                                                                                                              |
| Compaction | a history to itself                             | a summary in place of the folded messages                                     | trims to 40% of the room; the summary to `chat.summary_target_tokens` | The main branch's is recomputed from every saved row, summarized or not. A sub-agent's `HostReads` lives outside its history.                |

A sub-agent outlives its relay. When the run behind the report that comes back
ended with the model's own answer, the relay keeps the `SubAgent` (its `Agent`,
so its history, its quarantine and its `HostReads`) in a registry scoped to the
calling agent's run by a task-local that `Agent::run` sets, and the report
names it on a `continue` line (`sub-1`, `sub-2`, ...). A later `relay` call of
the same run that passes `continue` with that name, and `task` as its message,
takes the sub-agent out of the registry and runs it again: the message is its
next user turn, with a fresh allowance of tool steps, over the same history and
in the same quarantine with the same tools. Its new final message is reported
as any run's is and the sub-agent is kept again under the same name. A
follow-up to a sub-agent on the web asks first when the calling turn has read
this machine, as a new relay would, and takes no `agent`, `inputs` or `sites`.
It may carry `attachments`: a sub-agent sent images is recorded as having read
this machine from then on, given a `HostReads` if it had none, so its later
fetches ask and its answers save among the relays that hold host data. A plan keeps the sub-agent of each sink and of each step that stopped at questions, named on that step's report, and a fork is
never kept. The registry is dropped when the calling run ends (a task run's
when the run does), which removes the quarantines; a `continue` after that is
refused with a result saying to start a new relay. The run of a sub-agent that
itself stopped at questions is the exception: its registry is held over on its
`Agent` and is the registry of the run that goes on from the answers, so it can
still continue the sub-agents below it. A kept sub-agent is at rest in the
`SlotStash`, so a follow-up goes on from its state, on whichever lane it is
seated, while the stash still has it.

A sub-agent can start sub-agents of its own. An agent file that lists `relay`
in `tools` names in `agents` the agents it may start, itself among them.
`AgentCatalog::load` checks the names once every file is read, since one file
may name another, and refuses a file that names an agent that did not load,
until every name left is of one that did. The main agent's `Orchestrator`
holds the whole catalog. For a sub-agent whose definition lists `relay`,
`Orchestrator::of_sub_agent` makes one that shares its `RelayDeps` and
`RelayPolicy` and offers only the definitions that file names, and the
sub-agent's registry gets a `RelayTool` over it beside `run`. That tool has a
shorter description, written for a caller that is itself in a quarantine, and
takes plans and `continue` as the main agent's does, but no fork. Its
orchestrator takes a sub-agent's MCP tools from the registry the main agent
was offered, whatever the agents between hold, so a sub-agent has the servers
its own file names. In a sub-agent's own calls `user:N` names the Nth image
of its brief, not of the user's turn, so no image reaches a tree but through
a brief.

`MAX_RELAY_DEPTH` allows four levels of sub-agents below the main agent. A
sub-agent at the fourth is not offered `relay`, and its prompt says it cannot
hand work on, so an agent that names itself knows from its first step that it
is a leaf. The number of runs under one call of the main agent is not capped:
a tree is bounded by the depth, the steps of a plan, the items of a map and
the tool steps of each run, and ends early only when the turn or the task run
is cancelled,
which drops every level's futures with the main agent's tool call.

The taint rules are those of the edges above, with the calling sub-agent's
`HostReads` in place of the turn's. `Orchestrator::reaches_host_data` follows
the `agents` of the catalog to tell whether a step's agent, or one it could
start in turn, reaches the index or an MCP server. For that read to be
recorded, a sub-agent that can start such an agent gets a `HostReads` even
when its own quarantine holds nothing of this machine's, and its own commands
then count as reads too. One whose tree reaches none of it records nothing,
so a tree of web agents fetches unasked.

A call whose `agent` is `fork` starts no quarantine. The fork's history is
the caller's, less the unanswered step that holds the `relay` call, and its
first message is the brief under a note saying what a fork is. Its backend
shares the caller's slot binding, so it claims the slot as the same holder
and moves with the caller when a task run regains a lane, and its request
has the caller's prompt as its prefix: the server continues from the cached
state without a `preserve_across`. The chat template renders the tool list
at the head of the prompt, so a fork is sent the caller's list unchanged;
`ToolRegistry::withholding` swaps `relay`, `raise` and the plan-mode tools for
stand-ins with the same schema that refuse the call. It runs in the caller's
own `TurnContext`: the same router and gate answer its prompts, its reads are
recorded in the caller's `HostReads`, and in a task run each of its model
steps gives way on the run's lane as the run's own do, as a quarantined
sub-agent's also do. The result is rendered as any report is, with
no files, and the call always counts as a host read. Its run is announced and
stored like a one-step plan whose agent is `fork`.

A tool whose `bounded_by_tool_deadline` is `false` is exempt from
`timeouts.tool_call_secs`. `raise` and the plan-mode tools are, since they wait
on the user, and so is `relay`, whose run is bounded by the sub-agent's step budget, each of its tool calls by that same deadline, and
each step by the first-token and stream-inactivity timeouts and the
response-token limit, as a main turn's steps are. The quarantine wrapper is
looked up beside the `assistd` executable; without it, relays fail.

The loop does not parallelize tool calls. Tools execute serially, and
their results land in the history in the order the model
emitted them. This keeps the history deterministic and the
`Event` stream readable.

A saved task runs through the same loop with no user present.
`TaskRequest::Run` records a queued run and appends it to the `TaskQueue`,
returning at once. The queue is FIFO, its order kept in `task_runs.queue_pos`;
at startup runs still queued are reloaded in that order. A run left running,
which a restart cut off, is queued again once, ahead of the others, and
recorded as failed when a restart cuts it off a second time.
It is the queue every use of the model waits in, and
[who runs when](#the-queue) says how it grants lanes: with one server slot a
run shares the main lane with the user's turns, and with more it takes a lane
and slot of its own. A dispatcher on the `TaskRunner` starts each run granted
its first lane. `TaskRequest::Queue` moves, cancels, pauses and resumes the queue (the pause is
kept in the `task_queue` table, so it outlasts a restart), and
`EventBody::TaskQueue` broadcasts the items, lane holders and pause flag after each
change and greets every new subscriber.

Time triggers are `TaskTrigger::At` (one local datetime) and
`TaskTrigger::Schedule` (a five-field local-time cron expression parsed by
`croner`, so DST gaps and repeats behave). `TaskSave` refuses invalid
expressions and `At` times already past. `TaskCheckTrigger` runs the same
checks on one trigger without saving and returns its next three fire times,
so a client can show them, or the refusal, as the trigger is written.
`EventBody::Task` carries how the task's latest finished run ended. The
`TaskScheduler`, a second service on the `TaskRunner`, sleeps until the
nearest fire time across enabled tasks, waking early on any task change. Each
sleep is capped at a minute and compared against the wall clock, since tokio's clock stands still through a
suspend. Each task's next fire time is kept in `tasks.next_fire_at`. The
scheduler records it in the same write that queues the fired run, so a restart
neither double-fires nor loses a fire. A schedule whose fire times passed while
the daemon was down or asleep runs once on return or skips them, by its
`missed` policy. Firing only queues: a task with an unfinished run gets no
second one. `assistd task run <name>` queues a run directly, the escape hatch for
systemd timers, udev rules and key bindings.

Event triggers are `TaskTrigger::Event`, carrying a `TaskEvent` and a cool-down
(default one minute) that keeps a task's event triggers from firing it more
often than that. `DaemonStarted` fires once, when presence first reaches
`Active`. `SessionUnlocked` fires when logind's `LockedHint` on the user's
graphical session (`User.Display`) turns false, watched over `zbus`; screen
lockers set the hint, while logind's `Unlock` signal only follows
`loginctl unlock-session`. `PathChanged` watches a path
recursively with `notify` (inotify) and fires once per burst of creates,
writes and moves-in, gathered over `debounce_secs`; `TaskSave` tilde-expands
the path and refuses one that is relative or missing. `TaskFinished` fires
when a run of the named task succeeds, fails, or either (a cancelled run fires
nothing), queued as each run's end is recorded; `TaskSave` refuses a chain
that names a missing task or leads back to the task being saved. A third
service on the `TaskRunner` keeps one watch per enabled trigger that needs one
(a path watch each, one shared logind subscription), matching them to the
saved tasks after every save, enable, disable or delete. Event fires queue
through the same coalescing as time triggers.

A watched path is writable only by a run of the task that watches it. inotify
does not say who wrote a file, so the daemon decides who may write instead. The
same service reports the enabled `PathChanged` paths to `WatchedPaths`, which
the tool sandbox owns. For every turn but a run of the watching task, each
watched path that exists is bound read-only in the `bash` sandbox, also
wherever a `bwrap_extra_args` bind shows it, and a script that names one as
something it changes is refused before it starts. `write` to one is refused in a task run. In a turn
with a user it asks every time, in every permission mode, names the task the
write will start, and offers no "always allow". Two tasks that watch
overlapping paths each lock the other out. When a run ends, the watches of its
task drop the changes they hold before the end is recorded, so what the run
wrote there does not fire it again; a change someone else made there during
the run is dropped with them. A run a `PathChanged` trigger started begins as
having read this machine, since whoever wrote the file chose what the run
reads. `TaskSave` refuses a path that is or holds `$HOME`, the daemon's
working directory or the scratch directory, which would leave them read-only
to every other turn. A watched file that has been deleted cannot be bound. A
stdio MCP server is one process shared by every turn, so it gets no exception
for the watching task: `ServerSandbox` binds each watched path that exists
under its home or a writable grant read-only, and the whole grant when the
watch covers it. A server started under other watches than the ones that now
lie where it can write is stopped as soon as they change, with any call in
flight, and the next call starts it in a sandbox that matches. The cool-down
stays as the bound on a loop through a program the daemon does not run, such
as a sync client.

An admitted run takes the request guard, as a query does, then opens an
`isolated_backend`. That backend gets the main system prompt plus a
short preamble saying no user is present, and the main agent's tool
registry less `relegate`. It is keyed `TaskRun` in the
`SlotStash` on whichever lane it holds, and when the run ends its slot file
is dropped and, after a run on lane 0, the main backend's slot restored. It is
saved as a transcript session of its own, linked from its `task_runs` row; its
turn's events are sent to no client. The main backend,
its branch and the active session are never touched. `TaskRequest::Cancel`
cancels a run the way `InterruptTurn` cancels a turn. A run still going at
shutdown is left as running, for the next start to queue again. Queued again,
it goes on in the session it had: the tool calls left without a result are
answered as cut off, its backend's history is replaced with the session's
branch, and a new turn opens on a message that tells the agent of the restart,
without the task's handoff. Its cut-off `relay` calls name their numbers, so
the agent resumes those plans instead of running them again. At startup and after each run ends, every task's
finished runs beyond its `kept_runs` (else `tasks.kept_runs`) are deleted with
their sessions and saved relay answers, sparing the session the user is in.

A run's prompts are labelled `ConfirmSource::Task` (a relayed sub-agent's
prompts name the run too) and go through `ConfirmRouter::for_task_run`, set to
the task's `mode` as a chat connection would be, with the safety judge in Auto
when `tools.allow_auto_mode` allows it (`TaskSave` refuses Auto otherwise). The
judge is given the task's prompt as the whole of what the user asked for, and
nothing from the main backend's history. A
`web` fetch from a host not yet approved asks as `Unattended::WebHost`, which no
mode approves but a run does once when the host is one of the task's
`allowed_hosts`, matched exactly. An app's windows ask as
`Unattended::AppWindows` and are approved the same way when the app, as `ui windows` names
it without regard to case, is one of the task's `allowed_apps`; an app saved in
`approved_app_windows.toml` counts for nothing in a run. What the mode, hosts and apps approve runs once,
logged on `assistd::policy`, and never reaches the allowlist or the
`approved_*.toml` files. Once the run has read this machine, each fetch is
parked instead, whatever its host, and so is each call to a networked MCP server, unless all it read is what that
remote server returned. Anything else is parked: the run turns `NeedsInput`,
gives up its lane and request guard (its slot state stays in the slot, or
in the stash once another holder takes that slot), and the queue snapshot carries the prompt as the run's `PausedPrompt`,
so a client that subscribes later can still answer it. Questions the run
[raises](#questions-for-the-user-raise) are parked the same way, as one
`PausedPrompt::Questions`, and answered together with `TaskRequest::Answer`. The tool deadline stops while a prompt is
parked. `TaskRequest::Confirm` answers a confirmation for that prompt alone, except that
`always` on a host fetch or an app's windows adds the host or app to the task's
`allowed_hosts` or `allowed_apps` (a `TaskAllowance`), for the
rest of the run and later ones; the run then waits first in the queue for a lane,
moving its backend to that lane's slot. `TaskRequest::Runs` lists a task's
latest runs with their trigger, times, final reply and session. The task's
prompt is the only instruction a run gets; no plan is stored on the task.

With one lane, a user message that finds a run on it follows
`[tasks] interruption`, which places the turn in [the queue](#the-queue) and
says whether the run must yield. Under `interrupt` the run's turn reads that
rule through its `RunLane` and yields at its next model step. A step in flight is
cancelled and announced as `StatusKind::YieldedToUser`, so its partial output is
dropped. A tool call in flight finishes first. A relay in flight pauses the same
way: its sub-agent's model steps give way on the run's lane, so the step in flight
is redone when the run has a lane again and the steps it finished are not, and
its requests move to that lane's slot, where its saved state is restored. The yielded run
waits first in the queue as `Suspended(UserInteraction)`, its slot state stashed.
Under `after_task` the turn takes the lane once the run ends, ahead of the queue.
Under `after_queue` it joins the queue as a user-turn item, behind any turns already
waiting, which the dispatcher hands the main lane in its turn;
`TaskQueueOp::CancelTurn` drops it. A turn made to wait either way is told
`EventBody::Queued` with how many items are ahead of it, which the TUI shows in
place of "Generating…" until the turn has the model. Every user turn opens the
user's interaction, which holds waiting runs as `Suspended(UserInteraction)`
until it ends, and the runs a session's agent started only until the turn
does ([activity and permits](#activity-and-permits)). Its hold, and when it
lifts, rides on the `TaskQueue` snapshot.

The main agent adds a task of its own with the `relegate` tool
(`crates/assistd-core/src/relegate.rs`): `start` with a `name`, a `brief`,
and optionally a `mode`, `hosts` and `apps`, saved as the task's
`allowed_hosts` and `allowed_apps`. The call asks the user as
`Unattended::Never`, so every mode asks, with the mode, hosts, apps and name
as the request's `terms`, and only then saves a one-off task
and queues its run in one write. A task row says who wrote its prompt
(`created_by`, the user or an agent), which session started it and is handed
its runs' results (`session_id`), and whether it is `one_off`: made for one
run, with no triggers, left out of `TaskStore::list` and so out of the Tasks
tab, the scheduler, the watches and every `TaskFinished` chain, refused by
`TaskSave` and `TaskRequest::Run`, free to share a name, and deleted when its
run is pruned. The task's mode is the turn's, or a lower one the model asked
for. From the queue on its run is a task run like any other. Its preamble is
the one for a prompt an agent wrote, and no task run's agent is offered
`relegate`; nor are sub-agents or a turn while it plans, and a fork is
refused it. "Always" on a parked host fetch or an app's windows holds for the
rest of the run and is not saved to a one-off task.

`task_runs.read_host` is whether a run's history holds what was read from
this machine. It is set when the run is queued if the turn that wrote the
prompt had read this machine, which the run's history then starts from, and
when the run ends if it read this machine itself.

When a run of a task with a session ends, `EventBody::BackgroundRunEnded` is
broadcast with that session, which the chat showing it notes and the tray
notifies of. Every turn of the main agent looks up the finished runs of its
session's tasks that `task_runs.handed_at` does not mark as handed over, and
the agent loop makes one `relegate` `result` call for each before the
model's first step, as it makes the `relay` call of a handoff.

The daemon starts no turn of its own to hand a result over, since a turn
needs a client to answer its prompts. The chat that shows the session asks
for one with `RequestBody::BackgroundResults` when it is told the run
ended, or once the reply it is drawing has ended. That turn
(`TurnOrigin::RunResults`) has no prompt. Nothing is added to the history in
the user's place: the agent starts on the `relegate` calls made for it
(`TurnOpening::RunResults`), straight after the reply before them. So the
history, the ledger that places a compaction cut and the stored turn all
count it as more of the turn before it: its rows are written to the
branch's newest stored turn, which `/undo` removes whole, and its stats are
added to that turn's. It takes no recalled or window context, and it is
dropped with a bare `Done` when no result waits, both before it asks for
the lane and after it has it, or when the branch holds no turn to add to. A
replay of a session's history ends with a `BackgroundRunEnded` for each run
still owed, so a chat that opens or resumes the session asks then. With no
chat on the session, the result waits for its next turn.

The result quotes the run's final reply as a relay report is quoted, cut
to a quarter of the history budget, and names the session that holds the
run's transcript; `ToolOutput::read_host` marks it a read of this machine
when the run's `read_host` is set, which the dispatch step records as it
does `Tool::reads_host`. A turn that starts planning is handed none,
and the runs wait for the next turn. The same tool lists the session's
runs, reads a result again and cancels a run. Pruning counts the one-off
tasks' finished runs together against `tasks.kept_runs` and never deletes a
run whose result its session is still owed; a run a restart cut off twice
is handed over as failed.

### What the main agent is told

The main agent's system prompt is assembled by `main_prompt::system_prompt`
from three parts. The first is the daemon's own and lives in the source: who
the agent is, and how it divides the work. It does a task itself when the task
is short (about five tool calls, or files the user wrote that come to less than
an eighth of `chat.max_history_tokens`), hands everything else to sub-agents,
puts what it knows of the user into each brief, and weighs a report before
relying on it. The second is a line on what `search` covers, present when
memories or documents are indexed. The last is `chat.instructions`, the
user's own text, under a heading that says whose it is. A user changes that
last part only, so no edit of the config removes the rules the tools depend
on. A task run gets the same prompt without the line on `relegate`, which it
is not offered, followed by its preamble.

What a tool needs said is split by when the model needs it, as `run` splits
it between a one-line listing and a command's `--help`. The description of
`relay` holds what decides whether and how to hand work off: the kinds of
sub-agent, the shape of a task and of a plan, how much one sub-agent reads,
and the plan sizes. A map and a review each get a short paragraph and one
example there, enough to write the common case; the rarer shapes of a field,
such as a map over a list an earlier step writes, are told beside that field
in the schema, and a refused call says what to write instead. What to do with
a report that stopped short or was written after a compaction, with runs that
gave no report and with a plan that can be resumed follows the result it
applies to, as lines of the daemon's own under the quoted reports. The schema
describes each field of a task once: the copy of those fields inside `steps`
carries their types alone, which is all the grammar needs. That copy requires
`after`, so the model says of every step what it waits for and a fan-out is
not written as a chain by leaving the field out.

### Questions for the user (`raise`)

The main agent asks the user something with the `raise` tool: one to four
questions, each with two to six options. It is told to put questions that do not
depend on each other in one call. The client adds a last row to type an answer on, so the
options are never the only choices. Forks do not have the tool, and a sub-agent's goes to its caller
([below](#a-sub-agents-questions)). The call waits in
`ConfirmRouter::raise`, with no timeout, and its result pairs each question with
the option's text or the user's own words, or says it was not answered. No permission mode, grant or judge answers it, and it
approves nothing. The session decides who is asked:

- On a query connection the client is sent `EventBody::Questions` and answers them
  together with `RequestBody::AnswerQuestions`. The turn keeps the model while it waits, as it
  does for a plan review.
- A task run is parked once for the whole call, as it is for a confirmation.
- On a headless turn the voice gate reads each question and its options aloud in
  turn and hands the agent the words it hears, with no model reading them first.
  Silence leaves that question and those after it unanswered, and the turn's
  later prompts go unasked.

The chat shows one question at a time, then a page with every answer that
submits them. Left and right turn the pages, so an answer can be changed or a
question passed over until then. Esc sends the answers given so far. When a
question is left unanswered, or the call reaches nobody, the result tells the
agent not to raise it again, and to go on only with work that does not depend
on it.

#### A sub-agent's questions

A sub-agent that does a step's own task is offered a `raise` with the same
schema (`RaiseToCaller`), which asks nobody: it leaves the questions on the
sub-agent's `TurnContext`, and the loop ends the run once that step's calls
have their results, as `AgentEnd::Asked`. The run's report is `asking`, lists
the questions and comes back to the agent that made the relay call, whose
result tells it to answer from what it knows, to `raise` what it cannot, and
to pass the answers on with `continue`. They are the sub-agent's next user
message, after the `raise` result in its history. A caller that is itself a
sub-agent raises in turn, so a question reaches the user only as the main
agent's own `raise`, and nothing a sub-agent wrote is put in front of the
user. The items and joins of a map step and the checkers of a review are not
offered the tool: their reports go to another sub-agent, which could not send
an answer back. A step that asks is not reviewed, and one that asks while
revising ends its review as not revised.

### Plan mode (`assistd-core::Planner`)

A planning turn shows how the agent means to do a piece of work before
anything runs. The `Planner` drives the
agent loop over a given backend with the planning registry, which
`build_tools()` assembles beside the main one: `run` over the
readers, `web`, `docs` with `documents.enabled`, `search` with that or
`memory.enabled`, and a `bash` whose policy
holds no "always allow" approvals. No
`write`, `wm`, `ui`, `see`, `screenshot`, `relay`, `remember` or MCP tools. A
user's planning turn can also `raise` a question; a refine, which no client
sees, cannot. The
turn runs under
`ConfirmRouter::for_planning`, which refuses every ask without prompting
anyone in any mode, so the planning turn runs only what needs no
confirmation; each refusal is counted and the tool result gains a note
telling the model to describe that step instead. A plan-mode note is set
as the transient note on every step, so it renders at the history's
tail and the system prompt, and its cache, are unchanged.

Whether a turn plans is a flag on the `ConfirmRouter` in its `TurnContext`, so it
can change mid-turn. While it is set every ask is refused and counted, and an agent
built by `Planner::user_turn_agent` offers, before each step, the planning registry
plus `exit_plan_mode` in place of the main registry plus `enter_plan_mode`; its
backend carries the plan-mode note only while planning. A query's `plan`
says whether its turn may plan: `off`, the default and what voice turns use, which gets
the plain agent; `offered` for chat messages; `planning` for chat messages sent
in plan mode, which start with the flag set.

`enter_plan_mode` is the model's own ask to plan first, for work worth agreeing
on before it runs. It goes to the user as a `ConfirmRequest` in every mode; a
yes sets the flag and sends `EventBody::PlanModeEntered`, a no tells the model to
do the work. `exit_plan_mode` carries the plan to the client as
`EventBody::PlanReview` and waits, with no timeout, for `RequestBody::PlanVerdict` on
the same connection. `Accept` sets the router's mode and clears the flag, so the
same turn carries the plan out under it; `KeepPlanning` keeps planning, revising
by the user's feedback or, without any, asking what to change.
`SetPermissionMode` with `plan` sets the flag mid-turn too.

In the chat, Shift+Tab's cycle ends in plan mode, which the TUI holds beside
the `PermissionMode`s and applies to the open turn. A plan review draws the
plan in the transcript and, in place of the input line, offers auto mode when
the daemon allows it, accept edits, manual approval, or keeping on planning
with what to change typed on that row; accepting switches the chat to that
mode.

`Planner::refine` runs the same turn for a task prompt, its note asking it to
end with only a short list of what it found. Then `complete_with_schema` holds
the work rewritten as a self-contained brief for an unattended run, beside a
draft of a summary and steps, each with actions named by a kind (`program`,
`web_host`, `mcp_tool`, `app`, `app_windows`, `write`) and a target. Each action becomes a
`PlannedAction`, and `ActionCheck` flags any that would fail: a program missing from the
sandbox's `PATH`, a malformed host, an MCP tool no connected server offers,
an app with no launchable desktop entry, an app whose windows `ui` never
reads, a write directory that is relative or not a directory. It also gives each an `ActionOutlook` under the work's
`WorkPermissions`: `Unasked` when a standing approval (for a refined task, not one
of an app's windows), an allowed host or app, or the
mode with the edit scope covers it, `JudgeDecides` for programs and MCP tools
in Auto, else `Asks`. The result is a `Plan` of the brief with a fresh `PlanId`.

`TaskRequest::Refine` refines a task prompt, saved or not, under the permission
mode, allowed hosts and allowed apps the request gives, on an isolated backend with the
task-run system prompt, keyed `TaskRefine` in the `SlotStash`. Only the latest
refine's backend is kept; a new one ends it. It takes the main lane and
request guard as a query does, and `InterruptTurn` cancels it; its planning turn
is sent to no client, and its result arrives as `EventBody::TaskRefined`
with the rewritten `TaskPrompt`, its `Plan` and a `ModeRecommendation`: the
least permissive mode, Auto only when allowed, under which the fewest of the
plan's actions would ask, with the actions it covers and those that would still
ask. It saves nothing. With
`feedback` it continues on the same backend, so a revision keeps what the
model already found, quoting back the rewrite the client was shown, which the
grammar-held request left out of the history; it is refused unless the
last refine was of the same prompt.

In the TUI, `/tasks` opens a panel over these requests alone, since tasks
live in the daemon's store rather than `config.toml`. It lists each task
with its triggers, next fire, last outcome and whether it is enabled; its
editor saves the name, prompt, the sub-agent every run's prompt is handed to
(one of those the daemon offers, or none) with the paths the prompt mentions
as `@path`, mode (Auto only when the daemon offers it),
allowed hosts, allowed apps, triggers and enabled flag. Ctrl+R in the prompt box refines its
text under the editor's mode, hosts and apps without drawing the planning turn; Esc
cancels it. The rewrite replaces the box's text, unapplied, with the
recommended mode and a brief reason on a line below. `r` on a task queues a
manual run. The Queue tab draws the broadcast `TaskQueue` and reorders, cancels
and pauses it through `TaskRequest::Queue`; Enter on a run needing input opens
its confirmation or questions in the dialog the chat's own use, answered with
`TaskRequest::Confirm` or `TaskRequest::Answer`. The
Runs tab lists the selected task's runs, and Enter switches to a run's session
as `/resume` does. Outside the panel, the status line counts runs needing input
(Ctrl+T opens the panel) and names the running ones. The tray's tooltip lists
running runs with elapsed time, runs needing input and the queued count; its menu
pauses and resumes the queue, and it notifies on every run newly needing input,
focused or not. A task with `announce` set broadcasts a successful run's final
reply as `EventBody::TaskReply`, which the tray notifies while the chat is unfocused;
the daemon speaks it once no user turn is in flight and nothing is playing, and a
user turn starting meanwhile cuts it off.

### Tools (`assistd-tools`)

Two-tier system. The LLM sees a single `run` tool whose argument is a
shell-style command line; that line is parsed into a pipeline AST
and dispatched through an internal `CommandRegistry` of Rust handlers.
So `cat /etc/hosts | grep -v '^#'` is one tool call that fans out into
two commands chained by a byte-level pipe.

Three additional `Tool`s sit alongside `run`: `relay` (hand a task to a
sub-agent), `raise` (ask the user a question) and `remember` (save a fact). They don't fit the shell mold, so they're regular
LLM-facing tools with their own JSON schemas.

Built-in commands: `bash`, `cat`, `docs`, `echo`, `grep`, `head`, `ls`,
`screenshot`, `search`, `see`, `sort`, `tail`, `ui`, `uniq`, `wc`, `web`, `wm`,
`write`. `docs` is registered only with `documents.enabled`, `search`
with that or `memory.enabled`, and `ui` with `tools.ui.enabled`, for a
sub-agent only. `cat`, `ls`
and `echo` run in the daemon; `cat` and `see` put
each file through the path guards first and ask before reading
credentials or an owner-only file outside the scratch and spill
directories. `grep`, `head`,
`tail`, `sort`, `uniq` and `wc` are the system's GNU programs: their
arguments are quoted into a script that runs as a `bash` script does,
through the classifier, the path guards and the sandbox, so they see the
sandbox's files (a private `/tmp` and `/run`) and a writing option such
as `sort -o` asks.

Policy gates (`ConfirmationGate`, `VisionGate`, `SandboxRequest`)
intercept the dangerous paths. Before a `bash` script runs, the
classifier sorts it, through every wrapper, substitution and
evaluated string bash would run, as read-only (only programs on a
short read-only list, redirecting only to standard streams, `/tmp` or
the scratch directory), an edit (also programs on a short list that
write or delete the literal paths they name, or redirections to a
literal path), or unvetted (anything else: another program, a path
from a variable, substitution or brace expansion, which may lie anywhere,
a command only known at run time, a changed `PATH`/`LD_*`/`GIT_*`, a
disqualifying option such as `sort -o` or `find -exec`, an option the
lists do not hold for its program, a redirection
from bash's `/dev/tcp` or `/dev/udp`). The path guards
then resolve every target: destroying `$HOME`, a personal folder or a
git work tree is refused in every mode, and touching credentials, an
owner-only file, a startup file, a shell profile or a
directory programs run from always asks. An owner-only file is one of the daemon's
user's that no one else may read; for a script it counts in `$HOME` and
wherever the sandbox's mounts show the host's files, so not in its private
`/tmp`, `/run`, `/dev` and `/proc`. A program that reads a whole tree
(`grep -r`, `cp -r`) asks for an owner-only file at any depth below it,
and one that reads through symlinks as well (`grep -R`, `diff -r`, a
`find` that runs a command) also for a link there that leads to
credentials or to such a file, with the tree behind any other link
walked in turn; past 200,000 entries the tree asks unchecked. Outside `$HOME`,
owner-only files in a directory tagged as a cache (`CACHEDIR.TAG`, as in
cargo's `target`) are not counted. A glob is
checked one level below its directory. What an unvetted command does to a path
it names is unknown, so one that names `$HOME`, a personal folder or a
directory holding them always asks too, and the script a shell is given
(`bash -c`, a here-document) is classified for the same refusals. When
the shell's options do not show which argument that is (`bash $flags '…'`),
every argument and here-document is classified and the command always asks. Asking for an unvetted script offers
"always allow" for the programs on neither list, saved in
`allowed_programs.toml` beside the config and pinned to the file the
name resolved to; an approval covers one subcommand (`systemctl status …`),
or exactly the options the program was run with when it was given no
positional arguments, and counts that run as vetted from then on. Shells, interpreters,
`sudo`-like wrappers and builtins that shadow a program are never
offered it, and neither are build tools, compilers, package managers
and version control (`make`, `cargo`, `npm`, `git`): each runs code
named by the project, config or options it is pointed at, which the
model can write, so an approval would let it run its own code unasked.
A script then runs in the bubblewrap
sandbox, with all of `$HOME` read-only when it was classified
read-only; tools never run unsandboxed, so when `bwrap` is missing (or
`tools.bash.sandbox = "none"`) the model is offered no tools at all and
clients are told why. `wm open`, and `ui open` with it, is the one way
out of the sandbox: it launches an installed desktop entry as the user,
through the compositor's `exec` (optionally on a given workspace), so
the model picks only which entry, a working directory, and the files or
URLs the entry's `Exec` field codes accept, never a command line.
Given a file in place of the
entry, it launches the user's default application for the file's type,
read from the shared MIME database, `mimeapps.list` and
`mimeinfo.cache`; while replies are read aloud, the model is told to put
detail that does not suit speech in a file and open it this way. Entries under a visible
`$HOME` entry, where sandboxed commands can write, are refused; the user
confirms each launch unless they chose "always allow" for that entry,
and one with files or URLs is never approved for good. The approval is kept
with the canonical path of the program the entry's `Exec` line runs, found
through `PATH` as the compositor's shell would, and holds only while the
entry still runs it. When that program, another absolute path on the `Exec`
line, or the terminal emulator a `Terminal=true` entry runs in lies under a
visible `$HOME` entry, the launch asks every time, in every mode, with a
prompt that says the program can be changed from inside the sandbox; a
program that cannot be found is never approved for good either. What a
program outside the sandbox's reach goes on to load is not seen; `write` restricts targets to a
configured allowlist, refuses dot entries at any depth below it, and puts each
target through the same path guards as `bash`, asking before writing outside
`tools.scratch.dir`; `web fetch` asks before fetching from a host not
yet approved, in every mode, and follows redirects only to the same or an approved host;
`see` and `screenshot` refuse with an error when the loaded model has no
vision projector. "Always allow" for a web host, an MCP tool, an application to launch or
an app whose windows `ui` works in is saved beside the config in `approved_hosts.toml`,
`approved_mcp_tools.toml`, `approved_apps.toml` or `approved_app_windows.toml`.
An MCP tool's approval is kept with the SHA-256 of the definition its server listed
(name, description, input and output schema, annotations) and holds only while the tool
still hashes to it: a redefined tool asks again, with a prompt that says it has changed
since it was approved, and a grant a plan or saved task carries is pinned the same way.
When a server restarts under a running daemon and lists a tool differently, even once
beside the original, or no longer lists it, every call to that tool asks, with no
"always allow", until the daemon restarts and offers the new definition. The hash pins
what a server declares, not what it does.
An approved host is trusted with what the model was told, not with what it
has read. Once a tool call has read this machine into a history, `web fetch`
asks about every URL, approved host or not, with no "always allow", and `relay`
asks before a plan with a web step starts, showing those steps' tasks: either
could carry what was read. So does every call to a tool of an MCP server that
reaches the network (`McpClient::reach`: any `url` entry, and a
`command` entry without `network = false`), showing its arguments, whatever
was approved for good. What a `url` server off this machine returned does not
make calls back to that same server ask: `HostReads` keeps the remote servers
read from apart from this machine (`Tool::remote_server`), though a record
read back from saved rows no longer tells them apart. A sub-agent's MCP call also asks when an agent that
called down to it has read this machine, since its brief could carry that
(`TurnContext::chain_has_read_host`), and goes through its step's gate, which names
its task (`Tool::asking`). `Tool::reads_host` decides what counts: every tool
and `run` command does except `web`, a `cat` of nothing but the saved files of
relays that held none of this machine's data, a `relay` whose steps are shown
none of it (no inputs, index or MCP server), `remember`, and the plan-mode
tools. The record (`HostReads`) travels in the `TurnContext`. The
user's turns keep one between them. Each tool result is saved with whether its
call read this machine (`messages.tool_read_host`), decided by the tools the
call ran on, and when another branch becomes active the record is read back
from that branch's saved results; a task run starts with a new
one. A sub-agent follows the same rule over its own history: one whose
quarantine holds this machine's data (inputs, the index or an MCP server) gets
a `HostReads` of its own, so with `web` as well it fetches as a web-only
sub-agent does until a command other than `web` runs, and after that every
fetch asks, showing the URL, with no "always allow". One handed the report of
a step that read this machine starts with its record set, and one whose
quarantine holds nothing of this machine's has none, so reading its own notes
never counts. Host-level trust remains for a history that has only
searched and fetched, which can still send what the user typed, recalled
memories and the window title to an approved host, and `web search` queries
reach SearXNG's search engines unasked.
A turn asked by voice (push-to-talk
or the wake word) is headless: no client shows its prompts. It runs in the mode
`tools.default_permission_mode` names, which is also the mode a chat window
starts in (`Capabilities::default_mode`): manual unless set, and manual when
it is `auto` without `tools.allow_auto_mode`. In manual every prompt is asked,
edits inside the edit scope included. In Auto the safety judge answers the
prompts it may, as for a chat connection, judging against the backend's
history; what the turn's spoken grant covers is never put to it, and a new web
host is never left to it. Every prompt the mode leaves goes through
`ConfirmRouter::for_voice_turn` to the voice confirmation gate
(`VoiceConfirmationGate`), one at a time. The gate speaks one question built
from the request's `Summary`: what it would do, and why it asks when that is
more than the tool not being approved yet. A prompt the judge did not allow
costs two one-shot requests on the chat model: the verdict, then the reading
of the answer. The script is never read out. The
tool call waits. The answer is the first utterance that begins within 10 s of
the question ending (`Heard::Answer`, from the listener's answer window, with
no wake phrase needed and barge-in checks off), or a push-to-talk press, which
also cuts the question short. Speech over the question is ignored. The chat
model reads the answer in a one-shot request that holds nothing of the history,
with thinking off and the reply held by grammar to `Confirm`, `Deny` or
`Instruct` (`OneShotReply::OneOf`). Confirm approves that prompt once; nothing
is approved for good by voice. Instruct, an answer that asks for something else
or adds a condition ("yes, but leave the old builds"), cancels the call and
hands the agent what was said. Deny, an answer that cannot be read, a failed or late
reading, muted or unavailable speech and silence all cancel the call, and after
a question nobody answered the turn's later prompts are denied without being
asked.

A headless turn that expects to need more than one approval can collect them
in one question. Its agent (`Planner::headless_turn_agent`) carries the same
two plan-mode tools as a typed turn, with different behaviour: `enter_plan_mode`
starts the turn planning without asking, since planning runs nothing that asks,
and `exit_plan_mode` takes a one-sentence summary and a list of actions in the
vocabulary refine uses (`PlannedAction`: program, web host, MCP tool, app,
an app's windows, write directory) in place of a Markdown plan. `ActionCheck` checks each: one
that cannot work on this machine sends the plan back unasked, and one that
already runs unasked is left out of the question, unless it is a write
directory and the plan also asks for a program or the turn was already granted
one. The rest are spoken through
`ConfirmRouter::propose_grant` as the summary and "I need to edit files in X,
run cargo, and reach docs.rs. Shall I go ahead?", every action named, and the
answer is heard and read exactly as a prompt's is. Confirm leaves plan mode and
grants the actions to that turn (`TurnGrant`); nothing is approved for good.
Instruct keeps the turn planning and hands the agent what was said, to revise
the plan and ask again. Deny or silence keeps the turn planning, so nothing
that asks can run, and tells the agent to stop.

A later prompt runs unasked when the grant covers everything it needs, which
each request states in `JudgeContext::grantable`. A program granted without a
subcommand covers every run of it, and with one only that subcommand. A web
host is covered by its exact name alone. A write directory covers what an edit
scope directory would, paths below it and none behind a hidden entry, and
writes into the directory itself, but not its removal. A script
that runs a granted program and also changes files itself (`foo && rm -r old`)
needs a granted write directory for each path it changes, even inside the edit
scope, but none for the sandbox's private `/tmp` or its scratch directory.
Paths passed to the granted program count as that program's, unless one is in
a protected directory, which no grant covers. Prompts no
mode approves unasked are never covered and still ask one at a time: a
sensitive path, a fetch or a networked MCP call after local reads, a fetch over plain HTTP, a write too long
to show, a launch with files or a URL, and a script whose programs the
classifier cannot name. So does anything the plan did not list.

Web research beyond a quick lookup goes through a plan on a headless turn.
With no plan agreed, the turn may ask about one web host on its own
(`ConfirmRouter::unplanned_sites_left`, counted across the agent and its
sub-agents). After that, `web fetch` from a host not approved for good, and a
`relay` whose web steps would need more hosts than are left, are refused with
a result that tells the agent to enter plan mode.
There it runs `web search`,
which planning runs unasked, and lists each site it means to read; a plan may
name up to 32 actions, all of them spoken. Once the user agrees, the agent
hands the research to `web_research` sub-agents itself: a web step of `relay`
takes `sites`, the hosts that sub-agent should read, and after a headless turn's
plan every one must be in the grant (`TurnContext::granted_hosts`) or approved for
good, or the call is refused. The sub-agent's prompt names its sites and says
that any other costs the user a spoken question, to be fetched only when the
task cannot be answered well without it. The grant sits on the turn's router,
so the sub-agent's fetches from granted hosts run unasked and its others ask
one at a time.

A query connection starts in manual mode, where every prompt goes to the
client. Besides allowing once, allowing for good where that is offered, and
denying, a prompt can be answered with a message for the agent
(`Answer::Message`, the `message` of a `ConfirmResponse` or `TaskConfirm`, the
chat's last choice). A message always denies the command, whatever else the
answer says. `TurnContext::ask` keeps it for the agent whose tool call raised
the prompt, a relay sub-agent's own included, and that agent's loop appends it
to the call's result as "The user declined and said: …".

A plain no holds for the rest of the turn or task run, for the main agent and every
sub-agent (`ConfirmRouter::already_declined`): the same command, any fetch that asks for
the same web host's approval, and any window of the same app are then denied without a prompt. The result
of the declined call says that the no stands, and so does the result of the
call that started the sub-agent, since a report is read as untrusted. A prompt nobody answered, its client gone included, and one declined with a
message are not remembered. The user lifts every no of the turn by
answering a raised question, setting the permission mode or accepting a plan;
the next turn starts with none.

A client can switch modes with a mid-stream `RequestBody::SetPermissionMode`
(the TUI's Shift+Tab). Read-only `bash` scripts run in every mode, scripts that
would destroy the home directory, a personal folder or a work tree are refused
in every mode, and those touching a sensitive path, or handing the home directory
or a personal folder to a command that could not be vetted, always ask. Accept-edits mode
also runs, unasked, edits whose every target lands strictly below a
`tools.write.writable_paths` entry or the scratch directory, and `write`s there
whose content the prompt shows in full. A `cp` or `mv` whose source is a symlink, or a
tree holding a symlink or hidden entry, is unvetted: either would land where
the script names no target. Auto mode, offered only when
`tools.allow_auto_mode` is set, additionally puts the remaining edits,
unvetted scripts, unapproved `wm open` launches and unapproved MCP tool calls
to the safety judge, a one-shot model verdict that asks the user whenever it is
unsure, fails or times out. A new web host always asks, and so does a `wm open`
launch that hands a file or URL to an entry whose `Exec` takes URLs: egress is the
exfiltration path, so it is never left to the judge. Each unasked approval is logged
on `assistd::policy`; nothing is added to the allowlist.

### Memory (`assistd-memory` + `assistd-embed`)

Three SQLite databases sit in `~/.local/share/assistd`. `memory.db` holds
what exists nowhere else: a key/value `MemoryStore` for durable facts, a
`TranscriptStore` for full per-session transcripts (with branching
and undo), and a `TaskStore` for saved tasks and their runs. The other two
hold the `SemanticStore`: `index.db` the document text and the chunks
and keyword index of every kind, `vectors.db` the vector of each
distinct chunk text under the hash of that text and the text read from
each scanned page under the hash of its file. The daemon produces
either again when it is missing, unreadable or from another schema
version, and because a vector names no row, an `index.db` built again
finds its vectors waiting and embeds nothing. The semantic
store is three traits, `RecallStore`, `EmbeddingQueue` and
`DocumentStore`, and each consumer holds only the ones it calls.
`memory.db` has one read-write connection and the other two share one,
each running its writes in order, so a
document being stored never holds up a message being saved. A row of
`memory.db` is written first and `index.db` follows: a memory's chunk is
cut after its save, a saved message is cut by the message chunker, and
the chunks of deleted rows are removed after the delete. A vector goes
with the write that removes the last chunk holding its text, and those
left behind by a crash or by a rebuilt index are removed once every
chunk of their kind is cut. Document vector
scans, other vector scans and other reads each get their own read-only
connection onto all three files, so a long scan holds up neither a write, a
history load nor a scan of the other kind. Shutdown stops the message
chunker and closes the databases once queued writes have run. [database.md](database.md) maps
the tables.

Transcript rows keep each step's reasoning, every tool call's arguments,
and how each tool run ended. Each branch also keeps its latest
compaction summary. On resume, the LLM gets that summary plus only the
rows after it, so it sees the same prompt it had before; the client
still gets every row.

Saved memories recalled into a new session's first turn sit in its context
block under a header that labels them untrusted data, not instructions. A
save is not gated: its tool result repeats the key and value, so the chat
shows what was kept, and `assistd memory` lists and removes memories.
Saving through the `remember` tool inserts the K/V row, and once that
has committed the memory's one chunk is cut over its whole value. A
message is saved without chunks: the message chunker, a
[backlog](#backlogs) woken by each save, cuts every user and assistant
message above the highest one it has cut, and one chunk for each file
or page a tool result's accesses name. With
`embedding.enabled = false` the chunker does not run; the next start with
embedding on cuts the messages stored meanwhile. Embedding
is a [backlog](#backlogs): a chunk is pending while its text has no row in the
vector table of its kind, which holds one vector for each distinct
text under the hash of that text. The store signals after each committed
write that leaves a row pending, and the signal wakes
a background task, which pages through the pending rows, sends batches to the embedding server
(a second, smaller llama-server child process configured under
`[embedding]`), and inserts the resulting vectors into the semantic
store. Many embedding models are trained with a task prefix on each
input, so the embedder puts `embedding.document_prefix` before text
that is stored and `embedding.query_prefix` before a query; callers
say which of the two a text is and never build a prefix. A pass cut short by the server or the database is retried with
backoff, so nothing is dropped. A row the server rejects for its own
content is marked and skipped until `assistd memory reindex` retries
it. A batch that fails is sent again as two halves, and a half that
fails is halved in turn, so one failing input among 32 is found in
eleven requests and the inputs beside it still go out in batches. When
the first batch fails for a reason other than its content (a server
error, a timeout, a response that does not decode), it is split only
after the server embeds a short fixed text. An
input that fails alone for such a reason counts against its row only when the server
shows that it still works, by embedding a later batch or,
failing that, the fixed text; at three counts the row is marked
like one the server rejects. The counts are kept in memory and a restart
forgets them. When the server answers nothing, no row is counted and
the pass stops for a retry. A pass moves past each batch whatever became
of its rows, so a failing row never holds back the rows behind it.
`assistd memory reindex` embeds nothing itself: it clears the marks,
which wakes the worker, and reports the rows still waiting until none is or
the client leaves. The server is started with `--batch-size 2048 --ubatch-size 2048`,
the tokens one input may hold, ahead of `embedding.custom_args`, which
may set another count. llama-server's own 512 is too few: of 151,597
document chunks in one index, 156 came to more, up to 600 tokens.
llama-server answers an input over the count with a server error, as it
would a fault of its own, so the client tells that refusal by its
message and the row is marked and skipped like any other the server
rejects; a document chunk marked so is still found by its words. The `search` command embeds its query and ranks saved memories, transcript chunks from
earlier sessions, the files and pages those sessions touched and document chunks together, by cosine similarity and by the query's words. Messages, memories,
accesses and indexed local documents own chunks in one table, but each kind's vectors
are kept in a table of their own, so message recall never reads or ranks
document chunks.
Every vector is quantised to a byte per dimension. Every chunk also has its
words in one full-text index. All of these are one search in the store,
which is told the kinds to search and whether to rank by keyword as well
([how](search.md#how-hits-are-ranked)); `search` asks for
the keyword half. [search.md](search.md) covers the commands, what a hit
shows and what is kept of the web.
Like model requests,
embedding requests are sent only while the embedding server's
supervisor is `Ready` with a live child; a row refused in the
meantime stays pending and is embedded by a later pass.

The worker is four backlogs drained in one pass: message chunks,
memory chunks, access chunks, then document chunks. The first two feed recall
and all three are few, so every pass embeds them first and at once. Document chunks can number in the
hundreds of thousands and the embedding server takes every CPU thread it is
given, so each batch of them waits for the `DocumentEmbedding` permit
([activity and permits](#activity-and-permits)). The permit is read between
batches, so a turn waits for at most the batch in flight. Being drowsy or
asleep from idleness does not close it; the embedding server stays up in
both.

The semantic store exists from daemon start, but the
embedder sits behind an `EmbedderHandle` that is `Starting` until the
embedding server answers. The worker starts then, and its first pass
embeds every row still pending, whether written during startup or left
over from an earlier run. Semantic search, reindex and the `search`
command report "embedding is still starting" (or why it is
unavailable) until then, and per-turn context injection skips recall.

### Document extraction (`assistd-documents`)

Indexing a file starts with turning it into text, which means parsing files
the user did not necessarily write. That never happens in the daemon: with
`documents.enabled` and at least one root, the daemon runs an extraction
worker, the hidden `assistd extract-worker` subcommand, and asks it for one
file at a time over its stdin and stdout, in line-delimited JSON. A request
is a line that names the file, then the file's bytes, which the daemon has
read: the worker can open no file the user indexes. The reply is the file's text page
by page, cut at 4 MiB with a flag saying so, or a `SkipReason`: an unsupported type (a
recognised binary format, with its MIME type), binary, too large (the file, or
what an archive expands to), not decodable, needs a password, no text layer,
unreadable, extractor failed, or timed out.

Plain text, Markdown and source code are decoded with `encoding_rs`, as UTF-8
or as the encoding their byte-order mark names, and kept as they are; text
that is not valid in that encoding is skipped rather than patched with
replacement characters. A file `cat` would call binary is skipped. `.html`,
`.htm` and `.xhtml` files are rendered to text with `html2text`, headings as
Markdown headings so the chunker cuts at them. Each of these is reported as
one page holding the whole text.

A `.pdf` file is read with `pdf_oxide`, in the worker like every other
format, and answered page by page: each page converted to Markdown, and an
empty string for a page whose conversion is empty, which is what a scanned
page gives. The 4 MiB cap covers the pages together, and a file reports at
most 20,000 of them. An encrypted PDF is opened with the empty password,
which is all a file restricted only against printing or copying needs; one
that needs a real password is skipped. A page keeps its position, text or
not, so the index numbers pages as a viewer does.

Office and e-book files are zip archives of XML, read in the worker without
LibreOffice or pandoc. `.docx`, `.pptx` and `.xlsx` go through `office_oxide`:
a DOCX is one page of Markdown, a PPTX a page for each slide and an XLSX a
page for each sheet under its name, with cell values formatted as the
workbook shows them. `.odt`, `.ods` and `.odp` are read from their
`content.xml` with `quick-xml`: headings as Markdown headings, tables as
Markdown tables, a footnote after its paragraph, tracked deletions and
comments left out, a page for each sheet or slide. An `.epub` is a page for
each chapter its spine lists, in that order, each rendered as an HTML file
is. A sheet, slide or chapter with no text is an empty page. A file its
application encrypted is skipped as needing a password. The legacy binary
formats (`.doc`, `.xls`, `.ppt`) and RTF are not read.

An archive is read under three limits, so one built to expand far past its
size is skipped as too large instead of filling the worker's memory: 10,000
entries, 64 MiB for any one entry once expanded, and 256 MiB for all the
entries read from it. The sizes are counted as the bytes come out, whatever
the archive declares. A row, cell or space an OpenDocument file repeats by a
count is written out only as far as the text that is kept.

A second request renders one page of a PDF for a model to transcribe: 150
pixels per inch, or fewer when the longer edge would pass 2,048 pixels, as a
PNG of at most 12 MiB in base64. A page that shows only its background is
answered as blank and has no image: averaged over 8-pixel squares, its
lightest and darkest parts are within an eighth of the range, which a
scanner's noise stays inside and a lone page number does not. The worker has
no network, so sending a page to a model is the daemon's job.

The worker runs in `ReaderSandbox`, a bwrap profile that `assistd-tools`
builds from the tool sandbox's programs: read-only `/usr`, the merged-`/usr`
links and the few `/etc` entries a relay's quarantine has, fresh `/tmp`, `/dev` and `/proc`,
and nothing of `documents.roots`, with every namespace unshared, the network
included, and the tool sandbox's seccomp filter. A file that takes over the
worker through a parser bug has its own bytes to return and no other file's. The daemon's own image is
bound from a descriptor of `/proc/self/exe` over the path it was started
from, beside the directories its shared libraries load from. It runs in the
same capped systemd scope and under the same `prlimit` and `choom` wrappers
as a tool command, then `chrt --idle` and `ionice -c 3`, so extraction takes
only CPU and disk time nothing else wants. There is no unwrapped mode:
without a sandbox (tools disabled, bwrap missing) or without `chrt` and
`ionice`, document indexing is `Unavailable` with the reason.

The supervisor is `assistd-utils`'s `pipe_worker`, shared with the voice worker. It queues at most 64
messages for a worker's stdin; a worker that leaves that many unread is killed and restarted like one
that missed a deadline, and the call that found the queue full fails. The `Extractor` is `Starting`
until the worker's first line says it is ready, and appears in `GetReadiness`
as document indexing; a worker that writes no line within 30 seconds of its spawn is killed and counts as a failed start. A request has two minutes; a worker that misses that
is killed, the file is skipped (or the page failed) as timed out, and the worker restarts under
`RestartPolicy` backoff, as it does when it dies. The `Extractor` remembers
the file a worker exited over: a second exit in a row over the same file is
held against the file, so the supervisor restarts the worker after a second
without counting the exit toward the policy. The daemon reads no line
longer than the largest reply can be, so a compromised worker cannot grow
the daemon's memory.

### Document index passes (`assistd-core`)

A pass brings the index in step with one root of `documents.roots`. It walks
the root with the `ignore` crate, asks the store which of the files it found
have a changed stamp, sends those to the extraction worker one at a time,
stores each file's pages, which wakes the embedding worker, and finishes by removing
the root's documents it did not see. The daemon opens each file beneath its root,
through no symlink, and puts the file it opened through the path guards again, since a script
may have replaced it after the walk; page transcription reads its PDFs the same way. A file the worker skips is recorded in
`skipped_files` with its stamp and the cause, and while its stamp matches,
later passes count it under that cause without reading it. Only
`assistd documents reindex` forgets those rows. A file none of whose pages has text is
skipped as having no text layer instead of stored empty, unless it is a PDF and
`documents.ocr.model` is set; setting the model has such a PDF read again. Every PDF page without text is recorded as waiting
for transcription, model or not. Passes run over every root in turn, one at a
time: once the embedder is ready after daemon start, which is also when a
changed `[documents]` takes effect, and again whenever `DocumentIndex` is
asked for one. A stored root that `documents.roots` no longer lists is
removed with its documents at start.

The walk leaves out hidden files and directories, whatever a `.gitignore` or
`.ignore` at or below the root names (in a git repository or not), whatever a
`documents.exclude` pattern matches, symlinks, anything that is not a regular
file, files over `documents.max_file_mb`, and every file the path guards call
a sensitive read, so the index never holds a file `cat` would ask about
first. Stamps are checked 256 files to a store transaction, so a pass over a
large unchanged root holds the database's only writer briefly and seldom.

A pass removes documents only when it has seen the whole root. A root that is
missing, cannot be listed, or is empty, as the mount point of an unmounted
drive is, is skipped before its pass begins. A pass that could not list part
of the root or that shutdown interrupted
ends without removing anything, and so does one whose root has gone by the
time the walk ends. A pass whose worker is restarting, or unavailable between
the slow retries of one that keeps dying, waits for it with a warning in the log. A directory the daemon may not read does not count as
unlisted; it is a skipped file. When the worker exits over a file it is
restarted and asked again, and a file it exits over twice is skipped and
recorded like any other, so files that crash the extractor neither stop the
pass nor are tried again by the next one.

Between passes every root is watched recursively with `notify` (inotify), one
watcher per root, set up on the blocking pool before the first pass. A root's
watch and a `PathChanged` trigger's are the same `DirWatch`
(`crates/assistd-core/src/dir_watch.rs`): it follows no symlink below the
directory it is given, holds what its events add up to until it is asked,
and says why once it errs or its directory is removed or moved. The
paths that change under a root are gathered for two seconds after the first
one, then a pass held to them runs: the same walk, pruned to those paths and
the directories that lead to them, so the same files are left out; the same
stamp check and extraction; and at its end the removal of the documents at
or under those paths that it did not see. That covers a deleted file, both
ends of a rename, and a directory moved in or out, which inotify reports as
one path. A read is not a change, and a pass over changed paths is not
recorded as the root's last pass. An edited `.gitignore` takes effect for the
files it names at the next whole pass.

When the kernel's event queue overflows, or more than 65,536 paths change
under a root within one window, that root gets a whole pass instead. A root
that cannot be watched, because the user is out of inotify watches
(`fs.inotify.max_user_watches`) or the folder is missing at start, is logged
once and left to passes. So is a root whose watch fails later or whose
folder is removed or moved, after one last pass over it; the watch is not
set up again before the daemon restarts. Passes and the indexing a watch
asks for share one loop and never overlap, and a requested round goes first.

The stored documents are held to 500,000 chunks (`MAX_DOCUMENT_CHUNKS`), where
one search scans about 410 MB of vectors in about 100 ms. Once a pass counts
that many it stores no more files and reports them as skipped because the
index is full. Each pass leaves its counts in memory, per root: files
indexed, unchanged, removed, and skipped by reason.

`assistd documents status` (`DocumentsStatus`) prints those counts beside what
the store holds of each root: its documents, their chunks, and the chunks
still waiting for a vector. It also says whether each root can be listed now,
why its changes wait for a pass when it is not watched, whether the
extraction worker and the embedder run, how many chunks the index holds
of its ceiling, and where page transcription stands: how many pages wait for
the OCR model and how many it failed on, whether a run is under way, that
none ever starts while `documents.ocr.model` is unset or
`sleep.idle_to_drowsy_mins` is `0`, and why the last run stopped early. `assistd documents reindex` (`DocumentsReindex`)
forgets the skipped files, asks for a round of passes and streams the progress of the round that answers
it, which is the next one when a round is already under way; it is refused
when no worker will run, and is not held to the dispatch timeout.
`assistd search <query>` (`Search`) ranks sessions, memories, documents and accesses as
the model's `search` does, without a turn, and prints each `SearchHit` as the
line `search` lists it on; unlike a turn's search it has no context to leave
out, so it also ranks the messages of the session in progress.
`assistd documents search` and `assistd memory reminisce` are the same
request held to one kind.

### Page transcription (`assistd-core`)

A scanned PDF page has no text, only an image. With `documents.ocr.model`
set, an OCR model reads those pages, and only while the daemon is `Drowsy`:
the main model's weights are unloaded then and llama-server is still up, so
transcription never takes VRAM or time from a turn. With
`sleep.idle_to_drowsy_mins = 0` the daemon never drowses on its own, so
nothing is transcribed unless it is made drowsy by hand.

The waiting pages are a [backlog](#backlogs), woken by the write that leaves
a page waiting. A run waits for the `PageTranscription` permit, open while
presence has settled in `Drowsy`, then, with a page waiting, borrows the server for the OCR model and drains the
backlog inside the loan, in document and page order. A PDF stored meanwhile
joins the same run. The extraction worker renders
the page; a blank one is recorded as read with no text and never sent, since
the recommended model answers a blank image with a sentence about it. The
image goes to the model in one request (`PageTranscriber`): the image, then
`documents.ocr.prompt`, with no history, no tools, thinking off, greedy
sampling, at most 4,096 output tokens, and `autoload=false` so a request that
lost a race with the unload cannot load the model again. A reply that reaches
the token limit, or that ends in one unit repeated eight times or more over at
least 64 characters, is not the page's text: the page is recorded as failed
and nothing of the reply is kept. A repeated unit with no letter or digit,
such as a ruled line or empty table cells, does not count.

A page's text is stored as soon as it is read, so a wake in the middle of a
document loses at most the page in flight, which stays waiting. When a
document's last waiting page is done the pages read are cut into chunks, and
those whose text has no vector yet wake the embedding worker. Until then the transcribed pages can be read but are
not found by a search. A page is failed, and the run goes on, when it cannot
be rendered, when the worker exits over it twice, or when its request fails
with the model still loaded. A failed page is tried again when its file
changes or the daemon restarts, which is also when a changed
`[documents.ocr]` takes effect. A reading that did not fail is also kept in
`vectors.db` under the hash of the file's bytes, which the extraction worker
reports with the file's pages, and the page's position. A PDF stored later
from the same bytes, at another path or into an index built again, takes
those readings for its pages without text and has only the rest wait. A run stops with its page still waiting when
the model is gone, the model refuses three requests in a row (as one without
a vision projector refuses every page), the worker is unavailable, the store
fails, or the loan is refused (no room on the GPU, a download or load that
fails); the status keeps the reason, and the next run starts after five
minutes, or sooner when a page is left waiting, once the permit is open.

The daemon broadcasts a `DocumentActivity` whenever the root being walked or
the number of document chunks left to embed changes. It counts those chunks
when a pass starts or ends and every five seconds while one runs or some
wait, and reports none while there is no embedder to take them. The chat's
status line shows `indexing documents` during a pass, one over changed paths
included, and otherwise the chunks left to embed.

The model reaches the index through two commands that `build_tools()`
registers behind `run`: `search`, with `documents.enabled` or
`memory.enabled`, and `docs`, only with `documents.enabled`; the system prompt
then gains one line saying what `search` covers. `search [-n N] [--in <kinds>]
<query>` embeds the query and ranks past sessions, saved memories,
documents and the files and pages past sessions read, wrote or fetched in one list, both by vector and by the query's words, fusing the two
rankings ([how](search.md#how-hits-are-ranked)), so an identifier, an error message, a
name or a number is found as written. `--in` holds it to the kinds named,
`sessions`, `memories`, `documents` or `accesses` (searched with
`memory.enabled`); a kind whose setting is off is left out
of the default, and naming it is an error that names the setting. It prints
one line per hit for the `embedding.top_k` best (or `-n`, at most 20): the
kind, where the passage is, cosine similarity (`n/a` for a chunk found by its
words before it was embedded), how many other places hold the same text, and
the chunk. Where the passage is carries what the next command takes: a
session's short id and title with the message's time and role, a memory's key,
or a document's path, the page of the chunk as `page 12 of 212`, the chunk's
byte range within that page and the date the document was indexed, or, for an
access, the short id and title of the session that touched the file or page
with the call's time and `read`, `wrote` or `fetched`, the passage being the
path, or the page's title and URL. A file or a page is one line however often
it was touched, counting the other sessions that touched it. Recalled context
never ranks accesses. A message
of the session in progress is found only once its summary has replaced it.
`search --session <id> <query>` ranks the messages of one past session alone
and prints each hit between the messages before and after it, hits that share
a neighbour merged into one exchange. `docs read [--page P] [--offset N] <path>` prints the stored text
of an indexed document from a byte of a page, pages counted from 1, which is
how a PDF is read at all, since `cat` refuses binary files; a path that is not
indexed is an error pointing at `cat`, and a page past the last is one that
names the last. A read runs on into the following pages, and in a document of
more than one page each page's text follows a line naming it, `[page 13 of
212]`, which is all a page without text prints. Both fit one tool result: a
search drops the lowest-ranked hits past 8 KiB or the result cap, and a read
stops short of the cap and names on stderr the pages and bytes shown and the
command that continues.
Everything either prints follows a header marking it as
untrusted data, and both count as reading this machine, so a web request later
in the turn asks first. A search says why when it cannot run or finds nothing:
embedding is not ready, or nothing in the kinds searched matches. A relay's
quarantine has no `docs` or `search`; a sub-agent reads the inputs it was given.

### Voice (`assistd-voice`)

`VoiceManager` owns voice for the daemon's lifetime. Capture (push-to-talk
input and the continuous listener) and speech output each start as
`Readiness::Starting` and become `Ready` or `Unavailable(reason)` once the
voice worker reports how it brought up the transcriber and the voice, so voice
requests during startup or after a failed load are refused with the reason. Both
appear in `GetReadiness`, and `GetVoiceState` reports them too.

Everything that touches sherpa-onnx, cpal or rodio runs in the voice worker,
the hidden `assistd voice-worker` subcommand, so a native crash costs a restart
rather than the daemon. Once the model load settles, the daemon spawns it from
`/proc/self/exe` (always the running build, even after an upgrade replaced the
file) in its own process group with a parent-death signal, unless both voice
input and speech are disabled. The two speak line-delimited JSON over the
worker's stdin and stdout (the worker moves fd 1 to stderr so native libraries
cannot print into the pipe); audio never crosses it, only transcripts, state
and replies. The daemon holds proxies behind `VoiceInput`, `VoiceOutput` and
`ContinuousListener` that forward each call and mirror the worker's capture
state, listen phase and what it heard into the channels those traits expose.
When the worker dies, calls in flight fail (speech is dropped and the turn
carries on as text; a push-to-talk recording fails), the listener reports `Off`, capture and speech
go back to `Starting`, and the supervisor restarts it under `RestartPolicy`
backoff, resuming listening if it was on; while a restart cap is tripped both
are `Unavailable` between retries five minutes apart. The `VramLedger` counts the worker's VRAM as the daemon's own.

Push-to-talk: the daemon receives `RequestBody::PttStart` from a client
or compositor binding, opens the configured microphone via cpal, and
streams audio into a ring buffer. On `PttStop` it stops capture and
hands the buffer to a `Transcriber` (`SherpaTranscriber`: Parakeet, a
NeMo transducer, through sherpa-onnx, loaded once at startup).
Transcripts feed back into the agent loop as if the user had typed them.

Continuous mode (`MicContinuousListener`) keeps the mic open and uses
Silero VAD to chop the stream into utterances: every 160 ms it labels the
newest frames speech or not, so music and room noise never hold an
utterance open. A `WakeWordSpotter` (sherpa-onnx keyword spotting with the
GigaSpeech 3.3M zipformer, one CPU thread) checks each finished utterance
on a fresh stream for `voice.wakeword.phrase`, which is tokenized at
startup and refused there if the model cannot spell it. The `WakeGate`
admits an utterance holding the phrase, the utterance after a bare phrase
within `voice.wakeword.command_timeout_ms`, or the utterance that begins
within `voice.wakeword.follow_up_ms` of a listen-started reply ending,
speech included; only admitted audio is transcribed (from the phrase's
end, when it has one), and everything else is dropped untranscribed. A
push-to-talk press takes the mic from the listener, which drops what it
captured but has not acted on and resumes on release; it ends the voice
conversation, so no follow-up window opens until the wake phrase starts a
new one. The listener reports `ListenPhase` (`Off`, `Armed`, `Capturing`)
and a `WakeWordDetected` event on the bus. The listener keeps running
while presence sleeps, and a command wakes the model like any other query.

A session talked to by voice with no chat open ends in two stages. The
follow-up window closing is the first: the listener wants the phrase again.
`SessionLapse` times the second: `voice.session_hold_secs` after the last
user turn ends, speech included, a spoken prompt (wake word or push-to-talk) no
longer continues the active session. `TurnService` then begins a new unsaved
session for that turn (`BranchService::begin_session_for_turn`), as `/new`
does, before the prompt is saved. A chat window that is open, focused or not
(`ChatFocusSlot::open`), keeps spoken prompts in the session it shows. The
time is kept in memory, so the first spoken prompt after a daemon start
begins a new session too. With the key at `0` no spoken prompt begins one.

A cpal stream error that ends the stream (the device was unplugged) fails the
capture reading it: a push-to-talk recording errors, and the listener goes
`Off`. When listening loses the mic that way, or cannot open it, the worker
reports capture `Unavailable`, waits under `RestartPolicy` backoff for
`voice.mic_device` to be plugged in as it does at startup, then reports capture
ready, on which the daemon resumes listening if it was on.
Separately, Silero VAD (`voice.transcription.vad_enabled`) trims non-speech from
every recording before decoding. The mic stays open while replies are
spoken, so the listener hears the daemon's own TTS; outside a
listen-started reply it is wake-gated like any other speech, and the
recommended setup cancels it in the sound server. While a listen-started
reply is under way (generation and speech), speech is checked for
barge-in instead (`voice.wakeword.barge_in`):
an utterance that began during the reply is periodically transcribed and
confirmed only when most of its words are absent from the reply's recent
sentences, which rejects bumps, noise, and echo. A confirmed barge-in
interrupts the turn and its speech, and the whole utterance becomes the
next command; unconfirmed speech over a reply is dropped, never wake-gated.
Transcription runs on CUDA only when `prefer_gpu` is set and the binary
ships sherpa-onnx's CUDA libraries (`libonnxruntime_providers_cuda.so`
beside it). The recognizer is created with the provider string
`cuda:<options file>`, the file being a memfd named through
`/proc/self/fd`, whose `arena_extend_strategy=kSameAsRequested` keeps ONNX
Runtime's arena from rounding each growth up to a power of two; the fp16
Parakeet holds up to about 2.6 GB of VRAM. A GPU transcriber shares
the GPU with the model and keeps its VRAM for as long as the worker runs,
through sleep and while another process crowds the GPU.

A `RequestBody::WakeWord` carries a `WakeWordOp` (`Status`, `TestStart`,
`TestStop`). A test is a
session owned by the connection that opened it: one at a time, it pauses
the listener and has it report through `test_wake_word`,
refuses push-to-talk and `ListenStart`, and ends on stop, disconnect, or
two minutes idle. It streams a `WakeWordTest` (whether the phrase was
spotted) per utterance and `WakeWordSpeech` at each start and end of
speech; `Status` answers with `WakeWordStatus`. The user guide is
[voice/wake-word.md](voice/wake-word.md).

TTS: model output flows through a `SentenceBuffer` that segments the
stream into speakable units, each handed to `SherpaVoiceOutput`, which
synthesizes it with sherpa-onnx on the blocking pool and plays the PCM
via rodio. The voice loads once at startup on a single ONNX Runtime
thread, so it never spins on the cores the LLM's CPU layers use. Piper
(VITS) voices are phonemized by spawning `espeak-ng` per clause, which
keeps that GPL program out of the binary; Kokoro uses its own lexicon.
sherpa-onnx links as shared libraries, so a CUDA build only swaps in
the CUDA release's libraries; the `assistd` runpath finds them beside it
or in `../lib/assistd`. Before each sentence, `VoiceOutputController`
returns a `SpeakDecision`: speak it, or drop it because TTS is toggled
off or the reply was skipped. If the output device stops playing, the
wait for a reply's audio fails five seconds after that audio should have
ended, and the next sentence reopens the device. Tunables live in
`[voice.synthesis]`.

### Window manager (`assistd-wm`)

What a compositor can do differs from one to the next, so each ability
is a trait of its own: `WindowControl` (list, focus, move, resize,
layout), `Launcher` (start a program through the compositor),
`FocusReport` (which window has focus, and where it is), `Keyboards`
and `Pointers` (a keyboard, and a pointer, on the user's seat) and
`WindowPlacement`
(where a window's content is, while nothing covers it). `start`
returns an `Abilities` value holding one `Option<Arc<dyn …>>` per
ability, with the compositor's name and the display server. Code that
holds an object can call it; code that got `None` has nothing to call,
so no caller checks a flag first and no backend carries a method it
cannot perform. The [abilities table](wm/README.md#what-each-compositor-offers)
says which compositor has which.

`Compositor` is matched in two places only: `assistd-config`, which
resolves `auto`, and `assistd-wm`, which chooses what to hand out.
Everything else asks `Abilities`. A new compositor-specific ability is
a new trait and a new field there, present on the compositors that
have it.

The tools offer what is present. `wm` builds its summary, usage and
subcommand list from the abilities, and is not registered when there
are none; a subcommand the compositor lacks exits with one line naming
the compositor and the missing ability. `screenshot` picks its capture
tool from the display server and offers `--focused` when there is a
focus report.

With a focus report, the daemon reads the focused window at the start
of each turn (title + class + workspace) and folds it into that turn's
user message, inside a delimited context block labelled as untrusted,
so the model knows what you're looking at. Titles are
application-controlled (a web page sets its tab's title), so they are
flattened to one bounded line and any copy of the block's delimiters
inside them is neutralised before the text reaches the model.

The i3 and Sway backends keep one command connection and one event
stream under a supervisor that reconnects with backoff. While it is
down, their calls fail with `WmError::Disconnected` and the tools say
the compositor is not connected.

i3's tree names no process, so its backend asks the X server for the
process of each window it lists, through the X-Resource extension,
which the server answers from the client's connection. A window keeps
`pid: None` when the server cannot be asked.

`Keyboards` and `Pointers` are the abilities no compositor is named
for: `start` asks the display server. On Wayland both are present when
the registry advertises both `zwp_virtual_keyboard_manager_v1` and
`zwlr_virtual_pointer_manager_v1`, and neither when it advertises one
alone. The Wayland client is behind the `wayland` feature, which links
`libxkbcommon`. A Wayland session left without them, as GNOME's and
KDE's are, has `Keyboards` alone when its desktop portal offers
`org.freedesktop.portal.RemoteDesktop` at version 2 with a keyboard
among its device types; that is behind the `portal` feature. On X11 `Pointers` is present when the server has the
XTEST and XKB extensions, and `Keyboards` when `xkbcomp` is installed
as well. The X11 client is `x11rb`, behind the `x11` feature, which
the `i3` feature takes.

On Wayland `Keyboards::keyboard` opens a connection of its own and makes one
`zwp_virtual_keyboard_v1` on the first seat the compositor lists,
which is the user's. A `Keyboard` types a text or strikes one `Chord`
(ctrl, alt and shift with one key; the logo key is left to the
compositor's bindings). Each key is its modifiers, a press, a release
and the modifiers cleared, sent together, so no key is ever held
between two sends and none is left down when a call is cut off.
Dropping the keyboard destroys the device.

The device starts on the seat's own keymap, read from `wl_keyboard`
and inverted with `xkbcommon` into a table from keysym to key,
modifiers and layout; where the seat has no keyboard the keymap is the
system default. A chord is always struck in the seat keymap, so
ctrl+c is the key the user's layout has it on. A text the layout can
type goes the same way. For one it cannot, the device uploads a keymap
written for the text: its characters, one a key, on the 47 keys that
type characters on a PC keyboard, so that an app looking at the key
instead of the character never sees a Tab or an Escape. A longer text
goes through several such keymaps. The private keymap stays loaded for
the texts that follow, and the next chord puts the seat keymap back.
`type_text` asks its caller before each key whether it may still be
sent, and returns how many were.

On X11 a keyboard is a connection to the server, and its keys go out
through XTEST. They reach a window through the server's core keyboard,
so there is no device with a state of its own: the modifiers held, the
locks and the layout are the user's. Each call reads the server's
keymap as text (`xkbcomp $DISPLAY -`) and waits for the keyboard to be
at rest, with no key down and no modifier latched. The key for a
character is found by trying the keymap against the modifiers the
server reports locked and the layout it is in (`xkbcommon`), so with
Caps Lock on shift is held for a lower-case letter and not for a
capital. Only the active layout is typed in and the layout is never
switched: a character it has no key for fails as untypable before
anything is sent. A chord that holds ctrl or alt is looked up as if
Caps Lock were off, since shift held to undo the lock would make it
another shortcut. The modifier keys are the ones the keymap says hold
one modifier while down and leave nothing behind, which a lock key
does not. Before each key the server is asked again, and the key goes
out, its modifiers pressed and released around it in one write, only
while the keyboard is at rest in the state its key was chosen for: a
letter sent while the user holds a modifier would be struck with it,
and run the binding their window manager has on the two. A call that
finds the keyboard in use for two seconds fails with
`WmError::KeyboardInUse`.

Through the portal a keyboard is a RemoteDesktop session, opened for
a keyboard alone on a D-Bus connection of its own, and the libei
socket the session hands out. The desktop asks the user in its own
dialog when the session starts; the daemon has no window, so the
dialog has no parent. The restore token the portal answers with is
kept in `$XDG_STATE_HOME/assistd/remote-desktop-token`, mode `0600`,
and sent with the next session, which then starts with no dialog.
The portal is what honours a token: one the user has revoked brings
the dialog back, a no to it removes the file, as does a dialog left
unanswered for two minutes, and both fail the call with
`WmError::Declined`. Dropping the keyboard closes the connection,
which is what ends the session and takes the desktop's sharing
indicator away; a session the user ends from that indicator fails the
next send.

The socket is read with `reis` for the wire format and the handshake
alone; the seat, its devices and their state are followed in
`portal::link`, and events are taken in before each key, not by a
task. The keys reach the focused window through the compositor's own
seat, so as on X11 the modifiers, the locks and the layout are the
user's. mutter reports them when the device is made and whenever they
change, and a key is chosen and sent as on X11: from the keymap the
device came with, for the reported state, while no modifier is held,
or `WmError::KeyboardInUse` after two seconds. A character the layout
has no key for is untypable there. KWin reports the state only when
it changes, and never the locks a session starts under, but its seat
has a text device (`ei_text`): a character goes through it as UTF-8,
which KWin types whatever the layout and the locks, and only Enter,
Tab and chords go by key.

A pointer on X11 is a connection too, and the pointer it moves is the
server's core pointer, the user's. A click is a motion to the position
on the root window, a press and a release, sent in one write with no
wait between them, so the button is never down when a call is cut off
or the daemon stops. A notch of the wheel is a press and release of
button 4 to 7, each press delayed four milliseconds by the server
itself (XTEST's own delay), since an app reads notches with no time
between them as fewer. Before a write the server is asked for the
buttons and modifiers held: a click sent while the user holds a button
releases it for them, and one sent while they hold a modifier arrives
with it. A call that finds the pointer in use for two seconds fails
with `WmError::PointerInUse`, with nothing sent. A grab of the pointer
is not looked for. GTK 3 and GTK 4 hold one for as long as a menu of
theirs is open, so a pointer that waited for none could never choose
from a menu it opened, and the server does not say whose a grab is.
Under another program's grab the click goes to that program, at a
position outside its windows, which closes its menu as the user's own
click there would.

`WindowPlacement` on i3 takes the rectangle of a window's content from
i3's tree and asks the X server whether the window shows whole. The
tree cannot say: it lists no menu, launcher or notification, and in a
tabbed or stacked container the tab behind has the rectangle of the
one in front and is mapped like it. The server's children of the root
window are its stacking order, bottom to top. A window is covered when
a mapped child of the root above its own frame shares a pixel with its
content and was made by another client; one its own client made, a
menu it opened, is part of what the app shows. The cover is reported
as the i3 window its frame holds, or as an unlisted one. A window that
is unmapped has no placement, and neither has one that reaches past
the screen, where a capture would be cut and a click would land on the
edge.

### Accessibility (`assistd-accessibility`)

GTK, Firefox and Chrome publish what a window shows as a tree of nodes
on the AT-SPI accessibility bus, and take actions there.
`assistd-accessibility` is the client of that bus. `apps` lists the
registered apps, each with the process id of its bus connection, which
is what joins an app to a compositor window. `windows` reads an app's
top-level windows, and `tree` walks one app or one window. A node is
its role, its name, its states, the names of its actions, and which of
`Text`, `EditableText` and `Value` it offers. Positions are not read:
on Wayland an app reports them relative to its own window, offset by a
margin that differs per toolkit.

The walk is depth first, bounded by a node cap and a deadline that the
caller sets. The tree it returns says which of the two stopped it, and
how many nodes it left out because reading them failed. The calls for
one node are sent together, so a node costs one round trip, or three
when it has actions. Action names are asked for one by one, because
Firefox answers the call for all of them with placeholders.

`do_action`, `grab_focus`, `set_text`, `text` and `embedded` take the
reference a tree gave for a node. `embedded` reads the node's
`Hypertext` interface: the nodes that stand inside its text, each with
the position of the one placeholder character that stands for it. Before each, the node is asked whether it is
still there and has the interface, so a node the app has discarded
fails with `AccessibilityError::NodeGone` and the caller knows to read
the window again. Toolkits report a node that has gone in three ways:
the ATK bridge answers `UnknownObject`, GTK 4 answers `UnknownMethod`,
and Firefox keeps answering for an element its page removed, with the
`defunct` state set. All three read as gone.

The session bus gives the address of the accessibility bus
(`org.a11y.Bus GetAddress`) and holds the session's switch, which
`session_enabled` reads (`org.a11y.Status IsEnabled`). A supervisor
keeps both connections and reconnects with backoff; while it is down,
every call fails with `AccessibilityError::NotConnected`. A call waits
five seconds at most for an app that has stopped answering.

The daemon starts the client only with `tools.ui.enabled`, for the `ui`
command.

### Reading and pressing a window (`ui`)

`ui` is a command of a sub-agent's `run`. With `tools.ui.enabled` (off by
default) the `RelayPolicy` holds what the command is built from (`UiParts`),
and each sub-agent whose spec lists `ui` gets a `UiCommand` of its own over
its `StepGate`, so every prompt it raises is a `ConfirmSource::Relay` that
shows the sub-agent's task. The built-in `desktop` spec lists it, and so may
an agent file. The main agent, its fork and a planning turn have no `ui`:
what a window shows is long text the user did not write, and the history
that holds the user's memories gets a report of it, not the text. The main
agent's prompt says so and sends work in a desktop app to `desktop`, with a
brief that names the app and the goal. It reads and acts through the accessibility bus, which
works the same on every compositor. Where the compositor has the
`Keyboards` ability it also types, and its help lists `type` and `key`
only there.

`ui` acts as the user, outside the sandbox, so the user grants each app
before its windows are read. The first `ui tree` of an app in a turn
asks through the confirmation gate, with the window's title and the
app's name as `ui windows` shows it. A yes covers every window of that
app for the asking agent until its turn ends (the grants are kept on
its `TurnContext`, beside the element numbers), and "always" saves the
app's name in `approved_app_windows.toml`. The request is
`Unattended::AppWindows`: no permission mode approves it and the safety
judge is not asked, a task run parks on it unless the app is one of the
task's `allowed_apps`, whatever apps are saved, and the grant a headless
turn's user gives a plan that names the app (`PlannedAction::AppWindows`)
covers it. An app that gives no name is asked about on every read.
Nothing asks again after the grant, whatever is pressed. Listing the
windows asks nothing, and an acting subcommand takes a number that only
a granted `ui tree` of this turn gave out.

Some windows are never read or acted in, granted or not: a terminal, a
window that holds one, and a prompt that collects one of the user's
secrets. A terminal is known in three ways:

- **By its app's name** (`assistd_wm::is_terminal_class`).
- **By its process.** The process of the window, or one below it that
  runs the same executable, as the helpers of an Electron app do, has
  the master side of a pty open. All windows of such an app, an editor
  for one, are refused until its last terminal is closed.
- **By what the window shows.** Its tree has an element that is not
  hidden, as one in a background tab is, and either has the role
  `terminal` or is the input of xterm.js, which `assistd-accessibility`
  gives that role by its CSS class: a web page with a shell. The tree
  is read for this by `ui tree`, `look`, `click` and `scroll`, and
  before `type` and `key` send, once the window has the focus.
  Where nothing tells which of its app's trees is the window's, as with
  two browser windows of one title, `look`, `click` and `scroll` read
  each it may be, at once, and refuse when any holds a terminal or
  cannot be read.

The process and the tree are checked after the last prompt the command
waits on, so a terminal opened while the user was being asked is seen.

What this does not see is a terminal in a web page that is no xterm.js
and has no role, and one the walk did not read; when the walk left
anything out and nothing it read has the focus, `key` sends nothing.
Nor does it see a web page's terminal in a browser that publishes no
tree: `look`, `click` and `scroll` work on it, while `type` and `key`
need a tree and send nothing. Refusing it would refuse every browser
without accessibility, which `look` is for.

A secret prompt is known by what its app's name holds (a polkit agent,
a pinentry, the prompter of a keyring or a wallet, an askpass, a
graphical sudo), and a `zenity` or `kdialog` by an option on its command
line that asks for a password or hides what is typed. `ui windows` lists
a window known by its name or its process as not readable, and `ui tree`
refuses each of them in one line.

Nothing `ui` does is open to a sandboxed command. The accessibility bus
is a socket in the user's runtime directory, and whatever connects to it
can read and press in every app on it; a sandboxed command has an empty
`/run` of its own and no Unix sockets.

`press`, `focus`, `set`, `type` and `key` do nothing while the user has a prompt of
the daemon to answer. Every `ConfirmRouter` counts its confirmations,
plan reviews and questions in one `OpenPrompts` for as long as each
waits, a task run's parked prompt and a spoken one included, and an
action waits until the count is zero. If the tool deadline or the
turn's end cuts the wait off, the result says a prompt was open.

`ui windows` lists the windows as an id, the app, whether a tree can
be read, and the title. Where the compositor lists windows with their
process ids (Sway, and i3 through the X server), the list is the
compositor's and the id is the one `wm` uses; a window is joined to the frame of the app in the same
process: the only frame when the process has that one window, else the
one frame whose name is the window's title. Where it does not (every
session without window control), the list is the frames the apps
publish, and an id is `<pid>:<index>`.

Whether an app publishes a tree depends on how the session and the app
were started, and an app that publishes none is simply absent from the
bus. So the tree column of a window that cannot be read is `no:` and
the most likely cause, one of five, tried in this order:

- **Never read.** A terminal, an app that runs one or a secret prompt,
  as above.
- **Started without `--force-renderer-accessibility`.** The process's
  executable has `chrome_100_percent.pak` beside it, which every
  Chromium-based app has, its command line in `/proc` lacks the flag,
  and it has no frame or a frame with next to nothing below it. Such an
  app registers on the bus with the session's switch on and still
  publishes no page.
- **Accessibility is off for the session.** No app of the process is on
  the bus and `org.a11y.Status IsEnabled` is false.
- **Started before accessibility was on, or has none.** No app of the
  process is on the bus though the switch is on. An app reads the
  switch once, as it starts. A game or another program with no toolkit
  accessibility looks the same from outside, so the line names both.
- **Its app lists no window with this title.** The app is on the bus
  and the window could not be joined to one of its frames.

`ui tree` and `ui key` refuse such a window with the same words. The
list ends with a line that counts the windows a change of setup would
make readable and names `ui setup`. Where the list is the frames the
apps publish, a window that publishes nothing is not in it, and the
closing line says so when the session's switch is off.

`ui setup` prints the state as a whole: the session's switch, how many
windows can be read, and the others under their cause, each cause with
the one change that fixes it and what the change costs. With the
switch on, what every app shows can be read over the bus by any
program the user runs, which is the cost it names for it; for an app
the user has closed it also offers `ui open`, which needs no switch.
It changes nothing itself, and the daemon never sets the switch. The
report ends with the holder's part: none of the changes is its to
make, it says which window, what is missing, the change and the cost
to whoever set its task, and it never closes or restarts an app. The
`desktop` prompt has the same rule among the things it stops and asks
about, and the main agent's prompt has what follows: tell the user in
plain words, give them the command for the session's switch and do not
run it (a sandboxed `bash` cannot reach the session bus in any case),
offer to add a flags-file line with `write` and add it only on a yes,
and close or restart no app of theirs unless told to.

`ui tree <window>` walks the window's frame, to 6,000 nodes or five
seconds, and prints one line for each element that is in the window
and either has a name, has a pressing action of its own, or is editable:

```
window 6 (firefox): Order form — Mozilla Firefox
29 entry "Name" = "Dana Whitlock" [editable, focused]
33 check box "Gift wrap" [checked]
37 button "Send"
38 button "Cancel order" [disabled]
42 paragraph "Nothing sent yet"
scrolled out of view:
47 link "Terms of sale"
```

An element is in the window when it is `showing`, or when it is only
`visible`, inside a document that is showing and in no menu: Firefox
leaves what a page has scrolled out of view `visible`, as it does its
own closed menus, which no document holds, and the options of a closed
drop-down, which take no press. The elements out of view are listed
after the rest, under their heading, so they are the first to go when
the listing does not fit; `press` acts on one as on any other, with no
scrolling. A field's line holds the text read of it, up to 120
characters; a password field's does not. An unnamed container whose
only action passes the click to the element around it gets no line,
and neither does an element with no action of its own that has the
name of an acting element around it, inside it or beside it: the label
GTK puts inside each button, the list item a web page puts around each
link of a list. A web form's labels stay, since a click on one acts.
Firefox names no paragraph: a page's prose is the text of unnamed
elements, in which each link or other element inside stands as one
placeholder character. So an element that is in the window, has no
name and holds text that is not a field's content is named by that text, read for all such elements within three seconds,
each placeholder replaced by the text or the name of the element it
stands for. Which element that is comes from the app, through
`embedded`, and not from the order of the elements inside: Chrome lists
its pieces of plain text as elements too, so the two orders differ. A
placeholder the app names no element for is left out. The element
stays unnamed when none of the text is its own (a container of
paragraphs, a `|` between two links) and when the element around it or
one inside it already has the text as its name. `ui text` prints an
element's whole text the same way. The states named are the ones that change what
can be done; `disabled` is an element to act on that is neither
`enabled` (Firefox) nor `sensitive` (GTK). The listing is held to the
room one result has under `tools.output` and ends by saying how many
lines did not fit, and whether the walk stopped at a bound.

The numbers are the turn's, one count per agent, kept on its
`TurnContext`. An element keeps its number for as long as it is
listed, and a number works only while its element is in the latest
`ui tree` of its window: one from an older listing, or one whose
element the app has discarded, exits with a hint to read the window
again. So `press`, `focus`, `set` and `text` take a number and no
window. `press` does the first of the element's actions that an app
names for a press (`click`, `press`, `jump`, `check`, ...): a GTK label
has eight actions and none of them is one. `set` reads the text back,
because Firefox accepts the call and changes nothing, and says so when
the element holds something else.

`ui type <n> <text>` gives the element the focus through the bus, then
types the text with a keyboard on the user's seat; `ui key <window>
<chord>` strikes one chord where the focus is in a granted window.
Firefox and Chrome take text in a page's field only this way. `type`
refuses an element that is not `editable` now, before anything is
asked or sent: a number that names a button by mistake would
otherwise put the text wherever the focus was.

The seat is the user's own, and a key goes to whichever window has the
focus, so four things hold beside the app's grant. The user is asked
before an agent's first send of a turn, in a request that is
`Unattended::Never` with nothing to save: no permission mode and no
plan's grant answers it, and a task run parks on it. The yes makes the
agent's keyboard, kept on its `TurnContext` until its run ends.

A compositor matches its key bindings on a virtual keyboard's keys
before any window gets them, so a chord can run what the user bound to
it. The user is asked, in a request of the same kind that shows the
chord, before each shortcut the agent has not struck in the turn:
`Chord::is_shortcut`, a chord that holds ctrl or alt or strikes a
function key. A key that typing strikes is not asked about. The user is
asked because the compositor cannot be: Sway has no call that lists
its bindings, and `GET_CONFIG` returns the main file as written,
without its includes or what `bindsym` added since.

Before every key, the target must have the focus, and two reports must
agree that it has. The window's own `active` state on the accessibility
bus is one, which Firefox and GTK set only while the keyboard is
theirs. The compositor's `FocusReport::keyboard_focus` is the other,
where there is a focus report: it is asked of the compositor on every
call (Sway reads the tree; the snapshot its events keep does not move
when something that is no window takes the keyboard), and it must name
the window (Sway, i3) or its process (Hyprland). No focused window means
no target has the focus. A launcher on a layer-shell surface fails
both reports, and an X11 override-redirect window, which Sway's tree
does not show, fails `active`. On i3 a launcher or a screen locker
takes the keyboard with a grab, and XTEST keys go to whoever holds it;
i3's tree goes on showing the window as focused, and the window's
`active` state drops for as long as the grab lasts, in Firefox and in
GTK 4, so the two reports together still stop the send. GNOME and KDE
give no focus report, and KWin's Overview takes the keys while the
window under it stays `active`. A keyboard through the portal
therefore names the process at the other end of its socket
(`Keyboard::compositor_process`), which is the compositor, and
nothing is sent while that process has an active window of its own on
the accessibility bus, other than the target: gnome-shell's stage is
one while its overview or a dialog of its own is open, and KWin's
overview is one. KWin joins the bus when the session's accessibility is
switched on, without a restart, and stays on it if the switch goes off
again; gnome-shell is always there. While the compositor is not on the
bus it cannot be asked, so nothing is sent and the error gives the
command that turns the switch on. Nothing is sent either when the
process at the other end of the socket cannot be identified.
These states follow the focus by a few milliseconds, so one key can
still go astray. A text stops at the first key that would
go elsewhere, and the result says how many were sent. And the focus is
the user's to have back: where the compositor moves focus on request,
the window is focused for each send and the window that had the focus
before the first one is focused again when the agent's run ends, after
its keyboard is destroyed. Where it does not, the send waits fifteen
seconds for the user to focus the window, then fails.

On Sway the agent has a seat of its own (`OwnSeat`), and `type` and
`key` send from it unless the call says `--seat shared`. The backend
makes the seat with the one `seat` command the daemon ever sends, at
start, and binds a virtual keyboard and a virtual pointer to its
`wl_seat` for as long as an agent's run holds them, one run at a time.
The seat's focus is not the user's, so the first send asks nothing
beside the app's grant; a shortcut is still asked about, because Sway
runs its bindings on that keyboard's keys too. The pointer gives the
window the seat's focus by moving into it, or by a click on its left
border where motion does not, and never by a click inside it. `[con_id]
focus` is not used: it moves the user's focus.

Any later `seat` command has Sway sort every device again, the virtual
ones onto the default seat, where a key would go to the user's focused
window. So before every key the backend reads `get_seats` and sends
only while each seat holds the devices it held when the agent's were
made and the agent's seat has the window focused. An app that does
not know the seat (one started before the seat was made, as a rule)
gets the focus and no key, and no report says so: `type` reads the
element's text back after the first stretch of plain text, and fails,
naming the shared seat, when nothing changed.

`ui look <window>` attaches a capture of one window, for a window with
no tree and for what a tree does not list. It is offered where the
compositor has `WindowPlacement`, which gives the rectangle of a
window's content and the extent of the layout, and only for a window
that an output shows with no other window over any of it: the capture
holds nothing of another window, whose app the user may not have
granted. The gates are those of `ui tree`: never a terminal, a window
that holds one or a secret prompt, the app's grant, and a refusal in one line when the
model has no vision encoder. `grim` captures the rectangle, or
`maim -u` on X11, which leaves the pointer out as `grim` does, and the
rectangle is read again after the capture and must not have changed.

The image is always 1000 pixels square: the capture is scaled so that
its longer side is 1000, put at the top left, and the rest filled with
grey. The model gives a position now in pixels of the image and now in
thousandths of a side, sometimes one on each axis; in a square of 1000
the two are the same number. `ui click <window> <x> <y>` and
`ui scroll` take such a position, and one in the grey is refused; they
are offered where the compositor has `Pointers` as well. The
result of `look` says
where the window ends in the image. A position holds only for what the
agent saw: the window must have been looked at in the turn
(`LookedWindows` on the `TurnContext`) and be the size it then was. Both wait on an open prompt as `press`
does. The pointer is the one on the agent's seat where there is one,
and Sway checks that the seat's devices have not moved before each
use. With `--seat shared`, and where there is no such seat, it is a
virtual pointer on the user's seat, which moves the user's pointer and
focus: the user is asked once in a turn, in a request that is
`Unattended::Never`, and the window focused before the first use has
the focus back when the run ends. No key reaches a window with no
tree, since `type` and `key` check the focus against the tree.

`ui open` launches as `wm open` does, behind the same confirmation and
approvals, and on Sway onto an output of the agent's own unless the
call says `--output user`. With `tools.ui.enabled` both put
`GNOME_ACCESSIBILITY=1` and `QT_LINUX_ACCESSIBILITY_ALWAYS_ON=1` before
the `exec` of the launch line (`LaunchEnv::Accessible`), so an app the
daemon starts publishes its tree whatever the session's switch says,
and the prompt shows the line as it runs. `HeadlessOutputs::create` adds a headless
output, reads its name back and sets its size; the launch runs behind
an `assign` and a `for_window` move that match the shell which becomes
the program, since a user's own `assign` wins over the first. The
output is the run's, kept on its `TurnContext`, and removed when the
run ends or is cut off: a dropped `HeadlessOutput` queues its name for
the backend's removing task, which asks each window on the output to
close (`kill`), waits up to three seconds for them to go, and unplugs
it. A window still open then moves to another output with Sway.

A send waits on an open prompt as `press` does. A call cut off while
it types leaves a note for the model that some keys may have arrived.
`assistd interrupt` sends `InterruptTurn`, so the user can bind a
compositor key that stops the typing from any window.

What a window shows is the app's or the page's text, not the user's.
A name, a title and an element's text are flattened to one line, cut,
and passed through the chat-template token neutraliser; a quote inside
a name is escaped so it cannot end the name. Every call records a host
read on the turn, as any command does, and a call on a window reports
`Access::Viewed` with its app and title. A sub-agent that holds `ui` always
has a `HostReads` (`Permissions::app_windows`), so a run that called it saves
its answer among the relays that read this machine, and a `relay` call that
names such an agent counts as a read for its caller.

### MCP (`assistd-mcp`)

External tool servers configured under `[[mcp.servers]]`, spoken to
through the `rmcp` crate. A `command` entry is a child process the
daemon spawns in its own process group, with a scrubbed environment,
and speaks MCP to over stdin/stdout. A `url` entry is a remote server
reached over Streamable HTTP with the entry's static `headers` on every
request; its `Mcp-Session-Id` lasts until the server answers 404, which
ends the session like a dead child. Discovered tools are wrapped by
`McpToolAdapter`, which implements `Tool` over the discovered schema,
and added to the
`ToolCatalog` the LLM's tools come from, under the name
`mcp__<server-name>__<tool-name>`. Servers start concurrently in the
background; each one's tools are offered from the next turn after it
connects, since every turn takes its own snapshot of the catalog. A
server that fails to start or to list its tools is retried with the same
backoff as restarts, and is reported as unavailable, with its last error,
in `GetReadiness` and `GetCapabilities` until an attempt succeeds. One
whose sandbox cannot be laid out as configured (a command that is
missing, not executable or outside what the sandbox shows, a granted
path that does not exist or lies in assistd's own directories), or that
answers 401 or 403 ("needs authorization"), is not retried. Shutdown cancels pending
retries. Each call asks the user first until that tool is "always
allowed". Like every tool's, their text results are
held to the `[tools.output]` cap by the registry, spilling overflow to
`<registry-name>-<n>.txt`.

A stdio server runs in `ServerSandbox`, a bwrap profile that
`assistd-tools` builds from the tool sandbox's programs; there is no
unwrapped mode, and without a tool sandbox no server starts. It has what
a relay's quarantine has (read-only `/usr`, the merged-`/usr` links, the
certificate, resolver and loader entries of `/etc`, fresh `/tmp`, `/dev`
and `/proc`, its own user, PID, IPC and UTS namespaces) plus
`/etc/hosts`, `/etc/nsswitch.conf`, `/etc/passwd` and `/etc/group`, and
the same seccomp filter, capped systemd scope and `prlimit` and `choom`
wrappers as a tool command. `$HOME` and the working directory are
`$XDG_DATA_HOME/assistd/mcp/<name>`, created mode 0700 and bound
writable, so a server keeps its own state and package caches and sees no
other server's. The entry's `read` and `write` paths are bound at their
own paths, parents first, from their symlink-resolved targets. The
daemon's socket and its config (the directory of the loaded config
file), data, state, cache and runtime directories are never shown: a
grant that resolves inside one is refused, and one that holds any gets a
tmpfs over each directory and `/dev/null` over the socket, mounted after
the grants and before the home, which lies in the data directory. A
missing one under a writable grant is covered too, so the server cannot
create the token file ahead of the daemon. Each grant's bind is followed by
a read-only bind over every path in it that a task watches, as the home's
is, since only a run of the watching task may change one. The command is looked up on
the daemon's `PATH`, which the server keeps, and must lie under `/usr`,
the home or a grant; nothing under the real `$HOME` is bound for it,
since the directory of a command may be `$HOME` itself and a runtime
needs more than its `bin`. The environment is the tool sandbox's (locale
and terminal variables) with `SHELL`, `PATH`, `HOME` and the entry's
`env`, which travels in the process environment and never on bwrap's
command line. The network namespace is shared unless the entry sets
`network = false`; a networked server is spawned from the thread
Landlock bars from abstract Unix sockets, as `--share-net` commands are,
and on a kernel without Landlock scoping only `network = false` servers
start. node, npx and python start and spawn children with `AF_UNIX`
refused.

When a server's process or session ends, its process group is killed
at once, and the next call to one of its tools starts it again. Restarts
follow exponential backoff, counted from when the session ended; a call
inside the backoff fails with a "server unavailable" error instead of
waiting. Calls that arrive while another one is restarting the server
wait for that restart, and shutdown abandons a restart in progress
instead of waiting for its handshake. The daemon never blocks
on a slow MCP server: the handshake and each call are bounded by that
server's `request_timeout_secs`, and a timeout surfaces as a structured
error to the model. Each message is capped at 64 MiB, whether a stdio
line, an HTTP body or one SSE event; an oversized reply fails that call
and leaves the session up. A tool listing is read a page at a time and
stops at 128 tools, 128 KiB of descriptions and schemas, or 128 pages. An
HTTP server that answers the handshake with protocol 2026-07-28 is
refused, because `rmcp` keeps every listed schema at that version. HTTP redirects are followed only within the
configured origin, and logs name a remote server by its origin alone.

An `auth = "oauth"` entry also sends an OAuth 2.1 bearer token. At
connect the daemon discovers the authorization server from the MCP
server's metadata and loads the server's token from
`$XDG_STATE_HOME/assistd/mcp-tokens.json` (mode 0600, replaced
atomically). Each entry there is keyed by server name, URL and
configured client ID, so changing any of them leaves the old token
unused. The token is refreshed ahead of expiry and once when the server
answers 401. A server with no token, a rejected refresh, or a 403
`insufficient_scope` is marked "needs authorization", with the scopes it
asked for, and every later call fails at once without reaching it. A
refresh that fails in transit is retried on the next call. Without a
`client_id` the client registers dynamically; an authorization server
that offers no registration fails with an error naming `client_id`.

The daemon runs the sign-in itself, since only it holds the token
store. `McpLogin` binds a one-shot listener on an ephemeral port of
`127.0.0.1`, builds the PKCE authorization URL with that redirect, and
sends it back as `McpAuthorizeUrl`; `assistd mcp login` prints it and
opens it with `xdg-open` through an owner-only file that forwards the
browser there, which keeps the URL and its `state` out of every command
line. A request to the callback path with a `state`
other than the one in the URL is answered 400 and ignored; the first one
echoing it ends the flow and has its code traded for tokens. The listener
closes after that request or five minutes. The server is then stopped,
its tools withdrawn from the catalog, and started afresh, and the reply
reports its state once the first start attempt settles. `McpLogout`
stops the server and withdraws its tools, revokes the token where the
authorization server that issued it is still the one discovered and
advertises an RFC 7009 `revocation_endpoint`, and deletes it either way.
Core reaches the servers for both through the `McpAccounts` trait, which
the binary implements, and answers `McpStatus` with each server's
transport and state, including "needs authorization".

### Web search (`assistd-search` ↔ SearXNG)

`web search` goes through a private [SearXNG](https://docs.searxng.org)
instance the daemon runs as a child process when `[search] enabled =
true`. It needs no GPU, so it starts as soon as the socket opens rather
than waiting for the model, and runs under the same `ChildServer`
supervisor as the llama-servers: health probe on `GET /healthz` (checked
against `/proc` listener ownership, and repeated while ready to catch a
hung server), restart with backoff, and a degraded
state after repeated failures, in which it is retried every five
minutes. A `search.command` that is not on `$PATH` fails at once instead
of going through the restart attempts.

Each launch writes a fresh `settings.yml` (mode 0600, under
`$XDG_RUNTIME_DIR/assistd/searxng/`) that loads only the engines in
`search.engines`, enabling each even if SearXNG ships it disabled,
with API keys read from each engine's `api_key_file`. It turns off the
limiter, image proxy and public-instance mode and enables the JSON
format. The bind address, port, settings path and a random per-launch
secret are passed as `SEARXNG_*` variables. The rest of the instance's
environment is cleared down to `HOME`, `PATH`, `SHELL`, `TMPDIR` and the
locale and terminal variables, so it never picks up settings from
elsewhere and holds none of the session's tokens, agent sockets or
proxy settings.

Readiness is reported as the `web search` component of
`EventBody::Readiness`: `starting`, `ready`, or `unavailable (<reason>)`.
`SearxngClient` checks it before every request, so a search while the
instance is starting or restarting fails at once with a message the
model can act on rather than waiting on a dead port. Results come back
from `GET /search?format=json` and are printed as TSV hits for the model
to pick from and read with `web fetch`.

SearXNG answers a query holding an external bang (`!!<name>`) with a
redirect to the bang's site rather than with results. No client for a
server on this machine follows redirects, so the daemon never requests
that URL: the search fails and tells the model to drop the `!!` word.

The instance has no authentication, so it binds only `127.0.0.1`.
`web fetch` never fetches loopback or other non-public addresses, so
the model cannot reach the search port through it, and sandboxed `bash`
has no network unless `--share-net` is set; in practice only the
daemon's own client talks to SearXNG.

A device on the LAN can hold a global IPv6 address, so an IPv6 address also
counts as non-public when the kernel's route table reaches it without a
gateway. Routes over a point-to-point interface, such as a WireGuard tunnel,
never have a gateway, so of those only the machine's own addresses count.
With no readable route table every IPv6 address is non-public.

## Data flow: end-to-end query

A walk through "what files changed this week?" typed into `assistd chat`:

1. **Client.** The chat constructs a `Request` with an `id` and a
   `RequestBody::Query { text, attachments: [], plan }`, dials
   `$XDG_RUNTIME_DIR/assistd.sock`, writes the JSON line, and reads
   `Event` lines until `Done`, keeping the write side open to answer
   confirmation prompts with `RequestBody::ConfirmResponse` and questions with
   `RequestBody::AnswerQuestions`.

2. **Socket server** ([`crates/assistd-core/src/socket.rs`](../crates/assistd-core/src/socket.rs)).
   Parses the request and hands it to `AppState::dispatch` with the
   connection's `ConfirmRouter` in a `TurnContext`. `dispatch` routes
   each request family to the service that owns its state (`TurnService`,
   `TaskService`, `VoiceService`, `BranchService`, `McpService`,
   `StatusService`, and `MemoryStack` for the memory requests); a `Query`
   goes to `TurnService::handle_query`, which waits in
   [the queue](#the-queue) for the main lane, so concurrent queries
   run one at a time. Every event a handler produces goes through an
   `EventSink`, which publishes it on the events bus before handing it
   to the client, so a slow client never delays subscribers.

3. **Agent** ([`crates/assistd-core/src/agent.rs`](../crates/assistd-core/src/agent.rs)).
   The handler builds the main `Agent` from the daemon's `AgentHost` (the
   backend, health probe and tool deadline every user turn, task run,
   planning turn and sub-agent shares) and the main agent's definition,
   and calls `run()` with the turn's `TurnContext`, which every
   tool call receives: it carries who answers the turn's prompts, who
   watches its relays, the lane a task run gives up on request, and whether
   the turn's history has read this machine. A
   `TurnDriver`, the same one a task run and a refine's planning turn
   use, persists the agent's events and sends them to the sink.

4. **LLM step** ([`crates/assistd-llm/src/completion/client.rs`](../crates/assistd-llm/src/completion/client.rs)).
   `LlamaClient` POSTs `messages + tools` to llama-server with
   `stream: true`. SSE deltas come back; text tokens propagate as
   `EventBody::Delta`, tool calls accumulate until the stream closes.

5. **Tool dispatch.** llama-server emits a `run` call with arguments
   `{"command":"git log --since='1 week ago' --name-only --pretty="}`.
   The agent emits `EventBody::ToolCall`, hands the args to `RunTool`,
   which parses the command line and dispatches to `BashCommand`.
   `git` is on neither the read-only nor the edit list, so the script
   is unvetted and the user confirms it first, every time: `git`
   runs what a repository's config names, so it is never offered
   "always allow".

6. **Sandbox.** `BashCommand` invokes the bubblewrap sandbox: a
   read-only root with writable entries
   of `$HOME` other than dotfiles and symlinks (none writable for a
   script classified read-only, unless an "always allow" approval vetted
   a program in it, and a `--bind` or `--overlay` from
   `bwrap_extra_args` read-only for it too, with any `--dev-bind` left
   out, so a misclassified one fails with `EROFS` rather than
   writing), assistd's config, data and state directories and the
   program directories (those on `PATH`, `~/bin`, `~/<entry>/bin`, and
   those of `model.server_binary`, `search.command` and each MCP server's
   `command`, looked up on the server's own `PATH` when its `env` sets one,
   with the directory of every symlink on the way to the program, except
   one directly in `$HOME`, which is read-only already)
   read-only, each directory between one of them and its `$HOME` entry
   bound onto itself so it cannot be renamed and rebuilt (locked again after each writable `bwrap_extra_args` bind
   that shows them, along with the startup directories and shell
   profiles, since a later mount covers an earlier one), fresh `/tmp`,
   `/dev`, `/proc` and `/run`, unshared user/pid/ipc/uts/network namespaces,
   an environment cleared down to locale and terminal variables, and
   fixed `prlimit` caps of 512 tasks in the sandbox, 4 GiB of data
   segment per process and 4 GiB per written file. Each command also
   runs in its own transient systemd user scope (`systemd-run --user
   --scope`) capping all its processes together at 4 GiB of memory, no
   swap and 512 tasks, so a runaway script is OOM-killed inside its scope
   rather than the host OOM killer picking `llama-server` or the
   compositor; `choom` raises every sandboxed process's `oom_score_adj` to
   1000 for host-wide memory pressure. Without a user manager to start
   scopes, the model gets no tools. It also gets the
   quarantine's seccomp filter, so no command can make an `AF_UNIX`
   socket: the read-only `$HOME` still holds pathname sockets, such as an
   ssh `ControlMaster` under `~/.ssh` or gpg-agent's under `~/.gnupg`,
   that would otherwise reach the network or the user's keys, with or
   without `--share-net`. The filter also refuses the kernel keyring calls
   (`keyctl`, `add_key`, `request_key`), since no namespace separates a
   command from the daemon's session keyring, and `--disable-userns` keeps
   a command from making a user namespace of its own, except under a
   setuid `bwrap`, which does not support the flag. MCP servers go without
   it, since a browser one runs sets up its own sandbox with them. With
   `--share-net` in `bwrap_extra_args`, `bwrap` is spawned from a thread
   Landlock bars from abstract Unix sockets, such as the X server's, that
   the shared network namespace would otherwise expose; kernels without
   Landlock scoping (before 6.12) get no tools in that case. The
   one exception is `tools.scratch.dir`, bound writable at its own
   path so `bash` and the in-process commands share files there (entries
   older than `tools.scratch.retention_days` are pruned at startup, and a
   sandboxed command that grows it past a quarter of its filesystem's
   size, or 512 MB if that is less, is killed, with its oldest files
   removed around every command until the rest fit; neither applies to a
   directory that held files before assistd used it), with the spill
   directory bound read-only beside it. A script that names
   any other path in one of the sandbox's tmpfs mounts gets a `[note]`
   line on stderr (and a daemon warning) pointing at the scratch
   directory, as does a `write` that puts a file there. The sandboxed `git` runs, returns
   stdout. If the result exceeds the `[tools.output]` line or byte cap,
   `RunTool::invoke` cuts stdout and stderr to heads that fit it together
   with their notices and footer, and spills each cut stream in full to
   `tools.output.overflow_dir` (default `$XDG_RUNTIME_DIR/assistd/output`,
   owner-only, with earlier spill files removed at every daemon start and only the newest 64
   files or 128 MiB kept while it runs); it then base64-encodes any image
   attachments and returns the JSON result.

7. **Loop back.** Result emitted as `EventBody::ToolResult`, pushed back
   into the history, agent calls `step` again. The model now
   has the file list in context and produces a written summary.
   Tokens stream out as `EventBody::Delta`s, the loop closes with
   `EventBody::Done`, the socket connection closes.

8. **Client output.** The chat renders deltas as they arrive and ends
   the reply on `Done` or `Error`.

For push-to-talk, `assistd ptt-stop` sends `RequestBody::PttStop`
instead; `dispatch` routes it to `VoiceService::handle_ptt_stop`, which
transcribes the recording and emits `EventBody::Transcription`, and then
runs the prompt it returns as a turn from step 3 on.

The TUI is a long-lived client but not a single
connection: each turn opens its own connection,
while separate long-lived `RequestBody::Subscribe` connections carry
broadcast events such as session titles. A subscription opens with the
current task queue, presence, listen phase and capture state and is sent
every presence change after, so the chat's indicators follow the daemon
without polling it.

## Data flow: from a write to a search hit

Three kinds of text reach `search` by three routes: a file in an
indexed folder, a message, and a page a tool call fetched. Each is
written to one file first, cut into chunks in `index.db`, and given a
vector in `vectors.db` ([database.md](database.md) has the tables,
[search.md](search.md) the search).

### A document

A walk through `~/papers/lease.pdf`, saved into a folder that
`documents.roots` lists, until the model quotes it. The
[user guide](documents.md) covers the same ground from the outside.

1. **Watch** ([`crates/assistd-core/src/documents/watch.rs`](../crates/assistd-core/src/documents/watch.rs)).
   The `notify` watch on `~/papers` reports the path. The index loop
   gathers changed paths for two seconds, then runs a pass held to
   them. At daemon start and for `assistd documents reindex` the pass
   covers the whole root instead; the rest is the same.

2. **Walk** ([`crates/assistd-core/src/documents/walk.rs`](../crates/assistd-core/src/documents/walk.rs)).
   The pass walks to the path, leaving out what is hidden, ignored,
   excluded, oversized or a sensitive read. The store compares the
   file's modification time and size with its row, and a file whose
   stamp matches is not read, whether it is stored or was skipped
   ([index passes](#document-index-passes-assistd-core)).

3. **Extraction** ([`crates/assistd-documents/src/extract.rs`](../crates/assistd-documents/src/extract.rs)).
   The daemon never parses the file. It sends the file's bytes to the
   extraction worker, which runs in a reader sandbox that shows none of
   the roots and has no network, at idle CPU and IO priority. The
   worker answers with the file's text page by page, or a `SkipReason`
   the pass counts and records
   ([extraction](#document-extraction-assistd-documents)).

4. **Store** ([`crates/assistd-core/src/documents/pass.rs`](../crates/assistd-core/src/documents/pass.rs)).
   One transaction writes the pages, cuts them into chunks and adds the
   chunks' words to the keyword index; text that already has a vector,
   from this file as it was or from any other, is not embedded again.
   From here a search finds the file by its exact
   words. A page with no text is recorded as waiting for
   [page transcription](#page-transcription-assistd-core). Once the
   transaction commits the store wakes the embedding worker for chunks
   whose text has no vector, and page transcription for a waiting page.

5. **Embed permit** ([`crates/assistd-core/src/admission/activity.rs`](../crates/assistd-core/src/admission/activity.rs)).
   The embedding worker embeds pending message, memory and access chunks
   first, then document chunks a batch at a time, each batch waiting on
   the permit admission publishes. The permit is closed while the
   user's interaction is open, a task run holds a model lane, or the
   daemon sleeps for another process's VRAM, unless `[documents]` lets
   embedding through that state
   ([activity and permits](#activity-and-permits)). Each vector is quantised into
   `document_vectors` in `vectors.db`, once for its text however many chunks hold it
   ([memory](#memory-assistd-memory--assistd-embed)).

6. **Search** ([`crates/assistd-tools/src/commands/search.rs`](../crates/assistd-tools/src/commands/search.rs)).
   In a later turn the model calls `run` with
   `search lease renewal terms`. `SearchCommand` embeds the query,
   and the store ranks the documents, with the sessions and memories, by vector and by keyword and fuses
   the two ([how](search.md#how-hits-are-ranked)). The hit names the
   file, page and byte range; `docs read` prints the stored text from
   there. Both print under a header marking the text as untrusted, and
   both mark the turn as having read this machine.

### A message

A walk through the reply "the renewal clause gives sixty days", from
the turn that produced it to a later session that asks about it.

1. **Save** ([`crates/assistd-core/src/turn_driver.rs`](../crates/assistd-core/src/turn_driver.rs)).
   The `TurnDriver` saves each message of the turn to `memory.db` as
   the agent produces it, whatever `memory.enabled` says. No chunk is
   written with it. The committed write wakes the message chunker.

2. **Chunk** ([`crates/assistd-memory/src/sqlite/message_chunker.rs`](../crates/assistd-memory/src/sqlite/message_chunker.rs)).
   The chunker is a [backlog](#backlogs): the messages above the
   highest id it has cut. It cuts the reply into overlapping windows in
   `index.db`, adds their words to the keyword index and moves its
   mark. From here a search finds the reply by its exact words.

3. **Embed** ([`crates/assistd-embed/src/embedder_task.rs`](../crates/assistd-embed/src/embedder_task.rs)).
   The write wakes the embedding worker, which embeds message chunks
   ahead of the rest and waits for no permit. The vector goes into
   `message_vectors` under the hash of the chunk's text, once however
   many messages hold that text.

4. **Search.** In another session the model runs
   `search lease renewal`. The store reaches each message vector
   through its chunk, which drops the messages still in the model's
   context, and ranks what is left with the other kinds. The hit names
   the session by a short id, and `search --session <id> renewal`
   prints the reply between the messages around it.

5. **Undo.** Undoing the turn deletes its messages from `memory.db`.
   Their chunks are then removed from `index.db`, and the same write
   deletes each vector whose text no other message chunk holds.

### A fetched page

A walk through `web fetch https://example.org/renewal`, the "link" a
session leaves behind. The page's text is not stored for search
([what is kept of the web](search.md#what-is-kept-of-the-web)).

1. **Report** ([`crates/assistd-tools/src/commands/web.rs`](../crates/assistd-tools/src/commands/web.rs)).
   `web fetch` returns the page as text and, beside it, an
   `Access::Fetched` holding the URL that answered after redirects and
   the page's title. `run` joins the accesses of a chain's commands
   into the tool result.

2. **Save.** The `TurnDriver` writes the tool result and its rows of
   `accesses` to `memory.db` in one transaction, so a fork shares them
   and an undo deletes them together.

3. **Chunk.** The message chunker, reaching the tool result, cuts one
   chunk for each access to a file or a page: the title on a line of
   its own, then the URL. The result's own content is not cut. An
   access to a session or a memory gets no chunk.

4. **Embed.** The worker embeds access chunks after message and memory
   chunks and before any document, into `access_vectors`.

5. **Search.** `search tenancy renewal rules` finds the page by the
   words or the meaning of its title and address. The hit is an
   `access` line naming the session that fetched it and when. A page
   fetched in several sessions is one hit with the count of the others.
   A file a session read with `cat` or wrote with `write` takes the
   same route under its absolute path.
