# Sub-agents

The model hands work to a sub-agent with its `relay` tool: a second run of
the same model on a history of its own, in a disposable sandbox, that
reports back. Which kinds of sub-agent it can pick is a list of
definitions. Three are built in, `desktop` only with `tools.ui.enabled`:

| Name           | Reaches                                            | For                                                      |
|----------------|----------------------------------------------------|----------------------------------------------------------|
| `file_review`  | the files it is handed                             | documents, logs and code too large to read whole         |
| `web_research` | the web, the files it is handed                    | research and reading web pages, alone or beside files    |
| `desktop`      | the windows of apps you grant, the files it is handed | work in a desktop app: reading a window, pressing its buttons, filling in its fields |

## What the main agent does itself

The model you talk to is the main agent. It plans, and it knows you from the
conversation, your saved memories and past sessions. It does short tasks
itself: a question it can answer, a direct action, a few commands, a short
file of yours. Everything else it hands to sub-agents: work of several
stages, more reading than a small part of its own context, and long content
you did not write, such as web pages and downloads. It writes each sub-agent
a brief, which is all that sub-agent knows, and puts into it what it knows of
you and of the work.

The daemon tells it this in every conversation, and you cannot remove it by
accident. `chat.instructions` in the config is your part: how it should talk
to you and what you always want. It follows the daemon's part, so an
instruction there that says otherwise, such as to do some kind of work
itself, is one the model reads last.

## Work in desktop apps

With `tools.ui.enabled` the `desktop` agent holds `ui`, the command that reads
a window as numbered lines and presses, fills in and types into what it lists
([what each compositor offers](wm/README.md#what-each-compositor-offers)).
Beside it the agent has the commands that read the files it is handed, and
`echo` and `write` for what it brings back; it has no `bash` and no network.

- **Only a sub-agent holds `ui`.** The main agent has none. What a window
  shows is long text you did not write, and it stays out of the conversation
  that holds your memories: the main agent writes the brief, naming the app
  and the goal, and gets the report.
- **Prompts.** `ui` acts as you, outside the sandbox. You are asked before the
  agent first reads an app's windows, and the prompt shows the agent's task.
  A yes covers every window of that app until the agent has answered; "always"
  saves the app. In a run of a saved task it does not count: the run works
  in the apps the task's Allowed apps row in `/tasks` names, and pauses to ask
  about any other, where "always" adds the app to that row. A no holds until
  the turn or run ends: no agent in it asks about that app again unless you
  answer a question it raises or change the permission mode.
- **How it works.** Its prompt has it read a window before it acts, act only
  on what the reading listed, and read again after each action. On Sway and
  i3, with a model that takes images, it can also look at one window as an image and
  click or scroll at a position in it: for a window that cannot be read, and
  for a canvas or a game that a reading does not list. It stops and
  asks ([below](#questions-from-a-sub-agent)) when the task does not say which
  app, window or value is meant, and before a step that cannot be undone,
  such as sending, paying or deleting, unless the task names that step:
  "finish the order" does not, "press Send" does.
- **This machine's data.** What a window shows counts as read from this
  machine, so the agent's answer is saved under `relays/` and its report is a
  read for the agent that gets it.

### What a window needs before it can be read

An app puts what its windows show on the accessibility bus only if
accessibility was on when the app started, for the session or for that app.
Nothing says so when it was not: the app is simply not there. `ui windows`
marks each window that cannot be read with the likely cause, `ui setup` lists
what each needs, and the agent tells you what is missing, the change that
fixes it and what the change costs. Until then the agent can look at such a
window and click in it where the compositor allows, and no more: it reads no
text there and no key reaches it. The daemon changes no such setting, and
the agent closes or restarts none of your apps unless you tell it to.

- **The session's switch.** Most sessions outside GNOME start with it off.
  This turns it on until you log out:

  ```
  busctl --user set-property org.a11y.Bus /org/a11y/bus org.a11y.Status IsEnabled b true
  ```

  The agent gives you the command and does not run it. While the switch is
  on, any program you run can read what every app shows over the
  accessibility bus; a sandboxed `bash` script cannot, it has no way to the
  bus. To have it on in every session, run the command as the session
  starts, ahead of your apps (in Sway, an `exec` line in the config). The
  GSettings key `org.gnome.desktop.interface toolkit-accessibility` does not
  do it here: at-spi2-core 2.62 writes the key when the switch changes and
  does not read it.
- **What needs a restart.** An app reads the switch once, as it starts, so
  one that was already running has to be closed and started again.
- **Apps the model opens.** `wm open` and `ui open` start an app with
  `GNOME_ACCESSIBILITY=1` and `QT_LINUX_ACCESSIBILITY_ALWAYS_ON=1`, so it
  publishes with the switch off. An app that is already running takes the
  launch into its running process, so close it first.
- **Typing on KDE.** KWin takes the keys while its Overview is open, and can
  be asked whether it is only once the session's switch has been on. Until
  then the agent sends no key. KWin needs no restart after the switch is
  turned on.
- **Chromium-based apps.** Chrome needs `--force-renderer-accessibility` as
  well as the switch or the variable. On Arch its launcher reads flags from
  `~/.config/chrome-flags.conf`, one a line. The agent may offer to add
  the line, and `write` asks you as it always does. The cost is some of the
  browser's speed and memory, since it then builds the tree of every page.
- **Nothing to offer.** A terminal is never read, nor is an app while a
  terminal is open inside it, such as an editor's, and a game or another
  program that draws its window without a toolkit publishes nothing whatever
  is set up.

One terminal can still be seen: a shell in a web page, when the browser was
started without accessibility. Nothing then tells the agent it is there, so
an image it takes of the browser shows it. No key reaches it.

## Your own

Each `<name>.toml` file in `~/.config/assistd/agents/` (the `agents`
directory beside the config file) adds one. `/agents` in the chat window
lists your agents and opens a form to add one, change it or delete it; the
built-in agents cannot be changed. The name is free text, such as
`Rust Review`; the form derives the agent's identifier from it
(`rust_review`: lowercase letters, digits and `_`). The identifier is the
file's name and what the model passes to `relay`, so renaming an agent
renames both. The form refuses what the daemon would refuse. Its MCP servers
row opens the same server list as `/settings`: a server added, changed or
deleted there is saved to the config for everything that uses it. You can
also write a file by hand; the file name is the agent's identifier:

```toml
name = "Rust Review"
description = "For reviewing Rust changes against my checklist."
tools = ["cat", "grep", "ls", "search"]
mcp_servers = ["github"]

prompt = '''
You review Rust changes. For each file you are handed, check:

- every error is handled or returned, never dropped
- no new `unwrap` outside tests
'''
```

| Key            | Meaning                                                                                                   |
|----------------|-----------------------------------------------------------------------------------------------------------|
| `name`         | What the agent lists show it as. Unset shows the identifier.                                              |
| `description`  | Required. When to pick this agent; the main model reads it to choose.                                     |
| `tools`        | The commands its `run` tool offers, out of `bash`, `cat`, `docs`, `echo`, `grep`, `head`, `ls`, `search`, `sort`, `tail`, `ui`, `uniq`, `wc`, `web` and `write`, and `relay`, a tool of its own. Unset gives all the commands except `docs`, `search`, `ui` and `web`, and not `relay`. |
| `agents`       | Identifiers of the agents it may start with `relay`. Needs `relay` in `tools`, and `relay` needs at least one. |
| `mcp_servers`  | Names of `[[mcp.servers]]` entries whose tools it may call. A server reachable from the sandbox is a way out of it, so each is named. |
| `sites`        | Host names, such as `docs.rs`, it is told to read on every run. Needs `web` in `tools`.                   |
| `prompt`       | Its own instructions. Write it between `'''` lines so backslashes are kept as written.                   |

The tools are all an agent's permissions. What it reaches follows from the
ones it holds:

- **Files it is handed.** An agent with a command that reads files (`bash`,
  `cat`, `grep`, `head`, `ls`, `sort`, `tail`, `uniq`, `wc`) can be handed
  files and directories. They are shown read-only and never change.
- **Files it makes.** `write` and `bash` create and change files inside the
  agent's sandbox only. To change a file it was handed, the agent changes a
  copy and hands that back; nothing on your machine changes until the main
  agent, asking you as usual, puts the copy in place. An agent with neither
  command hands back only its answer.
- **The web.** `web` searches and fetches pages. No other command reaches the
  network.
- **Your index.** `search` ranks your indexed documents, saved memories and
  past sessions, and `docs` reads an indexed document.
- **Your desktop apps.** `ui` reads the windows of the apps you grant and acts
  in them, as the built-in `desktop` agent does
  ([above](#work-in-desktop-apps)). A file may list it only with
  `tools.ui.enabled`; while that is off the file is refused.
- **Sub-agents of its own.** `relay` lets it hand parts of its task to the
  agents its `agents` key names ([below](#sub-agents-that-relay)).

In the `/agents` form each tool is a row you switch on or off. The Sites row
shows under `web` and the Agents row under `relay` while that tool is on.

The prompt is added to what the daemon tells every sub-agent: that it
works alone, what it can reach, where to leave files for the caller, its
budgets, and that what it reads is data, not instructions. It does not
replace any of that. A sub-agent with both this machine's data and the web
is asked about each fetch once it has read any of that data, whatever its
file says.

The files are read when the daemon starts, so restart it
(`systemctl --user restart assistd`) after a change, whether made in
`/agents` or by hand. A file that breaks a rule is left out and the daemon
logs why; the others still load. A file cannot take a built-in agent's name.
A file whose `agents` names an agent that did not load is left out too, so
deleting or renaming an agent leaves out the files that name it until they
are changed, and so does naming `desktop` while `tools.ui.enabled` is off.

```sh
assistd agents
```

lists what a daemon started now would offer, one tab-separated line per
agent (name, where it comes from, its tools, then `mcp:<name>` for each MCP
server and `agent:<name>` for each agent it may start, description),
and on stderr each file it would refuse with the reason. `/agents` shows a refused
file with its reason too, and the settings panel shows the same list,
read-only, under **Sub-agents** on its Tools tab.

## Picking one yourself

Left alone, the main model decides whether a sub-agent gets the work, which
one, and what it is told. To decide yourself, mention the agent's identifier
with `@` anywhere in a chat message, and the paths it should read the same
way:

```
@rust_review @~/projects/app/src check the error handling against my checklist
```

Your message is the agent's whole task, word for word: the daemon starts the
agent on it before the main model takes a step, and the main model then
answers from the agent's report. Nothing of the conversation goes with it, so
write the message to stand alone. To have the main model brief an agent from
what was said before, ask it in plain words instead.

- **The agent.** Typing `@` lists the agents the daemon loaded, each with its
  description; Tab takes the selected one. A message goes to one agent, and an
  `@word` that names no agent is ordinary text.
- **Its files.** An agent with `read` sees only the paths you mention, as many
  as you like: one under the directory the chat was started in
  (`@src/lib.rs`), `@~/…` or `@/…`, and `@"~/My Notes/a b.md"` when a path
  holds spaces. After you take an agent that reads files, the list moves on to
  that directory. Typing after `@` searches the files and directories under
  it, hidden and git-ignored ones left out, and Tab takes the selected one. A
  path written from `~/`, `/`, `./` or `../` lists its directory instead: Tab
  or Enter takes an entry, and a directory's opens. While that list is open
  Enter does not send the message: to send one that ends in a directory, close
  the list with Esc first. A mentioned file is read through, so files that
  together hold more text than one agent can get through are refused. A
  mentioned directory is not measured: the agent lists and searches it for
  what the message asks, so say what to look for. A path that does not exist,
  or any path for an agent without `read`, is refused too. A refused message
  never reaches the model; ↑ brings it back to fix.
- **Images.** A mentioned `.png`, `.jpg`, `.jpeg` or `.webp` file is sent to
  the agent as an image, not as a file to read, when the model takes images.

Paths can be mentioned in a message with no agent too. An image is sent to the
main model with the message, and any other path stays in the text for the
model to read with its own tools. Either way a path under the directory the
chat was started in is sent as the absolute path.

The input draws a mention of an agent or a path as a chip, `[lib.rs]`, once
the cursor leaves it; move the cursor back into one to see and edit it as
typed. A sent message has its chips in a row above it, each image drawn
centered over its own where the terminal can draw images.

Once the report is back the turn goes on as any other, so the model can read
the files the agent left, continue it or relay again. A message in plan mode
is not handed to an agent.

A saved task takes the same choice: the **Agent** row of the `/tasks` editor
steps through the loaded agents with ←/→, and every run then starts that
agent on the task's prompt, with the paths the prompt mentions as `@path`.
The daemon refuses a task or a message that names an agent it did not load,
such as one saved since it started. A task's paths are held to the same rules
as a message's, except that a task can be saved before a path it names
exists; a run that still finds none fails before its first step.

## What a sub-agent is handed

A sub-agent knows nothing of the conversation that started it. The model
writes it a brief: `description`, a few words the chat window shows for the
run, and `task`, which says what the work is for, what is already known,
where to start, what is out of scope, and what the answer should look like.

- **Files.** Each of `inputs` is shown read-only under its file name. Two
  inputs with one file name are told apart by their directory's name
  (`app-src` and `lib-src`), and the model may choose a name with
  `{"path": ..., "as": ...}`. The sub-agent is told which path each name
  came from. A path that reading directly would ask about (credentials such
  as `~/.ssh`, or a file in your home only you may read), or a directory
  that holds one at any depth, asks before it is handed over, in every
  permission mode. So does a path you mention with `@` for an agent to read,
  and an image file named in `attachments`.
- **Images.** `attachments` puts images in the sub-agent's first message: the
  path of an image file, or `user:1` for the first image you sent with the
  turn. It needs a model that sees images. A sub-agent sent an image counts
  as having read this machine, so one on the web asks before each fetch.

## Plans

Work that splits into stages goes out as one relay with several `steps`,
each a fresh sub-agent with its own brief, inputs and kind. A step is handed
the report, saved answer and files of the step before it, so steps listed
one after another are a pipeline. A step's `after` changes that: it lists the
numbers of the earlier steps the step is handed, counted from 1, and
`"after": []` hands it nothing. A step sees only the steps it names, not what
those were handed in turn.

```json
{"steps": [
  {"description": "Read the lockfile", "task": "...", "inputs": ["~/app/Cargo.lock"], "agent": "file_review"},
  {"description": "Find new advisories", "task": "...", "inputs": [], "agent": "web_research", "after": []},
  {"description": "Match them up", "task": "...", "inputs": [], "agent": "file_review", "after": [1, 2]}
]}
```

What comes back is the report of each step no later step was handed: one
for a pipeline, several when the plan fans out, which then share the room one
report gets. A step starts once the steps it names have reported. Steps that
wait on no other run at the same time when `model.parallel` leaves them a
lane: in your turn any lane beside the conversation's, in a task run a lane
no waiting run needs. The rest take turns on the lane of the agent that
called them. A step of a task run that needs you pauses the run; the steps
on lanes of their own finish first.
The chat window shows one prompt at a time whichever step asks.

A web step handed the report of a step that read this machine, directly or
through the steps between, asks before each page it fetches. One with no such
step behind it fetches unasked, whatever else the plan read.

A step that fails does not end the plan. One the model server failed, with a
timeout or a dropped connection, is started once more on a new sub-agent. A
later step is told which of the steps it is handed gave no report and works
from the others; when none of them reported it is not started. The model gets
the reports that did come back and, under them, each failed step with its
error and the answers and files saved towards it. The call fails only when no
report comes back. Stopping the turn still stops every step.

When the model server has failed three steps in a row, each after its second
try, the steps that had not started yet are not started: a server that is down
or hung ends the plan quickly instead of failing every step in turn. A step
that reports in between starts the count again.

The model is told to size a plan to its task: a small task gets a few steps, a
medium one more, and only a large one, such as a whole codebase, as many as a
plan may have. `[agents] max_plan_steps` sets that maximum, 50 unless you
change it, and the other two sizes follow from it (5 and 15 at the default).

## Maps

For the same work on every item of a list, the model writes one step with
`over` and `join` instead of a step per item, and the daemon starts a
sub-agent for each:

```json
{"description": "Review each module", "task": "...", "inputs": [],
 "over": ["~/app/src/*.rs"], "join": "...", "agent": "file_review"}
```

- **The list.** `over` is an array of paths, of globs (`*` matches within one
  file name, not across directories), or of lines of text such as names or
  questions. It can also be `{"step": 1, "file": "items.txt"}`: a file an
  earlier step writes into its `out` directory, one item a line, for a list
  that is only known once that step has run. A line that names a file that
  step was handed or left is passed on as the file, and any other line as
  text.
- **Each item.** One sub-agent runs `task` with its item beneath. An item
  that is a path is one of its inputs, beside the step's own `inputs`, and
  is checked for size as any input is.
- **The join.** Sub-agents started on `join` combine the reports, a group at
  a time, until one is left, which is the step's report. They see only
  `join` and the reports.
- **How many.** `[agents] max_map_items` is the most items one map runs
  over, 100 unless you change it. A longer list is refused with its count
  rather than cut short.

A map is one step of its plan. The chat window draws it as one line that
counts the items done, such as `12 of 30`. While the map runs, its runs are
listed beneath that line, numbered by their place in the list, at most fifteen
rows at a time around the one under way; only that one shows its tool calls.
Expand the block to see every run. An item that fails is named to its join in
place of a report and listed in the result, and the others are joined.

## Reviews

A step can have its answer checked before it comes back. The model adds
`review` to the step: the kind of agent that checks, what the answer must
pass, and how many rounds it may take:

```json
{"description": "Find the double-upload bug", "task": "...",
 "inputs": ["~/app/src"], "agent": "file_review",
 "review": {"agent": "file_review", "rounds": 2,
            "check": "The cause named is in the code at the lines given."}}
```

- **A round.** When the step's sub-agent has answered, a fresh sub-agent of
  the review's kind reads the answer, with the step's `inputs` and `sites`
  when its kind takes them, and writes what it found. It is then asked for a
  verdict, accept or revise.
- **A revision.** On revise, the checker's notes go to the step's sub-agent,
  which answers again; the new answer replaces the old one and a fresh
  checker reads it, told what the last check asked for.
- **The end.** The review stops at the first accept or after the last round.
  The step's report says `reviewed: accepted after 2 rounds`, or that the
  answer was not accepted, with the last check's notes beneath it. An answer
  that was not accepted still comes back; the model is told to read the notes
  before relying on it.
- **How many.** `[agents] max_review_rounds` is the most rounds one review
  takes, 3 unless you change it, and what a review takes when it names no
  number. With `1` an answer is checked once and never revised.

A map step and a fork take no review. A checker that reaches the web is held
to the same rules as a web step: it asks before fetching once it has been
handed what read this machine, and after a voice turn's plan it reads only the
sites you agreed to.

The chat window shows where a review stands on the step's line, such as
`checking, round 2`, and lists the checks beneath the step while it runs, each
ending with its verdict. Expand the block to read what a checker did. Every
round is another sub-agent's run, and often another turn of the step's, so a
reviewed step takes a good deal longer than a plain one.

## Sub-agents that relay

A sub-agent can hand work on only when its file says so. No built-in agent
does, and a file that sets no `tools` does not either:

```toml
description = "For reviewing a whole crate, one module at a time."
tools = ["cat", "grep", "ls", "write", "relay"]
agents = ["file_review", "crate_review"]

prompt = '''
List the modules first. Hand each one that is too large to read here to a
sub-agent, then join their reports.
'''
```

`agents` may name any agent that loads: a built-in one, another file, one
that itself lists `relay`, and the agent's own file (here `crate_review`), so
an agent can split work again and again. The sub-agent's `relay` takes a
single task, a plan of steps and `continue` as the main agent's does, with
its own files as `inputs`. It offers only the agents its file names, and
never a fork.

- **Depth.** A tree goes at most four levels below the main agent. An agent
  at the fourth level is not given `relay`, and is told so.
- **How many.** The number of sub-agents in a tree is not capped, only the
  steps of each plan and the items of each map. It ends
  when the work does, or when you cancel the turn or the task run. What a
  large tree costs is time, since `model.parallel` sets how many decode at
  once, and disk: each run keeps its answer and up to 64 MiB of files.
- **Prompts.** One prompt shows at a time across the whole tree. A prompt
  from a sub-agent's sub-agent shows the task of the one that asks, then the
  task of each sub-agent above it.
- **This machine's data.** A sub-agent started by one that has read anything
  from this machine counts as having read it: you are asked before its task
  goes to the web, before each page it fetches and before each call to an MCP
  server that reaches the network, unless all that was read is what that same
  remote server returned. A report from a sub-agent
  that reaches your files, your index, your windows or an MCP server counts
  as a read for the agent that gets it. A tree that reaches none of those
  fetches unasked.
- **MCP servers.** A sub-agent has the servers its own file names, whatever
  the agent that started it has.

## A fork

`agent: "fork"` starts a copy of the calling agent instead: it has the whole
conversation so far and the same tools, does the task, and only its last
message comes back. The model uses it when a job would fill the conversation
with tool output but needs what the conversation already holds.

A fork is not sandboxed. Its commands run as the main agent's do and ask you
as the main agent's do, and what it reads counts as read by the conversation.
It cannot start sub-agents or background runs, raise questions with you or
move the turn into or out of plan mode, takes no `inputs`, and cannot be a
step of a plan. For web pages and other content you did not write, the model
is told to pick a sandboxed sub-agent. No agent file may be named `fork`.

## What comes back

A sub-agent's answer is its last message. The whole of it is saved to a
file under `~/.local/share/assistd/relays/`, and the files the sub-agent
left in the `out` directory of its sandbox are kept beside it: up to 64
regular files and 64 MiB in all, never a symlink. The result the main
model sees lists each one with its size. They are the sub-agent's own
bytes and may be wrong or hostile, like its answer. They are deleted with
the turn that produced them, by `/undo` or when a task's old runs are
pruned.

A sub-agent that read nothing of this machine, called from a conversation
that had read none either, saves under `relays-host-free/` instead. Reading
those files with `cat` does not count as reading this machine, so later web
fetches are not asked about because of it.

## Follow-ups

A sandboxed sub-agent that answered is kept until the turn that started it
ends, with what it read, its notes and its sandbox. Its report names it on a
`continue` line, and the main model can send it another message under that
name instead of starting a new sub-agent on the whole task: the sub-agent
answers from where it stopped, with a fresh allowance of tool steps. This
costs less than a new relay but is not free, since the model may process the
sub-agent's history again. Once the turn ends (for a task, once its run
ends) the sub-agent and its sandbox are gone and its name is refused. A fork
is not kept. Of a plan's steps, the ones kept are those whose reports come
back: the steps no later step was handed the report of. A step whose report
went on to a later step is gone, with its sandbox, once it has reported.

## Questions from a sub-agent

A sub-agent that needs something only you know does not guess. It has a
`raise` tool like the main agent's, with one to four questions and options
for each, but its call does not reach you: its work stops there and its
report comes back as `asking`, with the questions listed. The agent that
started it answers what it can from what it knows and sends the answers with
`continue`, and the sub-agent goes on from where it stopped. What the main
agent cannot answer it raises with you itself, in its own words, so text a
sub-agent took from a web page is never shown to you as a question. A
sub-agent that relays does the same one level up: it raises the question with
its own caller, and keeps its sub-agents until the answer comes back down.

In a plan, a step that asks holds the steps that wait on its report. Its
report comes back with those of the plan's last steps, the held steps are
listed as not started, and once the model has answered with `continue` it
resumes the plan, which runs the held steps on the finished answer. The items
of a map, the sub-agents that join them and the checkers of a review cannot
ask.

A sub-agent inside a task run pauses when the run gives the model to you: a
command it is running finishes, it stops before its next model step, and it
goes on from there when the run resumes.

## Resuming a plan

A plan is saved as it runs: its steps when it starts, and each step's report,
whole answer and history when that step ends. So a plan that was cut off, by
Ctrl-C, by the daemon stopping or by the model server failing under some of
its steps, has not lost the steps that reported. The result of such a call
gives the call a number, and the model can pass that number back as `resume`
to run the same plan again without them. Their saved reports are handed to
the later steps as they were, a map step runs only the items and joins that
gave no report (when its list has changed, it runs whole), and the result is
the plan's as if it had run through. A step is run again when a step it
waited on is. In the chat window a step that was not run again reads
`Done (from an earlier call)`.

A resumed plan runs as it was written. A step that failed over its own task
will fail the same way, and the model is told to relay that work anew
instead. A step that stopped at questions runs again from the start unless
the model answered it first, in which case the plan goes on from its answer.
The sub-agents of the earlier call are gone with its turn, so a report taken
from it cannot be followed up with `continue`. Only the main agent and a task
run resume, and only a plan of their own session.

## Background runs

A relay holds its turn until every sub-agent has reported. For work you
should not have to wait for, the model has `relegate`: it writes a brief and
a name, and the daemon saves them as a one-off task, queues its run and
returns to the conversation at once.

You are asked before anything is queued, in every permission mode. The prompt
shows the run's name, its brief, the permission mode it will work under, the
web hosts it may fetch from and the apps whose windows it may read and act in
without asking. An app you approved for good counts only if it is listed
there; in any other the run pauses until you answer. A run is given at most
eight hosts and eight apps. If they do not all fit on the screen, scroll with
PgUp and PgDn; "Yes" works once you have been shown all of them. The mode is
the turn's own unless the model asks for a lower one; a run never gets a
higher mode than the turn that started it.

The task is one the model wrote instead of you, made for a single run: it
has no triggers, is not listed in the Tasks tab and cannot be edited or run
again. Its run is a task run like any other. It is a copy of the main agent
with its tools, `relay` among them, in a session of its own, and it knows
only its brief. It waits in the queue with the other runs and shows in the
Queue tab of `/tasks`, where you can cancel it. A command or question it
needs you for pauses it until you answer there. When the model has one lane
the run shares it with your conversation. It starts as soon as the reply
that queued it has ended, without waiting out `resume_after_idle_secs` as a
saved task's run does, and `[tasks] interruption` says what happens when you
send a message while it works.

When the run ends, the chat notes it and the tray notifies you, and the model
is given a turn of its own to tell you what the run found and to carry on
with anything that was waiting on it. That turn has no prompt: it starts with
the run's final reply, as the result of a `relegate` call the daemon makes
for the model: quoted, marked as data written by another agent, with the
run's session named so it can search for more. It is kept as part of the
exchange before it, so `/undo` removes the two together. The chat window asks
for the turn, so without one open on the conversation the reply waits: the
turn runs when you next open or resume the conversation, and a message you
send first, typed or spoken, starts with the reply instead. A chat in plan
mode leaves it to your next message that acts.

A reply from a run that read this machine counts as a read of this machine.
The model can also list the runs the conversation started, read a result
again and cancel a run.

A finished run is kept with its session as a task's runs are,
`tasks.kept_runs` of them across all one-off tasks, and never deleted before
its result has been handed over; its task goes with it. A run cut short by a
daemon restart is queued again and goes on in its session from where it had
got to, resuming a plan that was cut off; cut short a second time, it is
reported as failed. Sub-agents, forks and task runs cannot
start background runs, and neither can a turn while it is planning.
