# Window-manager integration

assistd binds no keys itself. Every key binding, voice included, lives
in your compositor or desktop config and runs an `assistd` command
over IPC, the same way you'd bind `playerctl` or `makoctl`. This page
covers what every setup shares; the [i3](i3.md) and [Sway](sway.md)
guides have the config snippets.

## Before you start

- `assistd` on your `$PATH` and a config at
  `~/.config/assistd/config.toml` (`assistd init-config` writes one).
- Bind push-to-talk to a key's press and release. On Sway:

  ```
  bindsym --no-repeat $mod+space exec assistd ptt-start
  bindsym --release   $mod+space exec assistd ptt-stop
  ```

  i3 has no `--no-repeat`; a repeated `ptt-start` while the key is
  held is ignored. Any compositor or desktop that runs a command on key press and on
  release works the same way (Hyprland `bind` / `bindr`, or a
  GNOME or KDE custom shortcut for the toggles).
- Bind `listen-toggle`, `voice-toggle` and `voice-skip` the same way
  if you want them; they act on press only.
- Bind `interrupt` if you let the model type into your windows
  (`tools.ui.enabled`): it is the key that stops it.

## What each compositor offers

The key bindings above work anywhere. What the model can do with your
windows depends on the compositor, and it is only offered what yours
can do: `wm` lists the subcommands that work, and is absent where none
does.

| Session | Window control | Launching | Focus report | Keyboard input | Pointer input | Own seat and output | Window rectangles |
|---|---|---|---|---|---|---|---|
| i3 | yes | yes | yes | yes, through XTEST | yes, through XTEST | no | yes |
| Sway | yes | yes | yes | yes | yes | yes | yes |
| Hyprland | no | no | yes, through `hyprctl` | yes | yes | no | no |
| Another X11 window manager | no | no | yes, with `xdotool` installed | yes, through XTEST | yes, through XTEST | no | no |
| Another Wayland compositor | no | no | no | where it offers the protocols | where it offers the protocols | no | no |

The first three are the values of `compositor.type`, which `auto`
detects. The last two are what a session gets when it finds none of
them.

Keyboard and pointer input is asked of the display server, not looked
up by the compositor's name. On Wayland
both are there when the compositor advertises both
`zwp_virtual_keyboard_manager_v1` and `zwlr_virtual_pointer_manager_v1`,
as Sway, Hyprland and the other wlroots compositors (river, labwc) do,
and GNOME and KDE do not.
`wayland-info | grep virtual` shows what yours advertises.
On X11 both are there when the server has the XTEST and XKB
extensions, as Xorg has. The keyboard also needs `xkbcomp` installed,
which every X server package brings.

A keyboard on X11 is your own keyboard as far as the server can tell:
it has no modifiers, locks or layout but yours. So the model types only
what your active layout has a key for, with Caps Lock allowed for, and
never switches the layout. It sends nothing while you hold a key down,
since a letter sent while you hold `$mod` would run your i3 binding,
and gives up after two seconds of that. A launcher or a screen locker
that takes the keyboard stops it too: the window it was typing into is
no longer the active one.

A pointer on X11 is your own pointer in the same way: it jumps to where
the model points, and a button or a modifier you hold is held for its
click too. So nothing is clicked or scrolled while you hold a mouse
button, which a click of the model's would let go of for you, or a
modifier key, which would make it a shift-click or your `$mod` drag.
It waits two seconds for you to let go, then gives up. A program that
has taken the pointer, as a launcher or another app's open menu has,
gets the click as it would get yours, and closes.

- **Window control** is `wm list`, `focus`, `move`, `resize`,
  `workspaces`, `outputs` and `layout`.
- **Launching** is `wm open` and `ui open`, and with it a spoken reply
  puts its detail on screen instead of offering to.
- **Focus report** is the focused window in each turn's context,
  `wm active`, and `screenshot --focused`.
- **Keyboard input** is `ui type` and `ui key`.
- **Pointer input** is, with window rectangles, `ui click` and
  `ui scroll`.
- **Own seat and output** is the model typing and clicking from a seat
  whose focus and pointer are not yours, and `ui open` putting a window
  on an output no monitor shows. The
  [Sway guide](sway.md#a-seat-and-an-output-for-the-model) says what
  both are.
- **Window rectangles** is the compositor saying where on the screen a
  window is and whether another lies over it. With it `ui look` shows
  the model one window as an image, cut to that window, and `ui click`
  and `ui scroll` act at a position in the image. Sway and i3 can cut
  to a window; elsewhere the three are not offered.

`screenshot` of the whole screen or of one monitor needs none of
these: it runs `maim` on X11 and `grim` on Wayland.

`ui` (with `tools.ui.enabled`) needs none of them to read and press
what a window shows: that goes through the accessibility bus. On Sway
and i3 its window ids are the ones `wm list` prints; on every other
session it lists the windows the apps publish themselves, as
`<pid>:<index>`.

`ui look` is for a window that publishes nothing to read, or draws
what matters on a canvas: a game, or a browser started without
accessibility. It runs `grim` on the window's rectangle, or `maim` on
X11, needs a model with a vision encoder, and is behind the same yes
for the app as a read. A terminal, or a window that holds one, is
refused as it is everywhere in `ui`, but a terminal in a web page is
known only by what the browser publishes: started without
accessibility, the browser is captured with the terminal in it. A
window is looked at and clicked only while an output shows it and no
other window lies over it, so no other window's content is
attached or clicked. Sway's tree does not list a bar, a launcher or a
notification: one drawn over the window is in the image. On i3 the X
server is asked what it stacks over the window, which holds those too:
a menu or a notification of another program over any part of the
window refuses the look and the click until it has gone, and a menu
the window's own app opened is part of what it shows. No key reaches
a window that cannot be read.

With keyboard input, `ui type` and `ui key` send keys from a virtual
keyboard. On Sway it is on a seat of the model's own, so the keys go to
the window that seat has focused, your focus stays where it is, and
the yes for the app is all it needs. The model can ask for your seat
instead (`--seat shared`), and does when an app takes no key from its
own.

Everywhere else, and for `--seat shared`, the keyboard is on your own
seat, the one your keyboard is on, so the keys go to whichever window
has the focus. You are asked once in a turn before the first of them,
beside the yes for the app, and no permission mode answers that for
you. On Sway the window is given the focus for each send, and the
window that had it gets it back when the turn ends. Elsewhere you give
the window the focus yourself: a send waits fifteen seconds for it,
then fails.

Your compositor runs its own key bindings on these keys as it does on
yours, whichever window has the focus and whichever seat the keyboard
is on. So you are also asked before each chord that holds ctrl or alt
or strikes a function key, once in a turn for each, and shown the
chord: say no to one you have bound. Typing, Enter, Tab and the arrow
keys are not asked about.

Nothing is sent to a window that does not have the focus. On your seat
two things must say it has: the window itself, on the accessibility
bus, and the compositor, where it reports the focus. On the model's
seat Sway says which window that seat has focused, before every key. A
launcher or a menu that takes the keyboard stops the typing, as another
window does.

While the model types, what you type goes to the same window. To stop
it, press the key you bound to `assistd interrupt`, or Esc in the chat.

## What the commands do

- **`assistd daemon`** must be running; `assistd chat` and
  `assistd tray` never start it. If you use the systemd user unit (the
  AUR package installs it) instead of an `exec` line, plain i3 and Sway
  sessions usually never reach `graphical-session.target`, and the
  unit does not see the compositor's socket variables, so import them
  and start the unit from the compositor config (see each guide).
- **`ptt-start` / `ptt-stop`** record while a key is held, then
  transcribe and run the turn. Both exit with an error when `[voice]
  enabled = false`. An open chat shows the transcript and reply.
- **`sleep` / `drowse` / `wake`** set the presence state. `Active`
  has the model loaded, `Drowsy` keeps `llama-server` running with
  the weights unloaded, and `Sleeping` stops it, freeing its VRAM.
  `sleep` never suspends the machine; `wake` blocks until `Active`.
- **`chat`** opens even when the daemon isn't up yet, showing it
  offline until its socket accepts. If the chat exits, rerun the same command.
- **`listen-toggle`** needs `[voice.wakeword] enabled = true` and
  exits with an error otherwise; see [wake-word listening](../voice/wake-word.md). **`voice-toggle`** silences or
  resumes spoken replies, and **`voice-skip`** stops the current one;
  both need `[voice.synthesis] enabled = true` to have any effect.
- **`interrupt`** stops every turn the daemon runs or has queued, a
  task run included, and what it is saying. A turn that was typing
  sends no further key, its keyboard is removed, and on Sway your
  focus goes back if it was moved.
- **`assistd tray`** shows a StatusNotifierItem icon (active, sleeping,
  listening, generating, or disconnected) and reconnects if the daemon
  restarts.

## Verifying the setup

After reloading the compositor config:

```sh
# 1. Daemon up, and presence changes work? Each prints the new state,
#    or fails with "daemon is not running".
assistd drowse  # Active → Drowsy
assistd sleep   # Drowsy → Sleeping
assistd wake    # blocks until Active

# 2. Scratchpad visible?
#    Press $mod+grave; the chat should appear floating, centered.

# 3. PTT round-trips?
#    Hold $mod+space, say "hello", release. The chat streams the response.
```

If a step hangs, run `assistd daemon` in a terminal so its log output
is visible. The chat logs to `~/.local/state/assistd/chat.log.<date>`.

## Troubleshooting

- **`bindsym` fires but nothing happens.** The daemon isn't running.
  Run the bound command in a terminal to see its error.
- **PTT transcribes nothing.** The default capture device is probably
  the wrong one; set `[voice] mic_device` to a name from `arecord -L`.
