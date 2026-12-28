# Getting Started with Sway

Sway config snippets for `assistd`. Read the
[shared setup page](README.md) first: it covers the key bindings,
what each command does, and how to verify the result.

## Terminal

The scratchpad snippet matches the chat's terminal by Wayland
`app_id`:

| Terminal  | Flag                        |
|-----------|-----------------------------|
| foot      | `--app-id assistd-tui`      |
| alacritty | `--class assistd-tui`       |
| kitty     | `--class assistd-tui`       |
| wezterm   | `start --class assistd-tui` |

A terminal running under XWayland has a `class` instead; swap
`app_id="…"` for `class="…"` in the criteria below.

## Auto-start the daemon and tray

```sway
exec assistd daemon
exec assistd tray
```

The daemon finds Sway through `$SWAYSOCK`, which Sway exports to its
children. To use the systemd user unit instead of the first line:

```sway
exec systemctl --user import-environment SWAYSOCK WAYLAND_DISPLAY DISPLAY && systemctl --user start assistd
```

`swaybar` shows the tray icon when built with tray support; Waybar's
`tray` module works too.

## Push-to-talk

```sway
bindsym --no-repeat $mod+space exec assistd ptt-start
bindsym --release   $mod+space exec assistd ptt-stop
```

The default Sway config binds `$mod+space` to `focus mode_toggle`;
remove that line or pick another key.

## Presence

```sway
bindsym $mod+Shift+Escape exec assistd sleep
bindsym $mod+Shift+w      exec assistd wake
```

## Chat scratchpad

```sway
exec foot --app-id assistd-tui assistd chat

for_window [app_id="assistd-tui"] floating enable, move scratchpad, \
           resize set 1200 800, move position center

bindsym $mod+grave [app_id="assistd-tui"] scratchpad show
```

If the criteria never match, check the chat's `app_id` with
`swaymsg -t get_tree | jq '.. | select(.app_id?)'`.

## Optional: continuous listening and TTS

```sway
bindsym $mod+Shift+l exec assistd listen-toggle
bindsym $mod+Shift+m exec assistd voice-toggle
bindsym $mod+Shift+s exec assistd voice-skip
```

## A seat and an output for the model

With `tools.ui.enabled` the model types and clicks from a seat of its
own, named `assistd`, with a keyboard and a pointer that exist while
it works. The seat has its own focus and its own pointer, so yours do
not move and what you type goes where it went before. The daemon makes the seat when it starts.
Sway has no command that removes a seat: it stays, with no device on
it, until Sway restarts.

An app takes keys from the seat only if the seat was there when the
app started. Make it in your Sway config, so that it is there before
anything else:

```sway
seat assistd fallback false
```

Without that line, an app that was running before the daemon first
started needs a restart before the model can type into it from its own
seat. Until then, and for the few apps that never look at a second
seat, the model falls back to a keyboard on your seat, which you are
asked about first. A click falls back the same way: the model asks
once in a turn for your own pointer, which then jumps to where it
clicks.

Any `seat` command, and so `swaymsg reload` with one in the config,
has Sway sort every input device again, and it puts virtual devices on
your seat. The daemon looks before each key: when a device is not
where it was, the key is not sent and the model is told why. Its next
send makes new devices.

The seat's pointer gives a window the focus by moving into it. With
`focus_follows_mouse no` it clicks the window's left border instead,
and never inside the window; a window with no border, as one that
draws its own title bar has none, then cannot get the seat's focus.

A window the model launches with `ui open` goes to a headless output
that it adds for the turn (`HEADLESS-1`, then `HEADLESS-2`, ...), 1280
by 800, which no monitor shows. When the turn ends or is stopped the
windows on that output are closed, as your own close binding would
close them, and the output is unplugged. A window that has not closed
within three seconds, as one asking about unsaved work, moves to a
workspace on your monitor. A window opened with `ui open --output user`
is on your own workspace from the start and stays. A `bar` with no
`output` line draws on every output, the headless one too; name yours
to keep the bar off it:

```sway
bar {
    output DP-1
}
```

The window is placed by two rules that match the launched process:
an `assign`, and a `for_window` that moves it once it has mapped, which
wins over an `assign` of your own. A window that an app already
running opens belongs to that app's process, so it opens beside the
app's other windows. The rules stay until Sway reloads its config.

## Stopping the model

With `tools.ui.enabled` the model can type into a window you granted
it. Bind the key that stops it:

```sway
bindsym $mod+Shift+BackSpace exec assistd interrupt
```

The binding works while the model types, because Sway matches it on
your own keyboard's keys. It ends the turn; the devices the model
typed with are removed, and when it typed from your seat the window
that had the focus gets it back.

## Window commands fail

The daemon couldn't reach Sway, usually because it runs under systemd
without `$SWAYSOCK`; import it as shown above.
