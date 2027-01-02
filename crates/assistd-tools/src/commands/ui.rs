//! `ui <subcommand> [args]`: what a window shows as numbered lines, read over the
//! accessibility bus, with the actions on a numbered element, or as an image, with
//! clicks at a position in it.

use std::fmt::{Display, Write};
use std::sync::Arc;
use std::time::Duration;

use assistd_accessibility::{
    AccessibilityClient, AccessibilityError, Node, NodeRef, State, Tree, WalkLimits, WalkStop,
};
use assistd_ipc::{Access, Attachment, ImageMime};
use assistd_wm::{
    Abilities, Ability, Chord, DisplayServer, HeadlessOutputs, InputError, Launcher, LayoutPoint,
    Placement, PlacementError, PointerAction, Pointers, SeatError, Window, WindowControl, WindowId,
    WindowPlacement, WmError,
};
use async_trait::async_trait;
use futures_util::future::join_all;
use tokio::time::{Instant, timeout_at};

use crate::TurnContext;
use crate::chain::Word;
use crate::command::{Command, CommandError, CommandInput, CommandOutput, Hint, Usage};
use crate::commands::wm::{LaunchEnv, LaunchSite, Launches, OpenArgs};
use crate::exec::POLICY_DENIED_EXIT;
use crate::policy::{Approvals, ConfirmationGate, OpenPrompts};
use crate::presentation::{PresentSpec, ReadRoom};
use crate::vision::VisionGate;

mod elements;
mod grant;
mod lines;
mod look;
mod never;
mod output;
mod own_seat;
mod seat;
mod setup;
mod texts;
mod windows;

pub(crate) use elements::ListedElements;
pub(crate) use grant::GrantedApps;
pub(crate) use look::LookedWindows;
pub(crate) use output::OwnOutput;
pub(crate) use own_seat::OwnSeatUse;
pub(crate) use seat::SharedSeat;

use elements::{Element, Numbered, Shown, ViewedWindow};
use grant::{AppGrants, AskedWindow};
use lines::{MAX_NAME_CHARS, Place, SCROLLED_OUT_HEADING, untrusted_line};
use look::{ContentSize, ImagePoint, PointerOp, Pointing};
use never::{KeysRefused, NeverTarget};
use own_seat::{OwnSeatInput, OwnSendError};
use seat::{Keys, PointError, Pointed, SeatInput, SendError, Sent};
use setup::{NoTree, Offered, SWITCH_COST, SWITCH_ON, Survey, readable_frame};
use texts::{HeldText, is_read_for_text};
use windows::{
    AppFrames, WindowRow, WindowTarget, app_frames, names_processes, window_row, window_rows,
};

const NAME: &str = "ui";

const TREE_LIMITS: WalkLimits = WalkLimits {
    max_nodes: 6000,
    deadline: Duration::from_secs(5),
};

/// How long one `ui tree` reads the text of elements that have no name.
const TEXT_DEADLINE: Duration = Duration::from_secs(3);

const NAMING_TEXT_CHARS: usize = 2 * MAX_NAME_CHARS;

const UNNAMED_APP: &str = "-";

const SYNOPSIS: &str =
    "windows, or ui setup, or ui tree <window>, or ui press|focus|text <n>, or ui set <n> <text>";

const KEYS_SYNOPSIS: &str = ", or ui type <n> <text>, or ui key <window> <chord>";

const KEYS_SYNOPSIS_BY_SEAT: &str =
    ", or ui type [--seat shared] <n> <text>, or ui key [--seat shared] <window> <chord>";

const LOOK_SYNOPSIS: &str = ", or ui look <window>";

const POINT_SYNOPSIS: &str = ", or ui click <window> <x> <y>, or ui scroll <window> <x> <y> \
    <up|down|left|right> [<notches>]";

const POINT_SYNOPSIS_BY_SEAT: &str = ", or ui click [--seat shared] <window> <x> <y>, or ui \
    scroll [--seat shared] <window> <x> <y> <up|down|left|right> [<notches>]";

const OPEN_SYNOPSIS: &str = ", or ui open <app|file> [file|url...]";

const OPEN_SYNOPSIS_BY_OUTPUT: &str = ", or ui open [--output user] <app|file> [file|url...]";

const SUBCOMMAND_NAMES: &str = "windows, setup, tree, press, focus, set, text";

const KEYS_SUBCOMMAND_NAMES: &str = ", type, key";

const LOOK_SUBCOMMAND_NAME: &str = ", look";

const POINT_SUBCOMMAND_NAMES: &str = ", click, scroll";

const OPEN_SUBCOMMAND_NAME: &str = ", open";

const READS_AND_ACTS: &str = "Read what a window shows as text, and act on what it shows, \
    through the session's accessibility bus.";

const SENDS_NO_KEY: &str = " Nothing here sends a key.";

const SENDS_KEYS: &str = " `type` and `key` send keys from a keyboard on the user's own seat; \
    nothing else here sends a key.";

const SENDS_KEYS_FROM_OWN_SEAT: &str = " `type` and `key` send keys from a keyboard on a seat \
    of your own, or with `--seat shared` from one on the user's seat; nothing else here sends \
    a key.";

const MOVES_NO_POINTER: &str = " Nothing here moves the user's pointer.";

const POINTS: &str = " `click` and `scroll` move the user's own pointer; nothing else here \
    does.";

const POINTS_FROM_OWN_SEAT: &str = " `click` and `scroll` use the pointer of your own seat, or \
    with `--seat shared` the user's own pointer; nothing else here moves the user's pointer.";

const SUBCOMMANDS: &str = " The user is \
    asked before the first read of an app's windows in a turn. A terminal, a window that \
    holds one and a prompt for a password are never read. An action waits while the user has a prompt to answer.\n\
    \n\
    Subcommands:\n  \
    windows           TSV: id, app, tree (yes, or no and why the window cannot\n                    \
    be read), title\n  \
    setup             whether accessibility is on for the session, and for each\n                    \
    window that cannot be read the change that would let it\n                    \
    be, with what that change costs\n  \
    tree <window>     what the window shows, one element a line:\n                    \
    <n> <role> \"<name>\" = \"<content>\" [<states>]\n                    \
    the content is what a field holds; text with no name of its\n                    \
    own is listed by how it starts; what a page has scrolled\n                    \
    out of view comes last, and is acted on like the rest\n  \
    press <n>         do the element's action: press a button, follow a link,\n                    \
    toggle a check box\n  \
    focus <n>         give the element the keyboard focus\n  \
    set <n> <text>    replace the text of an editable element; some apps,\n                    \
    browsers among them, do not take text this way\n  \
    text <n>          print all the text the element holds\n";

const KEYS_SUBCOMMANDS: &str = "  \
    type <n> <text>   focus the editable element, then type the text key by key\n                    \
    as the user would, for a field `set` does not change, as in\n                    \
    a browser; a line break in the text is Enter\n  \
    key <window> <chord>\n                    \
    strike one key where the focus is in the window: enter, tab,\n                    \
    escape, backspace, delete, insert, home, end, pageup,\n                    \
    pagedown, left, right, up, down, space, f1 to f12, or one\n                    \
    character, with ctrl, alt and shift held as in ctrl+a\n";

const LOOK_SUBCOMMAND: &str = "  \
    look <window>     attach what the window shows as an image: for a window\n                    \
    `ui windows` marks `no`, and for what `tree` does not list\n                    \
    in one it reads, such as a canvas or a game\n";

const POINT_SUBCOMMANDS: &str = "  \
    click <window> <x> <y>\n                    \
    click the left button at a position in the image the last\n                    \
    `look` at the window attached\n  \
    scroll <window> <x> <y> <up|down|left|right> [<notches>]\n                    \
    turn the wheel at such a position, by a few notches or by\n                    \
    the number you give\n";

const OPEN_SUBCOMMAND: &str = "  \
    open <app|file> [file|url...]\n                    \
    launch an installed application by its desktop id, as in\n                    \
    ui open firefox https://example.org, or open a file in the\n                    \
    user's default application for it; the user confirms the\n                    \
    launch, and the window shows in `ui windows` once it is up\n";

const NUMBERS: &str = "\n\
    <window> is an id from `ui windows`. <n> is a number from `ui tree`. An element \
    keeps its number for as long as `ui tree` lists it, and a number works only while \
    its element is in the latest `ui tree` of its window in this turn: read the window \
    again after an action to see what it changed.\n";

const LOOKS: &str = "\n\
    `look` captures a window only while an output shows it and no other window lies over \
    it, and attaches nothing of any other window.\n";

const POSITIONS: &str = "\n\
    <x> and <y> are a position in the image `look` attached, which is always 1000 pixels \
    wide and 1000 high: 0 0 is its top left corner, 1000 1000 its bottom right and 500 500 \
    its middle, so a position in pixels is also one in thousandths of the image. The window \
    starts at 0 0 and its longer side fills the image; `look` says where its other side \
    ends, and the grey past that is no part of it. A position holds only for what the last \
    `look` showed, so look at a window before you click or scroll in it, and again after, \
    to see what that changed. Where `tree` lists an element, `press` it instead: a position can miss. No key \
    reaches a window that `ui windows` marks `no`.\n";

const OWN_POINTER: &str = "\n\
    `click` and `scroll` go out from the pointer of your own seat, and the user's pointer \
    stays where it is. An app that takes nothing from your seat shows no change in the next \
    `look`: then put `--seat shared` after `click` or `scroll` to use the user's own \
    pointer, which jumps to where you point. The user is asked once in a turn before the \
    first use of it.\n";

const SHARED_POINTER: &str = "\n\
    `click` and `scroll` move the user's own pointer, which jumps to where you point, so the \
    user is asked once in a turn before the first.\n";

const SEAT: &str = "\n\
    Keys from the user's seat go to whichever window has the focus, so the user is asked \
    once in a turn before the first `type` or `key`, and nothing is sent while another \
    window has the focus. The user's compositor may have bound a chord that holds ctrl or \
    alt or strikes a function key, so they are asked before each such chord too: strike \
    one only where `press`, `set` and `type` do not do the same.";

const OWN_SEAT: &str = "\n\
    Keys go out from a seat of your own, whose focus and pointer the user's seat does not \
    share: the user keeps working while you type, and is not asked. Your seat's pointer \
    gives the window the focus, which it can only in a window that an output shows. An app \
    takes keys from your seat only if it was started after the seat was made, and a few apps \
    never do: when a field holds after `type` what it held before, `type` fails and says so. \
    Then, and for a window no output shows, put `--seat shared` after `type` or `key` to \
    send from a keyboard on the user's seat instead.\n\
    \n\
    Keys from the user's seat go to whichever window has the focus, so the user is asked \
    once in a turn before the first send from it, and nothing is sent while another window \
    has the focus. On either seat the user's compositor may have bound a chord that holds \
    ctrl or alt or strikes a function key, so they are asked before each such chord: strike \
    one only where `press`, `set` and `type` do not do the same.";

const OWN_OUTPUT: &str = "\n\
    A window `open` launches goes to an output of your own, which no monitor shows: the \
    user's screen does not change, and you read and act in the window as in any other. \
    `open --output user` puts it on the user's focused workspace instead, for a window the \
    user is to see or one that is to stay open. Your output is removed when your turn ends, \
    and the windows on it are closed.\n";

const FOCUS_IS_MOVED: &str = " The window is given the focus for each send, and the window \
    that had it gets it back when your turn ends.\n";

const SHARED_FOCUS_IS_MOVED: &str = " For a send from the user's seat the window is given \
    their focus, and the window that had it gets it back when your turn ends.\n";

const FOCUS_IS_THE_USERS: &str = " Only the user can give the window the focus here: a send \
    waits a few seconds for it, then fails.\n";

const TREE_USAGE: &str = "ui tree <window>, with an id from ui windows";

const SETUP_USAGE: &str = "ui setup";

const SEE_SETUP: &str = "ui setup, which says what each needs and what it costs";

const UNLISTED_WINDOWS: &str = "accessibility is off for the session, and a window whose app \
    publishes nothing is not listed here: ui setup says what that needs";

const SET_USAGE: &str = "ui set <n> <text>";

const TYPE_USAGE: &str = "ui type <n> <text>, with a number from ui tree";

const KEY_USAGE: &str = "ui key <window> <chord>, with an id from ui windows and a chord \
    such as enter or ctrl+a";

const SEAT_USAGE: &str = "--seat own or --seat shared, before the other arguments";

const LOOK_USAGE: &str = "ui look <window>, with an id from ui windows";

const CLICK_USAGE: &str = "ui click <window> <x> <y>, with an id from ui windows and a \
    position in the image ui look attached, which is 1000 pixels wide and 1000 high";

const SCROLL_USAGE: &str = "ui scroll <window> <x> <y> <up|down|left|right> [<notches>], with \
    a position as ui click takes it";

const AFTER_POINTER_IN_USE: &str = "again once the user has let go of their pointer";

const LOOKED: &str = "attached as an image 1000 pixels wide and 1000 high; the window is the \
    part of it from 0 0 at the top left to ";

const POSITIONS_IN_IMAGE: &str = ", and a position is its x and y in that image";

const OPEN_USAGE: &str = "ui open <app|file> [file|url...], with a desktop id such as firefox";

const OPEN_USAGE_BY_OUTPUT: &str = "ui open [--output own|user] <app|file> [file|url...], with \
    a desktop id such as firefox";

const TO_SHARED_SEAT: &str = "the same command with --seat shared, which sends from the user's \
    seat once they allow it";

const ON_OWN_OUTPUT: &str = "on the agent's own output, which no monitor shows,";

const ON_FOCUSED_WORKSPACE: &str = "on the focused workspace";

const WAITED_ON_PROMPT: &str = "ui did nothing: it acts only once the user has answered every \
    prompt that is open, and one still was. Run it again after the user has answered.";

/// The apps `ui` works with unasked.
#[derive(Debug, Clone)]
pub struct UiApprovals {
    /// The apps whose windows are read and acted in without asking.
    pub windows: Arc<Approvals>,
    /// The apps launched without asking.
    pub launches: Arc<Approvals>,
}

/// The help of the subcommands one ability of the compositor adds.
#[derive(Debug, Default)]
struct HelpPart {
    synopsis: &'static str,
    /// What the opening paragraph says of them.
    reach: &'static str,
    subcommands: &'static str,
    notes: String,
}

/// `ui <subcommand> [args]`: reads the user's windows over the accessibility bus and
/// acts on what they show, from the LLM's `run` tool.
#[derive(Debug)]
pub struct UiCommand {
    client: Arc<AccessibilityClient>,
    compositor: &'static str,
    /// The compositor's window list; `None` where it has none.
    windows: Option<Arc<dyn WindowControl>>,
    /// What `look`, `click` and `scroll` find a window with; `None` where the compositor
    /// does not say where a window is.
    sight: Option<Sight>,
    /// What `type`, `key`, `click` and `scroll` send with on the user's seat; `None`
    /// where the compositor makes no keyboards.
    input: Option<SeatInput>,
    /// What makes the pointer `click` and `scroll` use on the user's seat; `None` where
    /// the compositor makes none.
    pointers: Option<Arc<dyn Pointers>>,
    /// What they send with from a seat of the agent's own; `None` where it gets none.
    own_input: Option<OwnSeatInput>,
    /// What `open` launches through; `None` where the compositor launches nothing.
    launcher: Option<Arc<dyn Launcher>>,
    /// What makes the output `open` puts windows on; `None` where the agent gets none.
    outputs: Option<Arc<dyn HeadlessOutputs>>,
    launches: Launches,
    room: ReadRoom,
    grants: AppGrants,
    open_prompts: OpenPrompts,
    vision: Arc<VisionGate>,
}

impl UiCommand {
    /// A `ui` command over `client` and the windows of `compositor`, with what its abilities add.
    /// It asks `gate` before an app or a launch `approved` lacks, acts only while `open_prompts`
    /// counts none, and attaches an image only while `vision` says the model takes one.
    pub fn new(
        client: Arc<AccessibilityClient>,
        compositor: &Abilities,
        output: &PresentSpec,
        gate: Arc<dyn ConfirmationGate>,
        approved: UiApprovals,
        open_prompts: OpenPrompts,
        vision: Arc<VisionGate>,
    ) -> Self {
        let input = SeatInput::new(
            compositor,
            Arc::clone(&client),
            Arc::clone(&gate),
            open_prompts.clone(),
        );
        let own_input = compositor.own_seat.clone().map(|seat| {
            OwnSeatInput::new(
                seat,
                Arc::clone(&client),
                Arc::clone(&gate),
                open_prompts.clone(),
            )
        });
        Self {
            client,
            compositor: compositor.name,
            windows: compositor.windows.clone(),
            sight: Sight::of(compositor),
            input,
            pointers: compositor.pointers.clone(),
            own_input,
            launcher: compositor.launcher.clone(),
            outputs: compositor.own_output.clone(),
            launches: Launches::new(Arc::clone(&gate), approved.launches, LaunchEnv::Accessible),
            room: ReadRoom::within(output),
            grants: AppGrants::new(gate, approved.windows),
            open_prompts,
            vision,
        }
    }

    fn input(&self, op: &str) -> Result<&SeatInput, CommandError> {
        self.input
            .as_ref()
            .ok_or_else(|| self.lacks(op, Ability::Keyboards))
    }

    fn pointers(&self, op: &str) -> Result<&dyn Pointers, CommandError> {
        self.pointers
            .as_deref()
            .ok_or_else(|| self.lacks(op, Ability::Pointers))
    }

    fn sight(&self, op: &str) -> Result<&Sight, CommandError> {
        self.sight
            .as_ref()
            .ok_or_else(|| self.lacks(op, Ability::WindowPlacement))
    }

    /// Whether `click` and `scroll` are offered: the compositor says where a window is
    /// and has a pointer to send there.
    fn points(&self) -> bool {
        self.sight.is_some() && self.input.is_some() && self.pointers.is_some()
    }

    fn lacks(&self, op: &str, ability: Ability) -> CommandError {
        CommandError::new(
            2,
            format_args!("{op}: {} has no {ability}", self.compositor),
            Hint::Available,
            self.subcommand_names(),
        )
    }

    fn subcommand_names(&self) -> String {
        let look = self.sight.as_ref().map_or("", |_| LOOK_SUBCOMMAND_NAME);
        let keys = self.input.as_ref().map_or("", |_| KEYS_SUBCOMMAND_NAMES);
        let point = if self.points() {
            POINT_SUBCOMMAND_NAMES
        } else {
            ""
        };
        let open = self.launcher.as_ref().map_or("", |_| OPEN_SUBCOMMAND_NAME);
        format!("{SUBCOMMAND_NAMES}{look}{keys}{point}{open}")
    }

    /// The seat a send of `op` goes out from, with the arguments after a leading
    /// `--seat <own|shared>`: without one the agent's own, where it has one.
    fn seat<'a>(
        &self,
        op: &str,
        args: &'a [Word],
    ) -> Result<(SendSeat<'_>, &'a [Word]), CommandError> {
        let shared = self.input(op)?;
        let (named, rest) = match args {
            [flag, name, rest @ ..] if flag == "--seat" => (Some(name.as_str()), rest),
            _ => (None, args),
        };
        let seat = match (named, &self.own_input) {
            (None | Some("own"), Some(own)) => SendSeat::Own(own),
            (None | Some("shared"), _) => SendSeat::Shared(shared),
            (Some("own"), None) => return Err(self.lacks(op, Ability::OwnSeat)),
            (Some(other), _) => {
                return Err(CommandError::usage(
                    format_args!("{op}: '{other}' is not a seat"),
                    SEAT_USAGE,
                ));
            }
        };
        Ok((seat, rest))
    }

    /// Whether `open` puts its window on the agent's own output, with the arguments
    /// after a leading `--output <own|user>`: without one it does, where there is one.
    fn output<'a>(
        &self,
        args: &'a [Word],
    ) -> Result<(Option<&dyn HeadlessOutputs>, &'a [Word]), CommandError> {
        let (named, rest) = match args {
            [flag, name, rest @ ..] if flag == "--output" => (Some(name.as_str()), rest),
            _ => (None, args),
        };
        let outputs = match (named, self.outputs.as_deref()) {
            (None | Some("own"), Some(outputs)) => Some(outputs),
            (None | Some("user"), _) => None,
            (Some("own"), None) => return Err(self.lacks("open", Ability::OwnOutput)),
            (Some(other), _) => {
                return Err(CommandError::usage(
                    format_args!("open: '{other}' is not an output to open on"),
                    self.open_usage(),
                ));
            }
        };
        Ok((outputs, rest))
    }

    fn open_usage(&self) -> &'static str {
        if self.outputs.is_some() {
            OPEN_USAGE_BY_OUTPUT
        } else {
            OPEN_USAGE
        }
    }

    /// The compositor's windows, none when it lists none or cannot be asked, and
    /// every frame on the accessibility bus.
    async fn windows(&self, op: &str) -> Result<(Vec<Window>, Vec<AppFrames>), CommandError> {
        let listed = match &self.windows {
            Some(compositor) => compositor.list_windows().await.unwrap_or_else(|error| {
                tracing::debug!(target: "assistd::tools", "ui: no window list: {error}");
                Vec::new()
            }),
            None => Vec::new(),
        };
        let frames = app_frames(&self.client)
            .await
            .map_err(|error| bus_error(op, &error))?;
        Ok((listed, frames))
    }

    async fn list_windows(&self) -> Result<CommandOutput, CommandError> {
        let (listed, frames) = self.windows("windows").await?;
        let rows = window_rows(&listed, &frames);
        let survey = Survey::of(&self.client, &rows).await;
        let mut out = String::new();
        for (row, no_tree) in rows.iter().zip(&survey.no_trees) {
            let tree = match no_tree {
                None => "yes".to_owned(),
                Some(cause) => format!("no: {cause}"),
            };
            let _ = writeln!(
                out,
                "{}\t{}\t{tree}\t{}",
                row.target,
                app_label(row),
                untrusted_line(&row.title, MAX_NAME_CHARS)
            );
        }
        out.push_str(&setup_note(&survey, names_processes(&listed)));
        Ok(CommandOutput::ok(out.into_bytes()))
    }

    async fn setup(&self, args: &[Word]) -> Result<CommandOutput, CommandError> {
        if !args.is_empty() {
            return Err(CommandError::usage("setup takes no argument", SETUP_USAGE));
        }
        let (listed, frames) = self.windows("setup").await?;
        let rows = window_rows(&listed, &frames);
        let survey = Survey::of(&self.client, &rows).await;
        let offered = Offered {
            open: self.launcher.is_some(),
            look: self.sight.is_some(),
        };
        let report = survey.report(&rows, names_processes(&listed), offered);
        Ok(CommandOutput::ok(report.into_bytes()))
    }

    async fn tree(&self, turn: &TurnContext, args: &[Word]) -> Result<CommandOutput, CommandError> {
        let [id] = args else {
            return Err(CommandError::usage("tree takes one window", TREE_USAGE));
        };
        let target: WindowTarget = id.as_str().parse().map_err(|_| {
            CommandError::usage(format_args!("tree: '{id}' is not a window id"), TREE_USAGE)
        })?;
        let (window, mut tree) = self.read_window(turn, target).await?;
        let places = lines::places(&tree);
        let is_in_window = |index: usize| places[index] != Place::Hidden;
        let named_by_text = |index, node: &Node| is_in_window(index) && is_read_for_text(node);
        let held = self
            .held_texts(&tree, named_by_text, NAMING_TEXT_CHARS)
            .await;
        texts::name_by_text(&mut tree, &held);
        let listing = lines::listed(&tree, &places);
        let shows_content = |index, node: &Node| is_in_window(index) && lines::shows_content(node);
        let contents = self.held_texts(&tree, shows_content, MAX_NAME_CHARS).await;
        let listed: Vec<Shown> = listing
            .elements
            .iter()
            .map(|&index| {
                let content = contents[index].as_ref().map(|held| held.text.as_str());
                lines::shown(&tree.nodes[index].node, content)
            })
            .collect();
        let fitting = lines::fitting(&listed, listing.on_screen, self.room);
        let left_out = listed.len() - fitting;
        let shown: Vec<Shown> = listed.into_iter().take(fitting).collect();
        let numbers = turn.listed_elements().relist(&window, shown.clone());

        let mut out = format!(
            "window {} ({}): {}\n",
            window.target, window.app, window.title
        );
        for (position, (number, element)) in numbers.iter().zip(&shown).enumerate() {
            if position == listing.on_screen {
                out.push_str(SCROLLED_OUT_HEADING);
            }
            let _ = writeln!(out, "{number} {}{}", element.label, element.held);
        }
        out.push_str(&listing_notes(fitting, left_out, tree.stopped));
        Ok(CommandOutput::ok(out.into_bytes()).touching([viewed(&window)]))
    }

    /// The window `target` names, unless it is one `ui` never reads or acts in.
    async fn target_row(&self, op: &str, target: WindowTarget) -> Result<WindowRow, CommandError> {
        let (listed, frames) = self.windows(op).await?;
        let row = window_row(target, &listed, &frames).ok_or_else(|| no_window(op, target))?;
        match NeverTarget::of_window(&row).await {
            Some(never) => Err(never_target(op, target, never)),
            None => Ok(row),
        }
    }

    /// Have the user grant the app of `row`, as `app` and `title` label it, to the agent
    /// of `turn`, unless they have.
    async fn granted(
        &self,
        turn: &TurnContext,
        op: &str,
        row: &WindowRow,
        (app, title): (&str, &str),
    ) -> Result<(), CommandError> {
        let id = row.target.to_string();
        let asked = AskedWindow {
            op,
            id: &id,
            app: (!row.app.is_empty()).then_some(app),
            title,
        };
        if self.grants.granted(turn, asked).await {
            Ok(())
        } else {
            Err(not_granted(op))
        }
    }

    async fn granted_window(
        &self,
        turn: &TurnContext,
        op: &str,
        target: WindowTarget,
    ) -> Result<ViewedWindow, CommandError> {
        let row = self.target_row(op, target).await?;
        let frame = readable_frame(&self.client, &row)
            .await
            .map_err(|cause| self.unreadable_window(op, target, cause))?;
        let window = ViewedWindow {
            target,
            frame: frame.reference.clone(),
            pid: row.pid,
            app: app_label(&row),
            title: untrusted_line(&row.title, MAX_NAME_CHARS),
        };
        self.granted(turn, op, &row, (&window.app, &window.title))
            .await?;
        Ok(window)
    }

    /// The window `target` names once the user has granted its app, whether or not it
    /// has a tree: one the compositor lists, which alone has a rectangle.
    async fn granted_listed_window(
        &self,
        turn: &TurnContext,
        op: &str,
        target: WindowTarget,
    ) -> Result<ListedWindow, CommandError> {
        let WindowTarget::Compositor(id) = target else {
            return Err(CommandError::failed(
                format_args!(
                    "{op}: window {target} is not one {} lists, so it has no rectangle",
                    self.compositor
                ),
                Hint::Use,
                "ui windows to see the ids",
            ));
        };
        let row = self.target_row(op, target).await?;
        let window = ListedWindow {
            id,
            app: app_label(&row),
            title: untrusted_line(&row.title, MAX_NAME_CHARS),
            row,
        };
        self.granted(turn, op, &window.row, (&window.app, &window.title))
            .await?;
        Ok(window)
    }

    /// Refuse `window` if it is or holds a terminal now, by its process or by any tree that
    /// may be its own. Fails when one of those trees cannot be read, unless its frame has gone
    /// and another is left.
    async fn holds_no_terminal(&self, op: &str, window: &ListedWindow) -> Result<(), CommandError> {
        let target = window.row.target;
        if let Some(never) = NeverTarget::of_window(&window.row).await {
            return Err(never_target(op, target, never));
        }
        let frames = window.row.frame.candidates().iter();
        let walks = frames.map(|frame| self.client.tree(&frame.reference, TREE_LIMITS));
        let walked = join_all(walks).await;
        let all_gone = !walked.is_empty()
            && walked
                .iter()
                .all(|tree| matches!(tree, Err(AccessibilityError::NodeGone)));
        if all_gone {
            return Err(no_window(op, target));
        }
        for tree in walked {
            match tree {
                Ok(tree) if tree.nodes.is_empty() => {
                    return Err(unchecked(op, target, "its app did not answer in time"));
                }
                Ok(tree) => {
                    if let Some(never) = NeverTarget::of_tree(&tree) {
                        return Err(never_target(op, target, never));
                    }
                }
                Err(AccessibilityError::NodeGone) => {}
                Err(error) => return Err(unchecked(op, target, error)),
            }
        }
        Ok(())
    }

    async fn tree_without_terminal(
        &self,
        op: &str,
        target: WindowTarget,
        frame: &NodeRef,
    ) -> Result<Tree, CommandError> {
        let tree = self.client.tree(frame, TREE_LIMITS).await;
        let tree = tree.map_err(|error| match error {
            AccessibilityError::NodeGone => no_window(op, target),
            error => bus_error(op, &error),
        })?;
        match NeverTarget::of_tree(&tree) {
            Some(never) => Err(never_target(op, target, never)),
            None => Ok(tree),
        }
    }

    fn unreadable_window(&self, op: &str, target: WindowTarget, cause: NoTree) -> CommandError {
        let looked_at = matches!(target, WindowTarget::Compositor(_)) && self.sight.is_some();
        let recovery = match (looked_at, cause.needs_setup()) {
            (true, true) => format!("ui look {target} to see it as an image, or {SEE_SETUP}"),
            (true, false) => format!("ui look {target} to see it as an image"),
            (false, true) => SEE_SETUP.to_owned(),
            (false, false) => "ui windows to see what can be read".to_owned(),
        };
        CommandError::failed(
            format_args!("{op}: window {target} cannot be read: {cause}"),
            Hint::Use,
            recovery,
        )
    }

    async fn read_window(
        &self,
        turn: &TurnContext,
        target: WindowTarget,
    ) -> Result<(Arc<ViewedWindow>, Tree), CommandError> {
        let window = self.granted_window(turn, "tree", target).await?;
        if let Some(never) = NeverTarget::of_running(window.pid).await {
            return Err(never_target("tree", target, never));
        }
        let tree = self
            .tree_without_terminal("tree", target, &window.frame)
            .await?;
        Ok((Arc::new(window), tree))
    }

    /// At most `max_chars` characters of the text of each element of `tree` that
    /// `wanted` picks, read until [`TEXT_DEADLINE`] has passed.
    async fn held_texts(
        &self,
        tree: &Tree,
        wanted: impl Fn(usize, &Node) -> bool,
        max_chars: usize,
    ) -> Vec<Option<HeldText>> {
        let deadline = Instant::now() + TEXT_DEADLINE;
        let mut held = vec![None; tree.nodes.len()];
        let nodes = tree.nodes.iter().map(|element| &element.node);
        let wanted_nodes = held
            .iter_mut()
            .zip(nodes)
            .enumerate()
            .filter(|(index, (_, node))| wanted(*index, node));
        for (_, (text, node)) in wanted_nodes {
            let read = self.held_text(&node.reference, max_chars);
            match timeout_at(deadline, read).await {
                Ok(Ok(read)) => *text = Some(read),
                Ok(Err(AccessibilityError::NotConnected)) | Err(_) => break,
                Ok(Err(error)) => {
                    tracing::debug!(target: "assistd::tools", "ui: no text of an element: {error}");
                }
            }
        }
        held
    }

    async fn held_text(
        &self,
        reference: &NodeRef,
        max_chars: usize,
    ) -> Result<HeldText, AccessibilityError> {
        let read = self.client.text(reference, max_chars).await?;
        self.with_embedded(reference, read.text).await
    }

    /// `text`, read of the element at `reference`, with the elements its placeholders
    /// stand for; with none when the app does not say which they are.
    async fn with_embedded(
        &self,
        reference: &NodeRef,
        text: String,
    ) -> Result<HeldText, AccessibilityError> {
        let placeholders = HeldText::placeholders(&text);
        if placeholders == 0 {
            return Ok(HeldText {
                text,
                embedded: Vec::new(),
            });
        }
        let embedded = match self.client.embedded(reference, placeholders).await {
            Ok(embedded) => embedded,
            Err(AccessibilityError::NotConnected) => return Err(AccessibilityError::NotConnected),
            Err(error) => {
                tracing::debug!(target: "assistd::tools", "ui: text read with gaps: {error}");
                Vec::new()
            }
        };
        Ok(HeldText { text, embedded })
    }

    /// The whole text of `element`, of which `text` was read: the text of each element
    /// embedded in it stands in place of its placeholder. Fails when a terminal is among them.
    async fn whole_text(
        &self,
        number: u32,
        element: &Element,
        text: String,
    ) -> Result<String, CommandError> {
        if HeldText::placeholders(&text) == 0 {
            return Ok(text);
        }
        let reference = &element.shown.reference;
        let failed = |error| element_error("text", number, element, &error);
        let of_element = self.with_embedded(reference, text).await.map_err(failed)?;
        let inside = self.client.tree(reference, TREE_LIMITS).await;
        let inside = inside.map_err(failed)?;
        if let Some(never) = NeverTarget::of_subtree(&inside) {
            return Err(never_target("text", element.window.target, never));
        }
        let mut held = self
            .held_texts(&inside, |_, node| is_read_for_text(node), self.room.bytes)
            .await;
        if let Some(first) = held.first_mut() {
            *first = Some(of_element);
        }
        let whole = texts::whole_texts(&inside, &held).into_iter().next();
        Ok(whole.flatten().unwrap_or_default())
    }

    async fn press(
        &self,
        turn: &TurnContext,
        args: &[Word],
    ) -> Result<CommandOutput, CommandError> {
        let (number, element) = one_element(turn, "press", args)?;
        let action = element.shown.press.ok_or_else(|| {
            CommandError::failed(
                format_args!("press: element {number} has no action that presses it"),
                Hint::Use,
                read_again(&element.window),
            )
        })?;
        once_no_prompt_is_open(&self.open_prompts, turn).await;
        self.client
            .do_action(&element.shown.reference, action)
            .await
            .map_err(|error| element_error("press", number, &element, &error))?;
        Ok(acted("pressed", number, &element))
    }

    async fn focus(
        &self,
        turn: &TurnContext,
        args: &[Word],
    ) -> Result<CommandOutput, CommandError> {
        let (number, element) = one_element(turn, "focus", args)?;
        once_no_prompt_is_open(&self.open_prompts, turn).await;
        self.client
            .grab_focus(&element.shown.reference)
            .await
            .map_err(|error| element_error("focus", number, &element, &error))?;
        Ok(acted("focused", number, &element))
    }

    /// Replace an element's text, then read it back: Firefox accepts the call and
    /// changes nothing.
    async fn set(&self, turn: &TurnContext, args: &[Word]) -> Result<CommandOutput, CommandError> {
        let with_text = args.split_first().filter(|(_, text)| !text.is_empty());
        let Some((number, words)) = with_text else {
            return Err(CommandError::usage(
                "set takes an element and its text",
                SET_USAGE,
            ));
        };
        let (number, element) = listed_element(turn, "set", number)?;
        let text = words.iter().map(Word::as_str).collect::<Vec<_>>().join(" ");
        once_no_prompt_is_open(&self.open_prompts, turn).await;
        self.client
            .set_text(&element.shown.reference, &text)
            .await
            .map_err(|error| match error {
                AccessibilityError::NotOffered(_) => CommandError::failed(
                    format_args!("set: element {number} does not take text this way"),
                    Hint::Note,
                    "only an element whose app lets its text be replaced does",
                ),
                error => element_error("set", number, &element, &error),
            })?;
        let read_back = text.chars().count().saturating_add(1);
        match self.client.text(&element.shown.reference, read_back).await {
            Ok(held) if held.text != text => Err(CommandError::failed(
                format_args!(
                    "set: the app accepted the text, and element {number} holds \"{}\"",
                    untrusted_line(&held.text, MAX_NAME_CHARS)
                ),
                Hint::Note,
                "this app does not take text through the accessibility bus",
            )),
            _ => Ok(acted("set the text of", number, &element)),
        }
    }

    async fn text(&self, turn: &TurnContext, args: &[Word]) -> Result<CommandOutput, CommandError> {
        let (number, element) = one_element(turn, "text", args)?;
        let held = self
            .client
            .text(&element.shown.reference, self.room.bytes)
            .await
            .map_err(|error| match error {
                AccessibilityError::NotOffered(_) => CommandError::failed(
                    format_args!("text: element {number} holds no text beside its name"),
                    Hint::Use,
                    read_again(&element.window),
                ),
                error => element_error("text", number, &element, &error),
            })?;
        let cut_by_read = held.text.chars().count() < held.characters;
        let whole = self.whole_text(number, &element, held.text).await?;
        let line = untrusted_line(&whole, usize::MAX);
        let shown = &line[..line.floor_char_boundary(self.room.bytes)];
        let mut out = if shown.is_empty() {
            format!("[element {number} holds no text]\n")
        } else {
            format!("{shown}\n")
        };
        if shown.len() < line.len() || cut_by_read {
            let _ = writeln!(
                out,
                "[cut: the element holds {} characters]",
                held.characters
            );
        }
        Ok(CommandOutput::ok(out.into_bytes()).touching([viewed(&element.window)]))
    }

    async fn type_text(
        &self,
        turn: &TurnContext,
        args: &[Word],
    ) -> Result<CommandOutput, CommandError> {
        let (seat, args) = self.seat("type", args)?;
        let with_text = args.split_first().filter(|(_, text)| !text.is_empty());
        let Some((number, words)) = with_text else {
            return Err(CommandError::usage(
                "type takes an element and its text",
                TYPE_USAGE,
            ));
        };
        let (number, element) = listed_element(turn, "type", number)?;
        let text = words.iter().map(Word::as_str).collect::<Vec<_>>().join(" ");
        if let Some(untypable) = text.chars().find(|character| !is_typable(*character)) {
            return Err(untypable_text(untypable));
        }
        let states = self.client.states(&element.shown.reference).await;
        let states = states.map_err(|error| element_error("type", number, &element, &error))?;
        if !states.contains(State::Editable) {
            return Err(not_editable(number, &element));
        }
        let script = format!("{NAME} type {number} {text}");
        let sent = Sent {
            script: &script,
            window: &element.window,
            element: Some(&element.shown.reference),
            keys: Keys::Text(&text),
        };
        let sending = match seat {
            SendSeat::Shared(keys) => keys.send(turn, sent).await.map_err(|error| match error {
                SendError::Element(error) => unfocusable(number, &element, &error),
                error => self.send_error("type", &element.window, error),
            }),
            SendSeat::Own(keys) => keys.send(turn, sent).await.map_err(|error| match error {
                OwnSendError::Element(error) => unfocusable(number, &element, &error),
                OwnSendError::NotTaken => not_taken(number, &element),
                error => self.own_send_error("type", &element.window, error),
            }),
        };
        sending.map(|()| acted("typed into", number, &element))
    }

    async fn key(&self, turn: &TurnContext, args: &[Word]) -> Result<CommandOutput, CommandError> {
        let (seat, args) = self.seat("key", args)?;
        let [id, chord] = args else {
            return Err(CommandError::usage(
                "key takes a window and one chord",
                KEY_USAGE,
            ));
        };
        let target: WindowTarget = id.as_str().parse().map_err(|_| {
            CommandError::usage(format_args!("key: '{id}' is not a window id"), KEY_USAGE)
        })?;
        let chord: Chord = chord
            .as_str()
            .parse()
            .map_err(|error| CommandError::usage(format_args!("key: {error}"), KEY_USAGE))?;
        let window = self.granted_window(turn, "key", target).await?;
        let script = format!("{NAME} key {target} {chord}");
        let sent = Sent {
            script: &script,
            window: &window,
            element: None,
            keys: Keys::Chord(chord),
        };
        match seat {
            SendSeat::Shared(keys) => keys
                .send(turn, sent)
                .await
                .map_err(|error| self.send_error("key", &window, error))?,
            SendSeat::Own(keys) => keys
                .send(turn, sent)
                .await
                .map_err(|error| self.own_send_error("key", &window, error))?,
        }
        let line = format!("sent {chord} to window {target} ({})\n", window.app);
        Ok(CommandOutput::ok(line.into_bytes()).touching([viewed(&window)]))
    }

    async fn look(&self, turn: &TurnContext, args: &[Word]) -> Result<CommandOutput, CommandError> {
        let sight = self.sight("look")?;
        let [id] = args else {
            return Err(CommandError::usage("look takes one window", LOOK_USAGE));
        };
        let target: WindowTarget = id.as_str().parse().map_err(|_| {
            CommandError::usage(format_args!("look: '{id}' is not a window id"), LOOK_USAGE)
        })?;
        if !self.vision.supported() {
            return Err(CommandError::failed(
                "look: the model has no vision encoder, so no window can be shown to it",
                Hint::Note,
                "only what ui tree lists can be worked with",
            ));
        }
        let window = self.granted_listed_window(turn, "look", target).await?;
        self.holds_no_terminal("look", &window).await?;
        let placement = sight.placement.as_ref();
        let shown = placed(placement, "look", &window).await?;
        let png = look::captured(sight.display, shown.content).await?;
        if placed(placement, "look", &window).await? != shown {
            return Err(moved_during_capture(&window));
        }
        turn.looked_windows()
            .looked_at(window.id, ContentSize::of(shown));
        let positions = if self.points() {
            POSITIONS_IN_IMAGE
        } else {
            ""
        };
        let end = ContentSize::of(shown).end_in_image();
        let text = format!("{}\n{LOOKED}{end}{positions}\n", window.heading());
        let image = Attachment::Image {
            mime: ImageMime::Png,
            bytes: png,
        };
        Ok(CommandOutput {
            attachments: vec![image],
            ..CommandOutput::ok(text.into_bytes()).touching([window.viewed()])
        })
    }

    async fn point(
        &self,
        turn: &TurnContext,
        op: PointerOp,
        args: &[Word],
    ) -> Result<CommandOutput, CommandError> {
        let name = op.name();
        let abilities = PointerAbilities {
            placement: self.sight(name)?.placement.as_ref(),
            pointers: self.pointers(name)?,
        };
        let (seat, args) = self.seat(name, args)?;
        let pointing = op.parse(args).map_err(|what| {
            let usage = match op {
                PointerOp::Click => CLICK_USAGE,
                PointerOp::Scroll => SCROLL_USAGE,
            };
            CommandError::usage(format_args!("{name}: {what}"), usage)
        })?;
        let window = self
            .pointed_window(name, turn, abilities, seat, pointing)
            .await?;
        let line = format!(
            "{} at {} in {}; ui look {} shows what that changed\n",
            pointing.done(),
            pointing.at,
            window.label(),
            window.id
        );
        Ok(CommandOutput::ok(line.into_bytes()).touching([window.viewed()]))
    }

    /// Do what `pointing` asks from `seat`, in the window it names, once the user has
    /// granted its app and answered every open prompt: at the position its grid point has
    /// on screen then, and only if the window is as the agent last looked at it.
    async fn pointed_window(
        &self,
        op: &str,
        turn: &TurnContext,
        abilities: PointerAbilities<'_>,
        seat: SendSeat<'_>,
        pointing: Pointing,
    ) -> Result<ListedWindow, CommandError> {
        let window = self
            .granted_listed_window(turn, op, pointing.target)
            .await?;
        let looked = turn
            .looked_windows()
            .size_at_look(window.id)
            .ok_or_else(|| not_looked_at(op, &window))?;
        if let SendSeat::Shared(shared) = seat {
            let script = format!("{NAME} {op} {} {}", window.id, pointing.at);
            let pointed = Pointed {
                script: &script,
                app: &window.app,
                title: &window.title,
            };
            let allowed = shared
                .pointer_allowed(turn, abilities.pointers, pointed)
                .await;
            allowed.map_err(|error| shared_point_error(op, &error))?;
        }
        once_no_prompt_is_open(&self.open_prompts, turn).await;
        self.holds_no_terminal(op, &window).await?;
        let content = placed(abilities.placement, op, &window).await?;
        if ContentSize::of(content) != looked {
            return Err(resized_since_look(op, &window));
        }
        let at = pointing
            .at
            .in_layout(content)
            .ok_or_else(|| beside_the_window(op, &window, pointing.at, looked))?;
        self.send_pointer(op, turn, seat, &window, at, pointing.action)
            .await?;
        Ok(window)
    }

    async fn send_pointer(
        &self,
        op: &str,
        turn: &TurnContext,
        seat: SendSeat<'_>,
        window: &ListedWindow,
        at: LayoutPoint,
        action: PointerAction,
    ) -> Result<(), CommandError> {
        match seat {
            SendSeat::Own(own) => own
                .point(turn, at, action)
                .await
                .map_err(|error| self.own_point_error(op, window, &error)),
            SendSeat::Shared(shared) => shared
                .point(turn, window.id, at, action)
                .await
                .map_err(|error| shared_point_error(op, &error)),
        }
    }

    fn own_point_error(&self, op: &str, window: &ListedWindow, error: &SeatError) -> CommandError {
        match error {
            SeatError::InUse => CommandError::failed(
                format_args!("{op}: another agent is using the seat agents share"),
                Hint::Try,
                format_args!("again once it is done, or {TO_SHARED_SEAT}"),
            ),
            SeatError::DevicesMoved => CommandError::failed(
                format_args!(
                    "{op}: an input device changed seat in {}, which can move your pointer to \
                     the user's seat, so nothing was done",
                    self.compositor
                ),
                Hint::Use,
                format_args!("{}, then the command again", look_again(window)),
            ),
            error => CommandError::failed(
                format_args!("{op}: the pointer on your seat stopped: {error}"),
                Hint::Use,
                look_again(window),
            ),
        }
    }

    async fn open(&self, turn: &TurnContext, args: &[Word]) -> Result<CommandOutput, CommandError> {
        let Some(launcher) = &self.launcher else {
            return Err(self.lacks("open", Ability::Launching));
        };
        let (own_outputs, args) = self.output(args)?;
        let args = OpenArgs::parse(args)
            .map_err(|what| CommandError::usage(format_args!("open: {what}"), self.open_usage()))?;
        if args.workspace.is_some() {
            return Err(CommandError::usage(
                "open: --workspace is an option of wm open",
                self.open_usage(),
            ));
        }
        if !launcher.is_connected() {
            return Err(compositor_error("open", &WmError::Disconnected));
        }
        let place = if own_outputs.is_some() {
            ON_OWN_OUTPUT
        } else {
            ON_FOCUSED_WORKSPACE
        };
        let site = LaunchSite { tool: NAME, place };
        let launch = self.launches.confirmed_launch(turn, site, args).await?;
        let failed = |error: WmError| compositor_error(format_args!("open {}", launch.app), &error);
        let place = match own_outputs {
            Some(outputs) => {
                let output = turn.own_output().exec(outputs, &launch.command).await;
                format!("on your own output {}", output.map_err(failed)?)
            }
            None => {
                let launched = launcher.exec(None, &launch.command).await;
                launched.map_err(failed)?;
                "on the user's focused workspace".to_owned()
            }
        };
        let line = format!(
            "opened {} {place}; it starts in the background, so run `ui windows` to see its \
             window once it appears\n",
            launch.app
        );
        Ok(CommandOutput::ok(line.into_bytes()))
    }

    fn look_help(&self) -> HelpPart {
        if self.sight.is_none() {
            return HelpPart::default();
        }
        HelpPart {
            synopsis: LOOK_SYNOPSIS,
            reach: "",
            subcommands: LOOK_SUBCOMMAND,
            notes: LOOKS.to_owned(),
        }
    }

    fn keys_help(&self) -> HelpPart {
        let Some(input) = &self.input else {
            return HelpPart {
                reach: SENDS_NO_KEY,
                ..HelpPart::default()
            };
        };
        let by_seat = self.own_input.is_some();
        let focus = match (input.moves_focus(), by_seat) {
            (true, true) => SHARED_FOCUS_IS_MOVED,
            (true, false) => FOCUS_IS_MOVED,
            (false, _) => FOCUS_IS_THE_USERS,
        };
        let (synopsis, reach, seats) = if by_seat {
            (KEYS_SYNOPSIS_BY_SEAT, SENDS_KEYS_FROM_OWN_SEAT, OWN_SEAT)
        } else {
            (KEYS_SYNOPSIS, SENDS_KEYS, SEAT)
        };
        HelpPart {
            synopsis,
            reach,
            subcommands: KEYS_SUBCOMMANDS,
            notes: format!("{seats}{focus}"),
        }
    }

    fn point_help(&self) -> HelpPart {
        if !self.points() {
            return HelpPart {
                reach: MOVES_NO_POINTER,
                ..HelpPart::default()
            };
        }
        let (synopsis, reach, pointer) = if self.own_input.is_some() {
            (POINT_SYNOPSIS_BY_SEAT, POINTS_FROM_OWN_SEAT, OWN_POINTER)
        } else {
            (POINT_SYNOPSIS, POINTS, SHARED_POINTER)
        };
        HelpPart {
            synopsis,
            reach,
            subcommands: POINT_SUBCOMMANDS,
            notes: format!("{POSITIONS}{pointer}"),
        }
    }

    fn open_help(&self) -> HelpPart {
        let (synopsis, own_output) = match (&self.launcher, &self.outputs) {
            (None, _) => return HelpPart::default(),
            (Some(_), None) => (OPEN_SYNOPSIS, ""),
            (Some(_), Some(_)) => (OPEN_SYNOPSIS_BY_OUTPUT, OWN_OUTPUT),
        };
        HelpPart {
            synopsis,
            reach: "",
            subcommands: OPEN_SUBCOMMAND,
            notes: own_output.to_owned(),
        }
    }

    fn own_send_error(&self, op: &str, window: &ViewedWindow, error: OwnSendError) -> CommandError {
        let target = window.target;
        let error = match error {
            OwnSendError::Declined => return not_granted(op),
            OwnSendError::Element(error) => return bus_error(op, &error),
            OwnSendError::Refused(refused) => return keys_refused(op, target, refused),
            OwnSendError::Seat(error) => error,
            OwnSendError::Unlisted | OwnSendError::NotTaken => SeatError::Unfocused,
        };
        match error {
            SeatError::InUse => CommandError::failed(
                format_args!("{op}: another agent is typing from the seat agents share"),
                Hint::Try,
                format_args!("again once it is done, or {TO_SHARED_SEAT}"),
            ),
            SeatError::DevicesMoved => CommandError::failed(
                format_args!(
                    "{op}: an input device changed seat in {}, which can move your keyboard to \
                     the user's seat, so nothing more was sent",
                    self.compositor
                ),
                Hint::Use,
                format_args!(
                    "{}, then the command again for what is missing",
                    read_again(window)
                ),
            ),
            SeatError::NoWindow => no_window(op, target),
            SeatError::Hidden => CommandError::failed(
                format_args!(
                    "{op}: window {target} is on a workspace no output shows, where your \
                     seat's pointer cannot give it the focus, so nothing was sent"
                ),
                Hint::Use,
                TO_SHARED_SEAT,
            ),
            SeatError::Unfocused => CommandError::failed(
                format_args!(
                    "{op}: window {target} did not take the focus of your seat, so nothing \
                     was sent"
                ),
                Hint::Use,
                TO_SHARED_SEAT,
            ),
            SeatError::LostFocus { typed } => CommandError::failed(
                format_args!(
                    "{op}: window {target} lost the focus of your seat after {typed} keys were \
                     sent, and the rest were not sent"
                ),
                Hint::Use,
                read_again(window),
            ),
            SeatError::Untypable(untypable) => untypable_text(untypable),
            SeatError::NoKey(chord) => CommandError::failed(
                format_args!("{op}: the keyboard layout has no key for {chord}"),
                Hint::Try,
                "another chord",
            ),
            SeatError::Compositor(error) => CommandError::failed(
                format_args!("{op}: the devices on your seat stopped: {error}"),
                Hint::Use,
                read_again(window),
            ),
        }
    }

    fn send_error(&self, op: &str, window: &ViewedWindow, error: SendError) -> CommandError {
        let target = window.target;
        match error {
            SendError::Declined | SendError::NoKeyboard(WmError::Declined) => not_granted(op),
            SendError::NoKeyboard(error) => CommandError::failed(
                format_args!("{op}: no keyboard could be put on the user's seat: {error}"),
                Hint::Check,
                "the compositor connection (see daemon logs)",
            ),
            SendError::FocusRefused(error) => CommandError::failed(
                format_args!(
                    "{op}: {} did not focus window {target}: {error}",
                    self.compositor
                ),
                Hint::Use,
                "ui windows to see the ids",
            ),
            SendError::CompositorOffBus { session_enabled } => {
                compositor_off_bus(op, session_enabled)
            }
            SendError::CompositorUnidentified => CommandError::failed(
                format_args!(
                    "{op}: the compositor can take keys itself, as while its overview is open, \
                     and its process could not be identified to ask whether it does, so nothing \
                     was sent"
                ),
                Hint::Try,
                "ui press or ui set, which send no keys",
            ),
            SendError::CompositorUnknown(error) => bus_error(op, &error),
            SendError::Unfocused {
                told_compositor: true,
            } => CommandError::failed(
                format_args!("{op}: window {target} did not take the focus, so nothing was sent"),
                Hint::Use,
                read_again(window),
            ),
            SendError::Unfocused {
                told_compositor: false,
            } => CommandError::failed(
                format_args!(
                    "{op}: window {target} does not have the focus, which only the user can \
                     give it on {}, so nothing was sent",
                    self.compositor
                ),
                Hint::Try,
                "asking the user to focus the window, then the same command",
            ),
            SendError::Element(error) => bus_error(op, &error),
            SendError::Refused(refused) => keys_refused(op, target, refused),
            SendError::LostFocus { typed } => CommandError::failed(
                format_args!(
                    "{op}: window {target} lost the focus after {typed} keys were sent, and \
                     the rest were not sent"
                ),
                Hint::Use,
                read_again(window),
            ),
            SendError::Keys(InputError::Untypable(untypable)) => untypable_text(untypable),
            SendError::Keys(InputError::NoKey(chord)) => CommandError::failed(
                format_args!("{op}: the user's keyboard layout has no key for {chord}"),
                Hint::Try,
                "another chord",
            ),
            SendError::Keys(InputError::Compositor(WmError::KeyboardInUse)) => {
                CommandError::failed(
                    format_args!(
                        "{op}: the user's own keyboard was in use (a key held down, or a lock or \
                     its layout changed), where a key sent would be struck with theirs, so not \
                     every key was sent"
                    ),
                    Hint::Use,
                    format_args!(
                        "{}, then the command again for what is missing",
                        read_again(window)
                    ),
                )
            }
            SendError::Keys(InputError::Compositor(error)) => CommandError::failed(
                format_args!("{op}: the keyboard stopped part-way: {error}"),
                Hint::Use,
                read_again(window),
            ),
        }
    }
}

#[async_trait]
impl Command for UiCommand {
    fn name(&self) -> &'static str {
        NAME
    }

    fn summary(&self) -> &'static str {
        match (self.input.is_some(), self.points()) {
            (true, true) => {
                "read what a window shows, as text or as an image, act on what it shows, \
                 and type into it"
            }
            (true, false) => {
                "read what a window shows as text, press what it shows, and type into it"
            }
            (false, _) => "read what a window shows as text, and press what it shows",
        }
    }

    fn usage(&self) -> Usage {
        let look = self.look_help();
        let keys = self.keys_help();
        let point = self.point_help();
        let open = self.open_help();
        Usage::new(
            format!(
                "{SYNOPSIS}{}{}{}{}",
                look.synopsis, keys.synopsis, point.synopsis, open.synopsis
            ),
            format!(
                "{READS_AND_ACTS}{}{}{SUBCOMMANDS}{}{}{}{}{NUMBERS}{}{}{}{}",
                keys.reach,
                point.reach,
                look.subcommands,
                keys.subcommands,
                point.subcommands,
                open.subcommands,
                look.notes,
                point.notes,
                keys.notes,
                open.notes
            ),
        )
    }

    /// Window ids, element numbers, chords and the text to set or type never name files,
    /// and `open` expands its own `~`.
    fn expands_args(&self) -> bool {
        false
    }

    async fn run(&self, input: CommandInput) -> Result<CommandOutput, CommandError> {
        let Some((subcommand, rest)) = input.args.split_first() else {
            return Ok(CommandOutput::usage(self.help()));
        };
        match subcommand.as_str() {
            "windows" => self.list_windows().await,
            "setup" => self.setup(rest).await,
            "tree" => self.tree(&input.turn, rest).await,
            "press" => self.press(&input.turn, rest).await,
            "focus" => self.focus(&input.turn, rest).await,
            "set" => self.set(&input.turn, rest).await,
            "text" => self.text(&input.turn, rest).await,
            "type" => self.type_text(&input.turn, rest).await,
            "key" => self.key(&input.turn, rest).await,
            "look" => self.look(&input.turn, rest).await,
            "click" => self.point(&input.turn, PointerOp::Click, rest).await,
            "scroll" => self.point(&input.turn, PointerOp::Scroll, rest).await,
            "open" => self.open(&input.turn, rest).await,
            unknown => Err(CommandError::new(
                2,
                format_args!("unknown subcommand '{unknown}'"),
                Hint::Available,
                self.subcommand_names(),
            )),
        }
    }
}

#[derive(Debug)]
struct Sight {
    placement: Arc<dyn WindowPlacement>,
    display: DisplayServer,
}

impl Sight {
    fn of(compositor: &Abilities) -> Option<Self> {
        let placement = compositor.placement.clone()?;
        Some(Self {
            placement,
            display: compositor.display?,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct PointerAbilities<'a> {
    placement: &'a dyn WindowPlacement,
    pointers: &'a dyn Pointers,
}

#[derive(Debug, Clone, Copy)]
enum SendSeat<'a> {
    Own(&'a OwnSeatInput),
    Shared(&'a SeatInput),
}

/// A window the compositor lists, as `look`, `click` and `scroll` name it.
#[derive(Debug)]
struct ListedWindow {
    id: WindowId,
    app: String,
    title: String,
    row: WindowRow,
}

impl ListedWindow {
    fn label(&self) -> String {
        format!("window {} ({})", self.id, self.app)
    }

    fn heading(&self) -> String {
        format!("{}: {}", self.label(), self.title)
    }

    fn viewed(&self) -> Access {
        Access::viewed(&self.app, Some(&self.title))
    }
}

async fn once_no_prompt_is_open(open_prompts: &OpenPrompts, turn: &TurnContext) {
    turn.say_if_cut_off(Some(WAITED_ON_PROMPT.to_owned()));
    open_prompts.all_answered().await;
    turn.say_if_cut_off(None);
}

fn is_typable(character: char) -> bool {
    matches!(character, '\n' | '\t') || !character.is_control()
}

fn app_label(row: &WindowRow) -> String {
    let app = untrusted_line(&row.app, MAX_NAME_CHARS);
    if app.is_empty() {
        UNNAMED_APP.to_owned()
    } else {
        app
    }
}

/// What follows the rows of `ui windows` when `survey`, made of them, found a window that
/// setup would make readable. `every_window` says whether the rows hold the windows that
/// publish nothing too.
fn setup_note(survey: &Survey, every_window: bool) -> String {
    match survey.needing_setup() {
        0 if !every_window && survey.session_is_off() => format!("[{UNLISTED_WINDOWS}]\n"),
        0 => String::new(),
        1 => format!("[1 window cannot be read until something is set up: {SEE_SETUP}]\n"),
        several => {
            format!("[{several} windows cannot be read until something is set up: {SEE_SETUP}]\n")
        }
    }
}

/// Why a plan cannot count on `ui` in the windows of the app named `app`, if it cannot.
pub(crate) fn never_target_app(app: &str) -> Option<String> {
    NeverTarget::of_app(app)
        .map(|never| format!("`{app}` is {never}, which ui never reads or acts in"))
}

fn viewed(window: &ViewedWindow) -> Access {
    Access::viewed(&window.app, Some(&window.title))
}

/// What follows the lines of a listing of `shown` lines: that it is empty, how many
/// lines did not fit, and that the read `stopped` short.
fn listing_notes(shown: usize, left_out: usize, stopped: Option<WalkStop>) -> String {
    let mut notes = String::new();
    if shown == 0 && left_out == 0 {
        notes.push_str("[nothing this window shows has a name or an action]\n");
    }
    if left_out > 0 {
        let _ = writeln!(notes, "[{left_out} more lines not shown]");
    }
    match stopped {
        Some(WalkStop::NodeCap) => {
            let _ = writeln!(
                notes,
                "[the window holds more than the {} elements that were read]",
                TREE_LIMITS.max_nodes
            );
        }
        Some(WalkStop::Deadline) => {
            let _ = writeln!(
                notes,
                "[the read was stopped after {} s, before the whole window was read]",
                TREE_LIMITS.deadline.as_secs()
            );
        }
        None => {}
    }
    notes
}

fn one_element(
    turn: &TurnContext,
    op: &str,
    args: &[Word],
) -> Result<(u32, Element), CommandError> {
    let [number] = args else {
        return Err(CommandError::usage(
            format_args!("{op} takes one element"),
            format_args!("ui {op} <n>, with a number from ui tree"),
        ));
    };
    listed_element(turn, op, number)
}

fn listed_element(
    turn: &TurnContext,
    op: &str,
    raw: &Word,
) -> Result<(u32, Element), CommandError> {
    let number: u32 = raw.as_str().parse().map_err(|_| {
        CommandError::usage(
            format_args!("{op}: '{raw}' is not an element number"),
            format_args!("ui {op} <n>, with a number from ui tree"),
        )
    })?;
    match turn.listed_elements().numbered(number) {
        Numbered::Listed(element) => Ok((number, element)),
        Numbered::Outdated(window) => Err(CommandError::failed(
            format_args!(
                "{op}: element {number} is not in the latest reading of window {}",
                window.target
            ),
            Hint::Use,
            read_again(&window),
        )),
        Numbered::Unused => Err(CommandError::failed(
            format_args!("{op}: no element {number} has been listed in this turn"),
            Hint::Use,
            "ui tree <window> to read a window first",
        )),
    }
}

fn acted(done: &str, number: u32, element: &Element) -> CommandOutput {
    let line = format!("{done} {number} {}\n", element.shown.label);
    CommandOutput::ok(line.into_bytes()).touching([viewed(&element.window)])
}

fn read_again(window: &ViewedWindow) -> String {
    format!("ui tree {} to read the window again", window.target)
}

fn no_window(op: &str, target: WindowTarget) -> CommandError {
    CommandError::failed(
        format_args!("{op}: there is no window {target}"),
        Hint::Use,
        "ui windows to see the ids",
    )
}

fn never_target(op: &str, target: WindowTarget, never: NeverTarget) -> CommandError {
    CommandError::new(
        POLICY_DENIED_EXIT,
        format_args!("{op}: window {target} is {never}, which ui never reads or acts in"),
        Hint::Try,
        "another way to do it, or ask the user to do this step",
    )
}

fn unchecked(op: &str, target: WindowTarget, cause: impl Display) -> CommandError {
    CommandError::failed(
        format_args!("{op}: window {target} could not be checked for a terminal: {cause}"),
        Hint::Try,
        "the same command again",
    )
}

fn keys_refused(op: &str, target: WindowTarget, refused: KeysRefused) -> CommandError {
    match refused {
        KeysRefused::Never(never) => never_target(op, target, never),
        KeysRefused::FocusUnread => CommandError::failed(
            format_args!(
                "{op}: window {target} holds more than could be read, and what has the focus in \
                 it is in the rest and may be a terminal, so nothing was sent"
            ),
            Hint::Use,
            "ui focus <n> on an element of the window first, then the command again",
        ),
        KeysRefused::Unreadable(error) => bus_error(op, &error),
    }
}

fn not_granted(op: &str) -> CommandError {
    CommandError::new(
        POLICY_DENIED_EXIT,
        format_args!("{op} cancelled by user"),
        Hint::Try,
        "a different approach",
    )
}

fn compositor_off_bus(op: &str, session_enabled: Option<bool>) -> CommandError {
    let problem = format!(
        "{op}: the compositor can take keys itself, as while its overview is open, and is not on \
         the accessibility bus to be asked whether it does, so nothing was sent"
    );
    if session_enabled == Some(true) {
        return CommandError::failed(
            problem,
            Hint::Try,
            "ui press or ui set, which send no keys; accessibility is already on for the session",
        );
    }
    CommandError::failed(
        problem,
        Hint::Try,
        format_args!(
            "ui press or ui set, which send no keys, or tell whoever set your task that the user \
             can turn accessibility on for the session until they log out, with no app to \
             restart, by running `{SWITCH_ON}`; {SWITCH_COST}. The change is the user's to make"
        ),
    )
}

async fn placed(
    placement: &dyn WindowPlacement,
    op: &str,
    window: &ListedWindow,
) -> Result<Placement, CommandError> {
    let id = window.id;
    placement.placement(id).await.map_err(|error| match error {
        PlacementError::NoWindow => no_window(op, WindowTarget::Compositor(id)),
        PlacementError::Hidden => CommandError::failed(
            format_args!("{op}: no output shows window {id}, so there is nothing of it to see"),
            Hint::Try,
            "asking the user to bring the window into view",
        ),
        PlacementError::Covered(over) => CommandError::failed(
            format_args!(
                "{op}: window {over} lies over window {id}, and ui does not capture or click \
                 where another window may be"
            ),
            Hint::Try,
            "asking the user to move one of the two",
        ),
        PlacementError::CoveredByUnlisted => CommandError::failed(
            format_args!(
                "{op}: a window that ui windows does not list, such as another app's menu or a \
                 notification, lies over window {id}, and ui does not capture or click where \
                 it may be"
            ),
            Hint::Try,
            "again once it has gone, or asking the user to close it",
        ),
        PlacementError::OffScreen => CommandError::failed(
            format_args!(
                "{op}: part of window {id} is outside the screen, and ui captures and clicks \
                 only a window that shows whole"
            ),
            Hint::Try,
            "asking the user to move the window back onto the screen",
        ),
        PlacementError::Compositor(error) => compositor_error(op, &error),
    })
}

fn look_again(window: &ListedWindow) -> String {
    format!("ui look {} to see the window as it is now", window.id)
}

fn moved_during_capture(window: &ListedWindow) -> CommandError {
    CommandError::failed(
        format_args!(
            "look: window {} moved or was covered while it was captured, so the image was \
             dropped",
            window.id
        ),
        Hint::Try,
        "ui look again",
    )
}

fn not_looked_at(op: &str, window: &ListedWindow) -> CommandError {
    CommandError::failed(
        format_args!(
            "{op}: window {} has not been looked at in this turn, so there is no image the \
             position could be in",
            window.id
        ),
        Hint::Use,
        format_args!("ui look {} first", window.id),
    )
}

fn beside_the_window(
    op: &str,
    window: &ListedWindow,
    at: ImagePoint,
    size: ContentSize,
) -> CommandError {
    CommandError::failed(
        format_args!(
            "{op}: {at} is in the grey part of the image, past where window {} ends at {}, \
             so nothing was done",
            window.id,
            size.end_in_image()
        ),
        Hint::Use,
        "a position inside the window",
    )
}

fn resized_since_look(op: &str, window: &ListedWindow) -> CommandError {
    CommandError::failed(
        format_args!(
            "{op}: window {} has changed size since ui look showed it, so the position may \
             now be of something else and nothing was done",
            window.id
        ),
        Hint::Use,
        look_again(window),
    )
}

fn shared_point_error(op: &str, error: &PointError) -> CommandError {
    match error {
        PointError::Declined => not_granted(op),
        PointError::NoPointer(error) => CommandError::failed(
            format_args!("{op}: no pointer could be put on the user's seat: {error}"),
            Hint::Check,
            "the compositor connection (see daemon logs)",
        ),
        PointError::Stopped(WmError::PointerInUse) => CommandError::failed(
            format_args!(
                "{op}: the user's own pointer was in use (a button or a modifier key held \
                 down), where a click sent would be theirs too, so nothing was done"
            ),
            Hint::Try,
            AFTER_POINTER_IN_USE,
        ),
        PointError::Stopped(error) => CommandError::failed(
            format_args!("{op}: the pointer stopped part-way: {error}"),
            Hint::Try,
            "ui look to see the window as it is now",
        ),
    }
}

fn untypable_text(untypable: char) -> CommandError {
    CommandError::usage(
        format_args!("type: the text holds {untypable:?}, which no key types"),
        TYPE_USAGE,
    )
}

fn not_editable(number: u32, element: &Element) -> CommandError {
    CommandError::failed(
        format_args!(
            "type: element {number} is {}, which is not editable, so nothing was typed",
            element.shown.label
        ),
        Hint::Use,
        format_args!(
            "an element ui tree marks editable, or ui key {} <chord> for a key where the \
             focus is",
            element.window.target
        ),
    )
}

fn not_taken(number: u32, element: &Element) -> CommandError {
    CommandError::failed(
        format_args!(
            "type: {} took no key from your seat: element {number} holds what it held before. \
             An app takes keys from your seat only if it was started after the seat was made, \
             and a few apps never do",
            element.window.app
        ),
        Hint::Use,
        TO_SHARED_SEAT,
    )
}

/// `<op> failed: …` for a failure of the compositor, with a hint by its kind.
fn compositor_error(op: impl Display, error: &WmError) -> CommandError {
    let (hint, recovery) = match error {
        WmError::Disconnected => (
            Hint::Check,
            "that the compositor is running, and [compositor] in config.toml",
        ),
        WmError::Rejected(_) => (Hint::Try, "ui windows to see what is open"),
        WmError::Timeout(_) => (
            Hint::Note,
            "compositor unresponsive; retry once before assuming it crashed",
        ),
        WmError::KeyboardInUse => (Hint::Try, "again once the user has let go of their keys"),
        WmError::PointerInUse => (Hint::Try, AFTER_POINTER_IN_USE),
        WmError::Declined => (Hint::Try, "a different approach"),
        WmError::Ipc { .. } => (Hint::Check, "compositor connection (see daemon logs)"),
    };
    CommandError::failed(format_args!("{op} failed: {error}"), hint, recovery)
}

fn unfocusable(number: u32, element: &Element, error: &AccessibilityError) -> CommandError {
    match error {
        AccessibilityError::Refused { .. } | AccessibilityError::NotOffered(_) => {
            CommandError::failed(
                format_args!(
                    "type: element {number} does not take the focus from the accessibility \
                     bus, so nothing was typed"
                ),
                Hint::Try,
                format_args!("ui set {number} <text>, which such an app tends to take"),
            )
        }
        error => element_error("type", number, element, error),
    }
}

fn element_error(
    op: &str,
    number: u32,
    element: &Element,
    error: &AccessibilityError,
) -> CommandError {
    match error {
        AccessibilityError::NodeGone => CommandError::failed(
            format_args!("{op}: element {number} has gone from its window"),
            Hint::Use,
            read_again(&element.window),
        ),
        AccessibilityError::Refused { .. } => CommandError::failed(
            format_args!("{op}: the app refused it for element {number}"),
            Hint::Use,
            read_again(&element.window),
        ),
        AccessibilityError::MaybeDone { .. } => CommandError::failed(
            format_args!("{op}: {error}"),
            Hint::Use,
            format_args!(
                "{} before anything else, and ui windows to see whether a dialog opened; \
                 a window missing now may only be busy, so wait and read again before \
                 repeating the action",
                read_again(&element.window)
            ),
        ),
        error => bus_error(op, error),
    }
}

/// `<op>: …` for a failure that is not about one element, with a hint by its kind.
fn bus_error(op: impl Display, error: &AccessibilityError) -> CommandError {
    let (hint, recovery) = match error {
        AccessibilityError::NotConnected => (
            Hint::Check,
            "that the session has an accessibility bus (at-spi2-core)",
        ),
        AccessibilityError::Timeout { .. } => (Hint::Note, "the app did not answer; retry once"),
        _ => (Hint::Try, "ui windows to see what can be read"),
    };
    CommandError::failed(format_args!("{op}: {error}"), hint, recovery)
}
