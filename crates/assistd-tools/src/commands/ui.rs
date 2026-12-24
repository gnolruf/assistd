//! `ui <subcommand> [args]`: what a window shows as numbered lines, read over the
//! accessibility bus, and the actions on a numbered element.

use std::fmt::{Display, Write};
use std::sync::Arc;
use std::time::Duration;

use assistd_accessibility::{
    AccessibilityClient, AccessibilityError, Node, NodeRef, Tree, WalkLimits, WalkStop,
};
use assistd_ipc::Access;
use assistd_wm::{Window, WindowControl};
use async_trait::async_trait;
use tokio::time::{Instant, timeout_at};

use crate::TurnContext;
use crate::chain::Word;
use crate::command::{Command, CommandError, CommandInput, CommandOutput, Hint, Usage};
use crate::exec::POLICY_DENIED_EXIT;
use crate::policy::{Approvals, ConfirmationGate, OpenPrompts};
use crate::presentation::{PresentSpec, ReadRoom};

mod elements;
mod grant;
mod lines;
mod texts;
mod windows;

pub(crate) use elements::ListedElements;
pub(crate) use grant::GrantedApps;

use elements::{Element, Numbered, Shown, ViewedWindow};
use grant::{AppGrants, AskedWindow, NeverTarget};
use lines::{MAX_NAME_CHARS, untrusted_line};
use texts::HeldText;
use windows::{AppFrames, WindowRow, WindowTarget, app_frames, window_row, window_rows};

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
    "windows, or ui tree <window>, or ui press|focus|text <n>, or ui set <n> <text>";

const HELP: &str = "Read what a window shows as text, and act on what it shows, through the \
    session's accessibility bus. Nothing here moves the pointer or sends a key. The user is \
    asked before the first read of an app's windows in a turn. Terminals and prompts for \
    a password are never read. An action waits while the user has a prompt to answer.\n\
    \n\
    Subcommands:\n  \
    windows           TSV: id, app, tree (yes when the window can be read), title\n  \
    tree <window>     what the window shows, one element a line:\n                    \
    <n> <role> \"<name>\" [<states>]\n                    \
    text with no name of its own is listed by how it starts\n  \
    press <n>         do the element's action: press a button, follow a link,\n                    \
    toggle a check box\n  \
    focus <n>         give the element the keyboard focus\n  \
    set <n> <text>    replace the text of an editable element; some apps,\n                    \
    browsers among them, do not take text this way\n  \
    text <n>          print all the text the element holds\n\
    \n\
    <window> is an id from `ui windows`. <n> is a number from `ui tree`. An element \
    keeps its number for as long as `ui tree` lists it, and a number works only while \
    its element is in the latest `ui tree` of its window in this turn: read the window \
    again after an action to see what it changed.\n";

const TREE_USAGE: &str = "ui tree <window>, with an id from ui windows";

const SET_USAGE: &str = "ui set <n> <text>";

/// What the agent is told when an action is cut off while it waits for the user to
/// answer a prompt.
const WAITED_ON_PROMPT: &str = "ui did nothing: it acts only once the user has answered every \
    prompt that is open, and one still was. Run it again after the user has answered.";

/// `ui <subcommand> [args]`: reads the user's windows over the accessibility bus and
/// acts on what they show, from the LLM's `run` tool.
#[derive(Debug)]
pub struct UiCommand {
    client: Arc<AccessibilityClient>,
    /// The compositor's window list; `None` where it has none.
    compositor: Option<Arc<dyn WindowControl>>,
    room: ReadRoom,
    grants: AppGrants,
    open_prompts: OpenPrompts,
}

impl UiCommand {
    /// A `ui` command over `client` whose windows are those `compositor` lists, or
    /// without one the apps' own, and whose listings fit one result of `output`. It asks
    /// `gate` before reading an app `approved_apps` lacks, and acts only while
    /// `open_prompts` counts none.
    pub fn new(
        client: Arc<AccessibilityClient>,
        compositor: Option<Arc<dyn WindowControl>>,
        output: &PresentSpec,
        gate: Arc<dyn ConfirmationGate>,
        approved_apps: Arc<Approvals>,
        open_prompts: OpenPrompts,
    ) -> Self {
        Self {
            client,
            compositor,
            room: ReadRoom::within(output),
            grants: AppGrants::new(gate, approved_apps),
            open_prompts,
        }
    }

    /// The compositor's windows, none when it lists none or cannot be asked, and
    /// every frame on the accessibility bus.
    async fn windows(&self, op: &str) -> Result<(Vec<Window>, Vec<AppFrames>), CommandError> {
        let listed = match &self.compositor {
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
        let mut out = String::new();
        for row in window_rows(&listed, &frames) {
            let _ = writeln!(
                out,
                "{}\t{}\t{}\t{}",
                row.target,
                app_label(&row),
                if is_readable(&row) { "yes" } else { "no" },
                untrusted_line(&row.title, MAX_NAME_CHARS)
            );
        }
        Ok(CommandOutput::ok(out.into_bytes()))
    }

    async fn tree(&self, turn: &TurnContext, args: &[Word]) -> Result<CommandOutput, CommandError> {
        let [id] = args else {
            return Err(CommandError::usage("tree takes one window", TREE_USAGE));
        };
        let target: WindowTarget = id.as_str().parse().map_err(|_| {
            CommandError::usage(format_args!("tree: '{id}' is not a window id"), TREE_USAGE)
        })?;
        let (window, mut tree) = self.read_window(turn, target).await?;
        let held = self
            .held_texts(&tree, texts::is_named_by_text, NAMING_TEXT_CHARS)
            .await;
        texts::name_by_text(&mut tree, &held);
        let listed: Vec<Shown> = lines::listed(&tree).map(lines::shown).collect();
        let fitting = lines::fitting(&listed, self.room);
        let left_out = listed.len() - fitting;
        let shown: Vec<Shown> = listed.into_iter().take(fitting).collect();
        let numbers = turn.listed_elements().relist(&window, shown.clone());

        let mut out = format!("window {} ({}): {}\n", window.id, window.app, window.title);
        for (number, element) in numbers.iter().zip(&shown) {
            let _ = writeln!(out, "{number} {}{}", element.label, element.states);
        }
        out.push_str(&listing_notes(fitting, left_out, tree.stopped));
        Ok(CommandOutput::ok(out.into_bytes()).touching([viewed(&window)]))
    }

    /// The tree of the window `target` names, once it is known to be one `ui` may read
    /// and the user has granted its app to the agent of `turn`.
    async fn read_window(
        &self,
        turn: &TurnContext,
        target: WindowTarget,
    ) -> Result<(Arc<ViewedWindow>, Tree), CommandError> {
        let (listed, frames) = self.windows("tree").await?;
        let row = window_row(target, &listed, &frames).ok_or_else(|| no_window(target))?;
        if let Some(never) = NeverTarget::of_app(&row.app) {
            return Err(never_read(target, never));
        }
        let Some(frame) = &row.frame else {
            return Err(unreadable_window(target));
        };
        let window = ViewedWindow {
            id: target.to_string(),
            frame: frame.reference.clone(),
            app: app_label(&row),
            title: untrusted_line(&row.title, MAX_NAME_CHARS),
        };
        let asked = AskedWindow {
            id: &window.id,
            app: (!row.app.is_empty()).then_some(window.app.as_str()),
            title: &window.title,
        };
        if !self.grants.granted(turn, asked).await {
            return Err(not_granted());
        }
        let tree = self
            .client
            .tree(&frame.reference, TREE_LIMITS)
            .await
            .map_err(|error| match error {
                AccessibilityError::NodeGone => no_window(target),
                error => bus_error("tree", &error),
            })?;
        Ok((Arc::new(window), tree))
    }

    /// Wait until the user has no prompt of the daemon left to answer, so that nothing
    /// is done in a window while one is open.
    async fn once_no_prompt_is_open(&self, turn: &TurnContext) {
        turn.say_if_cut_off(Some(WAITED_ON_PROMPT.to_owned()));
        self.open_prompts.all_answered().await;
        turn.say_if_cut_off(None);
    }

    /// At most `max_chars` characters of the text of each element of `tree` that
    /// `wanted` picks, read until [`TEXT_DEADLINE`] has passed.
    async fn held_texts(
        &self,
        tree: &Tree,
        wanted: fn(&Node) -> bool,
        max_chars: usize,
    ) -> Vec<Option<HeldText>> {
        let deadline = Instant::now() + TEXT_DEADLINE;
        let mut held = vec![None; tree.nodes.len()];
        let nodes = tree.nodes.iter().map(|element| &element.node);
        for (text, node) in held.iter_mut().zip(nodes).filter(|(_, node)| wanted(node)) {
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

    /// The whole text of the element at `reference`, of which `text` was read: the
    /// text of each element embedded in it stands in place of its placeholder.
    async fn whole_text(
        &self,
        reference: &NodeRef,
        text: String,
    ) -> Result<String, AccessibilityError> {
        if HeldText::placeholders(&text) == 0 {
            return Ok(text);
        }
        let of_element = self.with_embedded(reference, text).await?;
        let inside = self.client.tree(reference, TREE_LIMITS).await?;
        let mut held = self
            .held_texts(&inside, texts::is_read_for_text, self.room.bytes)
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
        self.once_no_prompt_is_open(turn).await;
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
        self.once_no_prompt_is_open(turn).await;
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
        self.once_no_prompt_is_open(turn).await;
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
        let whole = self
            .whole_text(&element.shown.reference, held.text)
            .await
            .map_err(|error| element_error("text", number, &element, &error))?;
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
}

#[async_trait]
impl Command for UiCommand {
    fn name(&self) -> &'static str {
        NAME
    }

    fn summary(&self) -> &'static str {
        "read what a window shows as text, and press what it shows"
    }

    fn usage(&self) -> Usage {
        Usage::new(SYNOPSIS, HELP)
    }

    /// Window ids, element numbers and the text to set never name files.
    fn expands_args(&self) -> bool {
        false
    }

    async fn run(&self, input: CommandInput) -> Result<CommandOutput, CommandError> {
        let Some((subcommand, rest)) = input.args.split_first() else {
            return Ok(CommandOutput::usage(self.help()));
        };
        match subcommand.as_str() {
            "windows" => self.list_windows().await,
            "tree" => self.tree(&input.turn, rest).await,
            "press" => self.press(&input.turn, rest).await,
            "focus" => self.focus(&input.turn, rest).await,
            "set" => self.set(&input.turn, rest).await,
            "text" => self.text(&input.turn, rest).await,
            unknown => Err(CommandError::new(
                2,
                format_args!("unknown subcommand '{unknown}'"),
                Hint::Available,
                "windows, tree, press, focus, set, text",
            )),
        }
    }
}

fn app_label(row: &WindowRow) -> String {
    let app = untrusted_line(&row.app, MAX_NAME_CHARS);
    if app.is_empty() {
        UNNAMED_APP.to_owned()
    } else {
        app
    }
}

/// Whether `ui tree` can read the window: it has a tree, and is not one `ui` never reads.
fn is_readable(row: &WindowRow) -> bool {
    row.frame.is_some() && NeverTarget::of_app(&row.app).is_none()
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
                window.id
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
    format!("ui tree {} to read the window again", window.id)
}

fn no_window(target: WindowTarget) -> CommandError {
    CommandError::failed(
        format_args!("tree: there is no window {target}"),
        Hint::Use,
        "ui windows to see the ids",
    )
}

fn never_read(target: WindowTarget, never: NeverTarget) -> CommandError {
    CommandError::new(
        POLICY_DENIED_EXIT,
        format_args!("tree: window {target} is {never}, which ui never reads or acts in"),
        Hint::Try,
        "another way to do it, or ask the user to do this step",
    )
}

fn not_granted() -> CommandError {
    CommandError::new(
        POLICY_DENIED_EXIT,
        "tree cancelled by user",
        Hint::Try,
        "a different approach",
    )
}

fn unreadable_window(target: WindowTarget) -> CommandError {
    CommandError::failed(
        format_args!("tree: window {target} publishes nothing to read"),
        Hint::Note,
        "its app is not on the accessibility bus, or lists no such window there",
    )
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
