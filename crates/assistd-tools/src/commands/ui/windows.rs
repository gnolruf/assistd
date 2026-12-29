//! The windows `ui` can name: the compositor's, each joined to the accessibility
//! frame of the same process, or else the frames the apps list themselves.

use std::fmt;
use std::slice;
use std::str::FromStr;

use assistd_accessibility::{
    AccessibilityClient, AccessibilityError, AccessibilityResult, App, Node,
};
use assistd_wm::{Window, WindowId};

/// A window as `ui windows` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WindowTarget {
    /// By the compositor's id for it.
    Compositor(WindowId),
    /// The `index`th window, from 1, that the app of process `pid` lists.
    OfApp { pid: u32, index: usize },
}

impl fmt::Display for WindowTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compositor(id) => write!(f, "{id}"),
            Self::OfApp { pid, index } => write!(f, "{pid}:{index}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NotAWindowId;

impl FromStr for WindowTarget {
    type Err = NotAWindowId;

    fn from_str(id: &str) -> Result<Self, Self::Err> {
        let of_app = |(pid, index): (&str, &str)| {
            let index = index.parse().ok().filter(|index| *index > 0)?;
            Some(Self::OfApp {
                pid: pid.parse().ok()?,
                index,
            })
        };
        match id.split_once(':') {
            Some(parts) => of_app(parts),
            None => id.parse().ok().map(Self::Compositor),
        }
        .ok_or(NotAWindowId)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct WindowRow {
    pub(super) target: WindowTarget,
    pub(super) app: String,
    pub(super) title: String,
    /// The process it belongs to, where the compositor or its app says.
    pub(super) pid: Option<u32>,
    /// Whether an app of that process is on the accessibility bus.
    pub(super) on_bus: bool,
    pub(super) frame: WindowFrame,
}

/// The root of a window's tree, as far as the accessibility bus tells whose it is.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum WindowFrame {
    Own(Node),
    /// The frames of its process it may be, with nothing to tell which; none when the
    /// process publishes no frame.
    OneOf(Vec<Node>),
}

impl WindowFrame {
    pub(super) fn own(&self) -> Option<&Node> {
        match self {
            Self::Own(frame) => Some(frame),
            Self::OneOf(_) => None,
        }
    }

    /// Every frame that is or may be the window's.
    pub(super) fn candidates(&self) -> &[Node] {
        match self {
            Self::Own(frame) => slice::from_ref(frame),
            Self::OneOf(frames) => frames,
        }
    }
}

/// The frames of one process's apps, in the order the apps list them.
#[derive(Debug)]
pub(super) struct AppFrames {
    pid: u32,
    /// The name the first of the process's apps gave itself.
    app: String,
    frames: Vec<Node>,
}

/// Every frame on the accessibility bus, by process in ascending order. An app that
/// cannot be read, as one that is leaving, is left out.
pub(super) async fn app_frames(
    client: &AccessibilityClient,
) -> AccessibilityResult<Vec<AppFrames>> {
    let mut apps = client.apps().await?;
    apps.sort_by_key(|app| app.pid);
    let mut by_process: Vec<AppFrames> = Vec::new();
    for app in &apps {
        let frames = match client.windows(app).await {
            Ok(frames) => frames,
            Err(AccessibilityError::NotConnected) => return Err(AccessibilityError::NotConnected),
            Err(error) => {
                tracing::debug!(target: "assistd::tools", pid = app.pid, "ui: leaving out an app: {error}");
                continue;
            }
        };
        match by_process.last_mut() {
            Some(last) if last.pid == app.pid => last.frames.extend(frames),
            _ => by_process.push(AppFrames::of(app, frames)),
        }
    }
    Ok(by_process)
}

impl AppFrames {
    fn of(app: &App, frames: Vec<Node>) -> Self {
        Self {
            pid: app.pid,
            app: app.name.clone(),
            frames,
        }
    }

    fn rows(&self) -> impl Iterator<Item = WindowRow> + '_ {
        self.frames
            .iter()
            .enumerate()
            .map(|(position, frame)| WindowRow {
                target: WindowTarget::OfApp {
                    pid: self.pid,
                    index: position + 1,
                },
                app: self.app.clone(),
                title: frame.name.clone(),
                pid: Some(self.pid),
                on_bus: true,
                frame: WindowFrame::Own(frame.clone()),
            })
    }
}

/// The rows of `ui windows`: `listed`, the compositor's windows, each with the frame
/// of its process that is its own, or every frame when the compositor lists no
/// window with a process.
pub(super) fn window_rows(listed: &[Window], frames: &[AppFrames]) -> Vec<WindowRow> {
    if names_processes(listed) {
        compositor_rows(listed, frames).collect()
    } else {
        frames.iter().flat_map(AppFrames::rows).collect()
    }
}

/// Whether `listed`, the compositor's windows, says which process any of them belongs
/// to, so that a window can be joined to its app.
pub(super) fn names_processes(listed: &[Window]) -> bool {
    listed.iter().any(|window| window.pid.is_some())
}

/// The window `target` names, whichever kind of row it is; `None` when there is none.
pub(super) fn window_row(
    target: WindowTarget,
    listed: &[Window],
    frames: &[AppFrames],
) -> Option<WindowRow> {
    let is_target = |row: &WindowRow| row.target == target;
    match target {
        WindowTarget::Compositor(_) => compositor_rows(listed, frames).find(is_target),
        WindowTarget::OfApp { .. } => frames.iter().flat_map(AppFrames::rows).find(is_target),
    }
}

fn compositor_rows<'a>(
    listed: &'a [Window],
    frames: &'a [AppFrames],
) -> impl Iterator<Item = WindowRow> + 'a {
    listed.iter().map(|window| {
        let process = frames
            .iter()
            .find(|process| Some(process.pid) == window.pid);
        let app = window
            .app
            .clone()
            .or(process.map(|process| process.app.clone()));
        WindowRow {
            target: WindowTarget::Compositor(window.id),
            app: app.unwrap_or_default(),
            title: window.title.clone().unwrap_or_default(),
            pid: window.pid,
            on_bus: process.is_some(),
            frame: process.map_or(WindowFrame::OneOf(Vec::new()), |process| {
                frame_of(window, listed, &process.frames)
            }),
        }
    })
}

/// Which of `frames`, those of its process, is `window`: the only one when the process
/// has that one window, or else the only one titled as the window is. It may be any that
/// shares its title, or any at all when none does.
fn frame_of(window: &Window, listed: &[Window], frames: &[Node]) -> WindowFrame {
    let windows_of_process = listed
        .iter()
        .filter(|other| other.pid == window.pid)
        .count();
    if let ([frame], 1) = (frames, windows_of_process) {
        return WindowFrame::Own(frame.clone());
    }
    let title = window.title.as_deref().unwrap_or_default();
    let titled: Vec<&Node> = frames.iter().filter(|frame| frame.name == title).collect();
    match titled[..] {
        [] => WindowFrame::OneOf(frames.to_vec()),
        [frame] => WindowFrame::Own(frame.clone()),
        _ => WindowFrame::OneOf(titled.into_iter().cloned().collect()),
    }
}

#[cfg(test)]
mod tests {
    use assistd_accessibility::test_support::node_ref;
    use assistd_accessibility::{NodeRef, Offers, Role, StateSet};

    use super::*;

    fn frame(path: &str, title: &str) -> Node {
        Node {
            reference: node_ref(":1.7", path),
            role: Role::Frame,
            name: title.into(),
            states: StateSet::default(),
            actions: Vec::new(),
            offers: Offers::default(),
        }
    }

    fn process(pid: u32, app: &str, frames: Vec<Node>) -> AppFrames {
        AppFrames {
            pid,
            app: app.into(),
            frames,
        }
    }

    fn window(id: u64, pid: Option<u32>, title: &str) -> Window {
        Window {
            id: WindowId::new(id).expect("a window id"),
            app: Some("app".into()),
            title: Some(title.into()),
            workspace: None,
            pid,
        }
    }

    fn frames_joined(rows: &[WindowRow]) -> Vec<Option<NodeRef>> {
        rows.iter()
            .map(|row| row.frame.own().map(|frame| frame.reference.clone()))
            .collect()
    }

    fn candidates(row: &WindowRow) -> Vec<&str> {
        let frames = row.frame.candidates().iter();
        frames.map(|frame| frame.name.as_str()).collect()
    }

    #[test]
    fn a_compositor_window_is_joined_to_the_frame_of_its_process_that_is_its_own() {
        let frames = [
            process(100, "editor", vec![frame("/editor", "notes.txt")]),
            process(
                200,
                "Firefox",
                vec![
                    frame("/inbox", "Inbox"),
                    frame("/news", "News"),
                    frame("/news_again", "News"),
                ],
            ),
        ];
        let listed = [
            window(1, Some(100), "notes.txt (modified)"),
            window(2, Some(200), "Inbox"),
            window(3, Some(200), "News"),
            window(4, Some(300), "terminal"),
            window(5, None, "Inbox"),
            window(6, Some(200), "Renamed since"),
        ];

        let rows = window_rows(&listed, &frames);

        assert_eq!(
            frames_joined(&rows),
            [
                Some(node_ref(":1.7", "/editor")),
                Some(node_ref(":1.7", "/inbox")),
                None,
                None,
                None,
                None,
            ],
            "the only frame of a one-window process, else the one frame with the title"
        );
        assert_eq!(rows[1].target.to_string(), "2");
        assert_eq!(candidates(&rows[2]), ["News", "News"]);
        assert_eq!(candidates(&rows[3]), [""; 0]);
        assert_eq!(candidates(&rows[5]), ["Inbox", "News", "News"]);
    }

    #[test]
    fn without_process_ids_from_the_compositor_the_apps_frames_are_the_windows() {
        let frames = [process(
            200,
            "Firefox",
            vec![frame("/inbox", "Inbox"), frame("/news", "News")],
        )];
        let listed = [window(1, None, "Inbox")];

        let rows = window_rows(&listed, &frames);

        let ids: Vec<String> = rows.iter().map(|row| row.target.to_string()).collect();
        assert_eq!(ids, ["200:1", "200:2"]);
        assert_eq!(rows[1].title, "News");
        assert_eq!(
            window_row(rows[1].target, &listed, &frames).as_ref(),
            rows.get(1)
        );
        assert_eq!("200:2".parse(), Ok(rows[1].target));
        assert_eq!("1".parse(), Ok(WindowTarget::Compositor(listed[0].id)));
        for not_an_id in ["200:0", "200:", "firefox", "-3", ""] {
            assert_eq!(not_an_id.parse::<WindowTarget>(), Err(NotAWindowId));
        }
    }
}
