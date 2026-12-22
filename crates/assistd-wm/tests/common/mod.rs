//! Read-only assertions shared by the live i3 and Sway tests, safe to
//! run against a live session.

use assistd_wm::Abilities;

/// Asserts that the focused window has an id, and a rectangle with an area.
pub(crate) async fn assert_focused_window_present(abilities: &Abilities) {
    let focus = abilities.focus.as_ref().expect("a focus report");
    let context = focus
        .focused_context()
        .await
        .expect("focused_context query failed")
        .expect("expected Some(FocusedWindowContext) for a focused session");
    assert!(
        context.id.is_some(),
        "expected at least one focused window in the live session"
    );
    let rect = focus
        .focused_rect()
        .await
        .expect("focused_rect query failed")
        .expect("expected a rectangle for the focused window");
    assert!(rect.width > 0 && rect.height > 0, "{rect:?}");
}

/// At least one, since multi-monitor setups focus one workspace per output.
pub(crate) async fn assert_at_least_one_workspace_focused(abilities: &Abilities) {
    let workspaces = abilities
        .windows
        .as_ref()
        .expect("window control")
        .list_workspaces()
        .await
        .expect("list_workspaces query failed");
    assert!(
        !workspaces.is_empty(),
        "expected list_workspaces() to return at least one row"
    );
    assert!(
        workspaces.iter().any(|workspace| workspace.focused),
        "expected at least one workspace to be marked focused"
    );
}

/// Catches drift between the cached focus snapshot and the live tree.
pub(crate) async fn assert_focused_window_in_list_windows(abilities: &Abilities) {
    let focused = abilities
        .focus
        .as_ref()
        .expect("a focus report")
        .focused_context()
        .await
        .expect("focused_context query failed")
        .and_then(|context| context.id);
    let Some(focused) = focused else {
        return;
    };
    let windows = abilities
        .windows
        .as_ref()
        .expect("window control")
        .list_windows()
        .await
        .expect("list_windows query failed");
    assert!(
        windows.iter().any(|window| window.id == focused),
        "expected focused window {focused:?} to appear in list_windows() result"
    );
}

pub(crate) fn assert_is_connected(abilities: &Abilities) {
    assert!(
        abilities
            .launcher
            .as_ref()
            .is_some_and(|launcher| launcher.is_connected()),
        "live backend should report is_connected() == true"
    );
}
