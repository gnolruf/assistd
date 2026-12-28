//! Hyprland through `hyprctl`, which gives the focus report and nothing else here.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;

use crate::{
    Abilities, Ability, DisplayServer, FocusReport, FocusedWindowContext, Rect, WindowId, WmError,
    WmResult, query,
};

const HYPRCTL: &str = "hyprctl";

#[derive(Debug)]
struct HyprctlFocus;

#[async_trait]
impl FocusReport for HyprctlFocus {
    async fn focused_context(&self) -> WmResult<Option<FocusedWindowContext>> {
        Ok(active_window().await?.map(|window| window.context))
    }

    async fn keyboard_focus(&self) -> WmResult<Option<FocusedWindowContext>> {
        self.focused_context().await
    }

    async fn focused_rect(&self) -> WmResult<Option<Rect>> {
        Ok(active_window().await?.and_then(|window| window.rect))
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ActiveWindow {
    context: FocusedWindowContext,
    rect: Option<Rect>,
}

pub(crate) fn abilities() -> Abilities {
    let focus: Option<Arc<dyn FocusReport>> =
        query::installed(HYPRCTL, Ability::FocusReport).then(|| Arc::new(HyprctlFocus) as _);
    Abilities {
        focus,
        ..Abilities::bare("Hyprland", Some(DisplayServer::Wayland))
    }
}

async fn active_window() -> WmResult<Option<ActiveWindow>> {
    let json = query::run(HYPRCTL, &["activewindow", "-j"]).await?;
    let window: Value = serde_json::from_slice(&json)
        .map_err(|e| WmError::ipc("hyprctl activewindow", std::io::Error::from(e)))?;
    Ok(parse_active_window(&window))
}

/// `None` for the empty object Hyprland prints when nothing is focused.
fn parse_active_window(window: &Value) -> Option<ActiveWindow> {
    let fields = window.as_object().filter(|fields| !fields.is_empty())?;
    let text = |key: &str| fields.get(key).and_then(Value::as_str).map(str::to_string);
    let workspace = fields
        .get("workspace")
        .and_then(|workspace| workspace.get("name"))
        .and_then(Value::as_str)
        .map(str::to_string);
    Some(ActiveWindow {
        context: FocusedWindowContext {
            id: fields
                .get("address")
                .and_then(Value::as_str)
                .and_then(parse_address),
            class: text("class"),
            title: text("title"),
            workspace,
            pid: fields
                .get("pid")
                .and_then(Value::as_u64)
                .and_then(|pid| u32::try_from(pid).ok()),
        },
        rect: parse_rect(window),
    })
}

fn parse_address(address: &str) -> Option<WindowId> {
    let digits = address.strip_prefix("0x")?;
    u64::from_str_radix(digits, 16).ok().and_then(WindowId::new)
}

fn parse_rect(window: &Value) -> Option<Rect> {
    let pair = |key: &str| {
        let values = window.get(key)?.as_array()?;
        Some((values.first()?.as_i64()?, values.get(1)?.as_i64()?))
    };
    let (x, y) = pair("at")?;
    let (width, height) = pair("size")?;
    Some(Rect {
        x: i32::try_from(x).ok()?,
        y: i32::try_from(y).ok()?,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn active_window_is_read_from_hyprctl_json() {
        let focused = json!({
            "address": "0x2a",
            "at": [100, 200],
            "size": [800, 600],
            "workspace": {"id": 3, "name": "3"},
            "class": "kitty",
            "title": "shell",
            "pid": 4711,
        });
        assert_eq!(
            parse_active_window(&focused),
            Some(ActiveWindow {
                context: FocusedWindowContext {
                    id: WindowId::new(42),
                    class: Some("kitty".into()),
                    title: Some("shell".into()),
                    workspace: Some("3".into()),
                    pid: Some(4711),
                },
                rect: Some(Rect {
                    x: 100,
                    y: 200,
                    width: 800,
                    height: 600,
                }),
            })
        );
        assert_eq!(parse_active_window(&json!({})), None);
        let without_size = json!({"address": "0x2a", "at": [100]});
        assert_eq!(
            parse_active_window(&without_size).map(|window| window.rect),
            Some(None)
        );
    }
}
