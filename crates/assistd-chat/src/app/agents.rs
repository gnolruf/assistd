//! The `/agents` panel in the chat: opening it over the config's agent files, and its keys.

use crossterm::event::KeyEvent;

use super::{App, Panel};
use crate::agents::AgentsPanel;

impl App {
    pub(super) fn open_agents_panel(&mut self) {
        match AgentsPanel::open(&self.config_path) {
            Ok(panel) => self.panel = Some(Panel::Agents(Box::new(panel))),
            Err(e) => {
                self.output.push_error(&format!("[error] agents: {e}"));
                self.set_notice("agents unavailable");
            }
        }
    }

    pub(super) fn on_agents_key(&mut self, ev: KeyEvent) {
        if let Some(Panel::Agents(panel)) = self.panel.as_mut()
            && panel.on_key(ev).is_break()
        {
            self.panel = None;
        }
    }
}
