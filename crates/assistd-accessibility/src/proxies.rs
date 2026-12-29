//! The D-Bus interfaces this crate calls: the two the session bus offers
//! about accessibility, and the AT-SPI interfaces of a node.

use std::collections::HashMap;

use zbus::OwnedObjectPath;

#[zbus::proxy(
    interface = "org.a11y.Bus",
    default_service = "org.a11y.Bus",
    default_path = "/org/a11y/bus"
)]
pub(crate) trait Bus {
    fn get_address(&self) -> zbus::Result<String>;
}

#[zbus::proxy(
    interface = "org.a11y.Status",
    default_service = "org.a11y.Bus",
    default_path = "/org/a11y/bus"
)]
pub(crate) trait Status {
    #[zbus(property(emits_changed_signal = "false"))]
    fn is_enabled(&self) -> zbus::Result<bool>;
}

#[zbus::proxy(interface = "org.a11y.atspi.Accessible")]
pub(crate) trait Accessible {
    #[zbus(property(emits_changed_signal = "false"))]
    fn name(&self) -> zbus::Result<String>;

    fn get_children(&self) -> zbus::Result<Vec<(String, OwnedObjectPath)>>;

    fn get_role(&self) -> zbus::Result<u32>;

    fn get_state(&self) -> zbus::Result<Vec<u32>>;

    fn get_interfaces(&self) -> zbus::Result<Vec<String>>;

    fn get_attributes(&self) -> zbus::Result<HashMap<String, String>>;
}

#[zbus::proxy(interface = "org.a11y.atspi.Action")]
pub(crate) trait Action {
    #[zbus(property(emits_changed_signal = "false"))]
    fn n_actions(&self) -> zbus::Result<i32>;

    fn get_name(&self, index: i32) -> zbus::Result<String>;

    fn do_action(&self, index: i32) -> zbus::Result<bool>;
}

#[zbus::proxy(interface = "org.a11y.atspi.Component")]
pub(crate) trait Component {
    fn grab_focus(&self) -> zbus::Result<bool>;
}

#[zbus::proxy(interface = "org.a11y.atspi.EditableText")]
pub(crate) trait EditableText {
    fn set_text_contents(&self, new_contents: &str) -> zbus::Result<bool>;
}

#[zbus::proxy(interface = "org.a11y.atspi.Hypertext")]
pub(crate) trait Hypertext {
    #[zbus(name = "GetNLinks")]
    fn link_count(&self) -> zbus::Result<i32>;

    fn get_link(&self, link_index: i32) -> zbus::Result<(String, OwnedObjectPath)>;
}

#[zbus::proxy(interface = "org.a11y.atspi.Hyperlink")]
pub(crate) trait Hyperlink {
    #[zbus(property(emits_changed_signal = "false"))]
    fn start_index(&self) -> zbus::Result<i32>;

    fn get_object(&self, anchor: i32) -> zbus::Result<(String, OwnedObjectPath)>;
}

#[zbus::proxy(interface = "org.a11y.atspi.Text")]
pub(crate) trait Text {
    #[zbus(property(emits_changed_signal = "false"))]
    fn character_count(&self) -> zbus::Result<i32>;

    fn get_text(&self, start_offset: i32, end_offset: i32) -> zbus::Result<String>;
}
