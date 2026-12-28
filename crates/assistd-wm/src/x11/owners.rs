//! Which process made a window, as the X server's resource extension answers.

use x11rb::connection::Connection;
use x11rb::protocol::res::{ClientIdMask, ClientIdSpec, ConnectionExt};
use x11rb::protocol::xproto::Window;

use super::server::{Server, X11Failure, on_x_thread};
use crate::WmResult;

const OWNERS: &str = "ask the X server for the processes of windows";

/// The process of the client that made each of `windows`, in their order; `None` for a
/// window the server names no local process for.
pub(crate) async fn window_owners(windows: Vec<Window>) -> WmResult<Vec<Option<u32>>> {
    if windows.is_empty() {
        return Ok(Vec::new());
    }
    on_x_thread(OWNERS, move || owners(&Server::connect()?, &windows)).await
}

fn owners(server: &Server, windows: &[Window]) -> Result<Vec<Option<u32>>, X11Failure> {
    let asked: Vec<ClientIdSpec> = windows
        .iter()
        .map(|window| ClientIdSpec {
            client: *window,
            mask: ClientIdMask::LOCAL_CLIENT_PID,
        })
        .collect();
    let answered = server.connection.res_query_client_ids(&asked)?.reply()?.ids;
    let client_bits = !server.connection.setup().resource_id_mask;
    let owner = |window: &Window| {
        answered
            .iter()
            .find(|id| id.spec.client == window & client_bits)
            .and_then(|id| id.value.first().copied())
    };
    Ok(windows.iter().map(owner).collect())
}
