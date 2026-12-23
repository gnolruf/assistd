//! Live test against the session's accessibility bus, ignored by default;
//! run it with
//! `cargo test -p assistd-accessibility --test live -- --ignored --nocapture`.
//! Read-only: it acts on nothing.

use std::time::Duration;

use assistd_accessibility::{WalkLimits, WalkStop};
use tokio::sync::watch;

const LIMITS: WalkLimits = WalkLimits {
    max_nodes: 500,
    deadline: Duration::from_secs(5),
};

#[tokio::test]
#[ignore = "requires a session with an accessibility bus"]
async fn lists_the_apps_and_reads_each_tree_within_its_limits() {
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let (client, handle) = assistd_accessibility::start(shutdown_rx).await;
    assert!(
        client.is_connected(),
        "no accessibility bus in this session"
    );

    let enabled = client.session_enabled().await.expect("IsEnabled");
    println!("session accessibility enabled: {enabled}");

    for app in client.apps().await.expect("apps") {
        let windows = client.windows(&app).await.expect("windows");
        let tree = client.tree(&app.root, LIMITS).await.expect("tree");
        println!(
            "{} (pid {}): {} windows, {} nodes, stopped {:?}, unreadable {}",
            app.name,
            app.pid,
            windows.len(),
            tree.nodes.len(),
            tree.stopped,
            tree.unreadable
        );
        assert!(app.pid > 0);
        assert!(!tree.nodes.is_empty() && tree.nodes.len() <= LIMITS.max_nodes);
        assert_eq!(tree.nodes[0].parent, None);
        assert!(
            tree.nodes
                .iter()
                .enumerate()
                .skip(1)
                .all(|(index, node)| node.parent.is_some_and(|parent| parent < index)),
            "a node comes after its parent"
        );
        assert!(tree.stopped != Some(WalkStop::NodeCap) || tree.nodes.len() == LIMITS.max_nodes);
    }

    shutdown_tx.send(true).expect("a live supervisor");
    handle.shutdown().await;
}
