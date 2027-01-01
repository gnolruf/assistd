use std::path::PathBuf;

use assistd_ipc::PermissionMode;
use assistd_wm::{Abilities, OutputInfo, ResizeDir, Window, WindowId, WorkspaceId};

use super::desktop_entry::{DesktopEntry, Executable};
use super::open::{PreparedLaunch, Subject};
use super::*;
use crate::TurnContext;
use crate::chain::EntryBudget;
use crate::command::run_rendered;
use crate::commands::test_support::router_in;
use crate::commands::{RecordingGate, StubWm, test_wm};
use crate::policy::{IpcConfirmationGate, Risk, Summary, Unattended};

fn id(n: u64) -> WindowId {
    WindowId::new(n).expect("test ids are non-zero")
}

async fn run_wm(abilities: Abilities, args: &[&str]) -> CommandOutput {
    run_rendered(
        &test_wm(abilities),
        CommandInput {
            args: args.iter().copied().map(Word::bare).collect(),
            stdin: None,
            scope: crate::FileScope::Host,
            turn: TurnContext::default(),
            entries: EntryBudget::default(),
        },
    )
    .await
}

fn wm_asking(gate: Arc<dyn ConfirmationGate>, approved: Arc<Approvals>) -> WmCommand {
    let abilities = Arc::<StubWm>::default().abilities();
    WmCommand::new(abilities, gate, approved, LaunchEnv::Inherited).expect("an ability to offer")
}

async fn launch_confirmed(
    cmd: &WmCommand,
    turn: &TurnContext,
    args: &OpenArgs,
    launch: &PreparedLaunch,
) -> bool {
    let site = LaunchSite {
        tool: NAME,
        place: &workspace_phrase(args.workspace.as_ref()),
    };
    cmd.launches.confirmed(turn, site, args, launch).await
}

#[tokio::test]
async fn only_the_subcommands_the_compositor_has_abilities_for_are_offered() {
    let stub = Arc::<StubWm>::default();
    let reporting_focus_only = Abilities {
        name: "Hyprland",
        windows: None,
        launcher: None,
        ..stub.abilities()
    };
    let wm = test_wm(reporting_focus_only.clone());
    assert_eq!(wm.usage().synopsis, "<active> [args...]");
    let help = wm.help();
    for absent in ["wm list", "move <id>", "open ["] {
        assert!(!help.contains(absent), "{absent:?} in {help}");
    }

    let out = run_wm(reporting_focus_only, &["move", "42", "3"]).await;
    assert_eq!(out.exit_code, 2);
    assert_eq!(
        String::from_utf8_lossy(&out.stderr),
        "[error] wm: move: Hyprland has no window control. Available: active\n"
    );
    assert!(stub.no_backend_calls());

    let unoffered = WmCommand::new(
        Abilities::none(),
        RecordingGate::new(true),
        Arc::new(Approvals::unsaved()),
        LaunchEnv::Inherited,
    );
    assert!(unoffered.is_none());
    assert_eq!(
        test_wm(stub.abilities()).usage().synopsis,
        "<focus|move|open|active|resize|list|workspaces|outputs|layout> [args...]"
    );
}

#[tokio::test]
async fn malformed_arguments_are_rejected_before_the_backend() {
    let bad_id = |op: &str| {
        format!(
            "[error] wm: {op}: 'Firefox' is not a valid window id (positive decimal con_id). \
             Use: wm list to see ids (first TSV column)\n"
        )
    };
    let resize_use = "Use: wm resize <id> <grow|shrink> <px>\n";
    let cases: [(&[&str], String); 4] = [
        (&["move", "Firefox", "3"], bad_id("move")),
        (
            &["resize", "42", "sideways", "10"],
            format!(
                "[error] wm: resize: direction must be 'grow' or 'shrink', got 'sideways'. {resize_use}"
            ),
        ),
        (
            &["resize", "42", "grow", "lots"],
            format!(
                "[error] wm: resize: pixel amount must be a non-negative integer, got 'lots'. {resize_use}"
            ),
        ),
        (
            &["layout", "spinning"],
            "[error] wm: layout: 'spinning' is not a known layout. \
             Use: default | tabbed | stacking | splith | splitv\n"
                .to_string(),
        ),
    ];
    for (args, stderr) in cases {
        let stub = Arc::new(StubWm::default());
        let out = run_wm(stub.abilities(), args).await;
        assert_eq!(out.exit_code, 2, "{args:?}");
        assert_eq!(String::from_utf8_lossy(&out.stderr), stderr, "{args:?}");
        assert!(stub.no_backend_calls(), "{args:?}");
    }
}

#[tokio::test]
async fn resize_dispatches_typed_args() {
    let stub = Arc::new(StubWm::default());
    let out = run_wm(stub.abilities(), &["resize", "42", "grow", "50"]).await;
    assert_eq!(out.exit_code, 0);
    assert_eq!(*stub.resize_calls.lock(), [(id(42), ResizeDir::Grow, 50)]);
}

fn viewer(exec: &str) -> DesktopEntry {
    let text = format!("[Desktop Entry]\nType=Application\nName=Viewer\nExec={exec}\n");
    DesktopEntry::parse(
        PathBuf::from("/usr/share/applications/viewer.desktop"),
        "viewer",
        &text,
    )
    .expect("launchable entry")
}

fn pinned() -> Executable {
    Executable::Pinned(PathBuf::from("/usr/bin/viewer"))
}

fn open_args(args: &[&str]) -> OpenArgs {
    let args: Vec<Word> = args.iter().copied().map(Word::bare).collect();
    OpenArgs::parse(&args).expect("parsable")
}

#[test]
fn launch_lines_keep_each_target_one_word_and_refuse_option_like_ones() {
    let launch = |exec: &str, args: &[&str]| {
        PreparedLaunch::new(
            viewer(exec),
            pinned(),
            &open_args(args),
            LaunchEnv::Inherited,
        )
        .map(|launch| launch.command.as_str().to_string())
    };
    assert_eq!(
        launch(
            "viewer --url -- %U",
            &[
                "--cwd",
                "/",
                "viewer",
                "/tmp/a b;c",
                "/tmp/it's",
                "https://x.org/?q=1&r=$HOME"
            ],
        )
        .expect("launchable"),
        "cd / && exec viewer --url -- '/tmp/a b;c' '/tmp/it'\\''s' 'https://x.org/?q=1&r=$HOME'"
    );
    let accessible = PreparedLaunch::new(
        viewer("viewer"),
        pinned(),
        &open_args(&["--cwd", "/", "viewer"]),
        LaunchEnv::Accessible,
    )
    .expect("launchable");
    assert_eq!(
        accessible.command.as_str(),
        "cd / && GNOME_ACCESSIBILITY=1 QT_LINUX_ACCESSIBILITY_ALWAYS_ON=1 exec viewer"
    );
    for (exec, args) in [
        ("viewer %U", &["viewer", "--help"][..]),
        ("viewer %U", &["viewer", "notes.txt"]),
        ("viewer %U", &["viewer", "-x:y"]),
        ("viewer %F", &["viewer", "https://x.org"]),
        ("viewer", &["viewer", "/tmp/a"]),
        ("viewer %u", &["viewer", "/tmp/a", "/tmp/b"]),
        ("viewer %f", &["viewer", "/tmp/\"; kill"]),
        ("viewer", &["--cwd", "relative", "viewer"]),
    ] {
        assert!(launch(exec, args).is_err(), "{exec} {args:?}");
    }
}

#[test]
fn open_options_must_precede_the_application() {
    let args = open_args(&["--workspace", "2", "--cwd", "~/src", "nvim", "--cwd"]);
    assert_eq!(args.workspace, Some(WorkspaceId::Num(2)));
    assert!(
        args.has_targets_or_cwd(),
        "options after the app are targets"
    );
    for bad in [&["--wrkspace", "2", "nvim"][..], &["--workspace"], &[]] {
        let bad: Vec<Word> = bad.iter().copied().map(Word::bare).collect();
        assert!(OpenArgs::parse(&bad).is_err(), "{bad:?}");
    }
}

#[tokio::test]
async fn a_file_in_place_of_the_application_always_asks_and_is_named_in_the_prompt() {
    let gate = RecordingGate::new(true);
    let cmd = wm_asking(gate.clone(), Arc::new(Approvals::unsaved()));
    for (words, subject) in [
        (
            &["~/notes/report.md"][..],
            Subject::File("~/notes/report.md".to_string()),
        ),
        (
            &["/tmp/a.md", "/tmp/b.md"],
            Subject::File("/tmp/a.md".to_string()),
        ),
        (&["viewer", "/tmp/a.md"], Subject::App("viewer".to_string())),
    ] {
        assert_eq!(open_args(words).subject, subject, "{words:?}");
    }

    let args = open_args(&["/tmp/report.md"]);
    let launch = PreparedLaunch::new(viewer("viewer %F"), pinned(), &args, LaunchEnv::Inherited)
        .expect("launchable");
    assert_eq!(launch.command.as_str(), "exec viewer /tmp/report.md");
    assert!(launch_confirmed(&cmd, &TurnContext::default(), &args, &launch).await);
    let [request] = &gate.requests()[..] else {
        panic!("one prompt expected: {:?}", gate.prompts());
    };
    assert_eq!(request.summary, Summary::of("opening report.md in Viewer"));
    assert!(request.always_allow.is_empty(), "{request:?}");
    assert_eq!(request.risk, Risk::Elevated);
}

#[tokio::test]
async fn approved_apps_skip_the_prompt_only_when_launched_without_targets_or_cwd() {
    let gate = RecordingGate::new(false);
    let approved = Arc::new(Approvals::unsaved());
    approved
        .approve("/usr/share/applications/viewer.desktop -> /usr/bin/viewer")
        .await
        .expect("unsaved approvals never fail");
    let cmd = wm_asking(gate.clone(), approved);
    let confirmed = async |args: &[&str]| {
        let args = open_args(args);
        let launch =
            PreparedLaunch::new(viewer("viewer %F"), pinned(), &args, LaunchEnv::Inherited)
                .expect("launchable");
        launch_confirmed(&cmd, &TurnContext::default(), &args, &launch).await
    };
    assert!(confirmed(&["viewer"]).await);
    assert!(gate.prompts().is_empty(), "{:?}", gate.prompts());
    assert!(!confirmed(&["--workspace", "2", "viewer", "/etc/passwd"]).await);
    assert_eq!(
        gate.prompts(),
        [(
            "wm".to_string(),
            "exec viewer /etc/passwd".to_string(),
            "opens Viewer (/usr/share/applications/viewer.desktop) on workspace 2 as you, \
             outside the sandbox"
                .to_string()
        )]
    );
    assert!(!confirmed(&["--cwd", "/tmp", "viewer"]).await);
    assert_eq!(gate.prompts().len(), 2, "--cwd asks: {:?}", gate.prompts());
}

#[tokio::test]
async fn an_approval_holds_only_for_the_program_it_was_given_with() {
    let gate = RecordingGate::new(false);
    let approved = Arc::new(Approvals::unsaved());
    for key in [
        "/usr/share/applications/viewer.desktop",
        "/usr/share/applications/viewer.desktop -> /usr/bin/viewer",
    ] {
        approved.approve(key).await.expect("unsaved");
    }
    let cmd = wm_asking(gate.clone(), approved);
    let args = open_args(&["viewer"]);
    let writable = PathBuf::from("/home/me/bin/viewer");
    for (executable, always_allow, unattended_never) in [
        (
            Executable::Pinned(PathBuf::from("/usr/local/bin/viewer")),
            vec!["/usr/share/applications/viewer.desktop -> /usr/local/bin/viewer".to_string()],
            false,
        ),
        (Executable::Writable(writable.clone()), Vec::new(), true),
        (
            Executable::Unresolved("`viewer`: not found on PATH".to_string()),
            Vec::new(),
            false,
        ),
    ] {
        let before = gate.requests().len();
        let launch = PreparedLaunch::new(viewer("viewer"), executable, &args, LaunchEnv::Inherited)
            .expect("launchable");
        assert!(!launch_confirmed(&cmd, &TurnContext::default(), &args, &launch).await);
        let requests = gate.requests();
        let [request] = &requests[before..] else {
            panic!("one prompt expected for {:?}", launch.executable);
        };
        assert_eq!(request.always_allow, always_allow, "{request:?}");
        assert_eq!(
            request.unattended == Unattended::Never,
            unattended_never,
            "{request:?}"
        );
    }
    let [.., asked_about_writable, _] = &gate.requests()[..] else {
        panic!("three prompts expected");
    };
    assert_eq!(
        asked_about_writable.matched_pattern,
        "opens Viewer (/usr/share/applications/viewer.desktop) on the focused workspace as you, \
         outside the sandbox. It runs /home/me/bin/viewer, which can be changed from inside the \
         sandbox."
    );
}

#[tokio::test]
async fn a_target_for_an_app_that_takes_urls_asks_even_in_auto_mode() {
    let cmd = wm_asking(
        Arc::new(IpcConfirmationGate),
        Arc::new(Approvals::unsaved()),
    );
    for (exec, target, asks) in [
        ("viewer %F", "/tmp/notes.txt", false),
        ("viewer %U", "https://x.org/?q=secret", true),
        ("viewer %u", "/tmp/page.html", true),
    ] {
        let (router, mut rx) = router_in(PermissionMode::Auto);
        let args = open_args(&["viewer", target]);
        let launch = PreparedLaunch::new(viewer(exec), pinned(), &args, LaunchEnv::Inherited)
            .expect("launchable");
        let confirmed =
            launch_confirmed(&cmd, &TurnContext::answered_by(router), &args, &launch).await;
        assert_eq!(rx.try_recv().is_ok(), asks, "{exec} {target}");
        assert_eq!(confirmed, !asks, "{exec} {target}");
    }
}

#[tokio::test]
async fn list_emits_tsv_sorted_by_workspace_then_app() {
    let stub = Arc::new(StubWm {
        windows: vec![
            Window {
                id: id(1001),
                app: Some("Firefox".into()),
                title: Some("GitHub".into()),
                workspace: Some("3".into()),
                pid: None,
            },
            Window {
                id: id(1002),
                app: Some("code".into()),
                title: Some("wm.rs".into()),
                workspace: Some("1".into()),
                pid: None,
            },
            Window {
                id: id(1003),
                app: Some("Alacritty".into()),
                title: None,
                workspace: Some("1".into()),
                pid: None,
            },
        ],
        ..Default::default()
    });
    let out = run_wm(stub.abilities(), &["list"]).await;
    assert_eq!(out.exit_code, 0);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "1003\tAlacritty\t1\t\n1002\tcode\t1\twm.rs\n1001\tFirefox\t3\tGitHub\n"
    );
}

#[tokio::test]
async fn outputs_emits_tsv_sorted_by_name() {
    let stub = Arc::new(StubWm {
        outputs: vec![
            OutputInfo {
                name: "DP-2".into(),
                active: true,
                primary: false,
                current_mode: Some((2560, 1440, 144_000)),
                scale: Some(1.0),
                focused_workspace: Some("3".into()),
            },
            OutputInfo {
                name: "DP-1".into(),
                active: true,
                primary: true,
                current_mode: Some((1920, 1080, 59_951)),
                scale: Some(1.5),
                focused_workspace: Some("1:web".into()),
            },
        ],
        ..Default::default()
    });
    let out = run_wm(stub.abilities(), &["outputs"]).await;
    assert_eq!(out.exit_code, 0);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "DP-1\t*\t*\t1920x1080@59.951Hz\t1.5\t1:web\nDP-2\t*\t-\t2560x1440@144Hz\t1\t3\n"
    );
}
