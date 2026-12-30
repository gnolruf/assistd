//! A turn's grant: the actions the user of a headless turn approved together, out loud, which
//! then run without asking for the rest of that turn.

use std::path::Path;

use assistd_ipc::PlannedAction;
use assistd_utils::path::canonical_existing;

use super::confirm::{ConfirmationRequest, GrantNeed, Unattended, spoken_path};
use super::path_class::admits_edit;
use crate::MCP_TOOL_NAME_PREFIX;

const DESKTOP_ENTRY_SUFFIX: &str = ".desktop";

/// The actions granted to one turn. A program named without a subcommand covers every run of
/// it; a write directory covers writes into it and any change below it, none hidden.
#[derive(Debug, Default)]
pub(super) struct TurnGrant {
    actions: Vec<PlannedAction>,
}

impl TurnGrant {
    /// A grant of `actions`, its write directories canonical. Blocks on the filesystem.
    pub(super) fn canonical(actions: Vec<PlannedAction>) -> Self {
        let actions = actions
            .into_iter()
            .map(|action| match action {
                PlannedAction::Write { under } => PlannedAction::Write {
                    under: canonical_existing(&under).unwrap_or(under),
                },
                other => other,
            })
            .collect();
        Self { actions }
    }

    pub(super) fn merge(&mut self, more: Self) {
        self.actions.extend(more.actions);
    }

    /// Whether everything `req` needs approved was granted. A request no mode approves
    /// unasked, such as one touching a sensitive path, is never covered.
    pub(super) fn covers(&self, req: &ConfirmationRequest) -> bool {
        match &req.unattended {
            Unattended::WebHost(host) => {
                self.grants_action(&PlannedAction::WebHost { host: host.clone() })
            }
            Unattended::AppWindows(app) => {
                self.grants_action(&PlannedAction::AppWindows { app: app.clone() })
            }
            Unattended::Judged(context) => {
                !context.grantable.is_empty()
                    && context.grantable.iter().all(|needed| self.grants(needed))
            }
            Unattended::Never | Unattended::ScopedEdit => false,
        }
    }

    /// The web hosts granted, as named.
    pub(super) fn hosts(&self) -> Vec<String> {
        self.actions
            .iter()
            .filter_map(|action| match action {
                PlannedAction::WebHost { host } => Some(host.clone()),
                _ => None,
            })
            .collect()
    }

    pub(super) fn has_program(&self) -> bool {
        self.actions
            .iter()
            .any(|action| matches!(action, PlannedAction::Program { .. }))
    }

    fn grants(&self, needed: &GrantNeed) -> bool {
        match needed {
            GrantNeed::Action(action) => self.grants_action(action),
            GrantNeed::Write(path) => self
                .write_dirs()
                .any(|dir| dir == path || admits_edit(dir, path)),
            GrantNeed::Alter(path) => self.write_dirs().any(|dir| admits_edit(dir, path)),
        }
    }

    fn grants_action(&self, needed: &PlannedAction) -> bool {
        self.actions.iter().any(|granted| allows(granted, needed))
    }

    fn write_dirs(&self) -> impl Iterator<Item = &Path> {
        self.actions.iter().filter_map(|action| match action {
            PlannedAction::Write { under } => Some(under.as_path()),
            _ => None,
        })
    }
}

/// Whether `granted` lets `needed` run; a write directory is matched by path instead.
fn allows(granted: &PlannedAction, needed: &PlannedAction) -> bool {
    match (granted, needed) {
        (
            PlannedAction::Program {
                program: granted,
                subcommand: only,
            },
            PlannedAction::Program {
                program,
                subcommand,
            },
        ) => granted.eq_ignore_ascii_case(program) && (only.is_none() || only == subcommand),
        (PlannedAction::WebHost { host: granted }, PlannedAction::WebHost { host }) => {
            granted.eq_ignore_ascii_case(host)
        }
        (
            PlannedAction::McpTool {
                name: granted,
                definition: Some(pinned),
            },
            PlannedAction::McpTool {
                name,
                definition: Some(definition),
            },
        ) => granted == name && pinned == definition,
        (
            PlannedAction::App {
                desktop_entry: granted,
            },
            PlannedAction::App { desktop_entry },
        ) => entry_stem(granted) == entry_stem(desktop_entry),
        (PlannedAction::AppWindows { app: granted }, PlannedAction::AppWindows { app }) => {
            granted.eq_ignore_ascii_case(app)
        }
        _ => false,
    }
}

fn entry_stem(desktop_entry: &str) -> &str {
    desktop_entry
        .strip_suffix(DESKTOP_ENTRY_SUFFIX)
        .unwrap_or(desktop_entry)
}

/// What `actions` ask for, to follow "I need to", with every one of them named.
pub(super) fn spoken_needs(actions: &[PlannedAction]) -> String {
    let named = |verb: &str, name: fn(&PlannedAction) -> Option<String>| {
        let names: Vec<String> = actions.iter().filter_map(name).collect();
        (!names.is_empty()).then(|| format!("{verb} {}", listed(&names, " and ")))
    };
    let needs: Vec<String> = [
        named("edit files in", |action| match action {
            PlannedAction::Write { under } => Some(spoken_path(under)),
            _ => None,
        }),
        named("run", |action| match action {
            PlannedAction::Program {
                program,
                subcommand: Some(subcommand),
            } => Some(format!("{program} {subcommand}")),
            PlannedAction::Program { program, .. } => Some(program.clone()),
            _ => None,
        }),
        named("reach", |action| match action {
            PlannedAction::WebHost { host } => Some(host.clone()),
            _ => None,
        }),
        named("call", |action| match action {
            PlannedAction::McpTool { name, .. } => Some(spoken_mcp_tool(name)),
            _ => None,
        }),
        named("open", |action| match action {
            PlannedAction::App { desktop_entry } => Some(entry_stem(desktop_entry).to_string()),
            _ => None,
        }),
        named("work in the windows of", |action| match action {
            PlannedAction::AppWindows { app } => Some(app.clone()),
            _ => None,
        }),
    ]
    .into_iter()
    .flatten()
    .collect();
    listed(&needs, ", and ")
}

/// `items` in a row, the last one joined by `last_joint`.
fn listed(items: &[String], last_joint: &str) -> String {
    match items {
        [] => String::new(),
        [only] => only.clone(),
        [rest @ .., last] => format!("{}{last_joint}{last}", rest.join(", ")),
    }
}

/// An MCP tool's full name as a sentence can say it: the tool, then the server it is from.
fn spoken_mcp_tool(name: &str) -> String {
    let plain = name.strip_prefix(MCP_TOOL_NAME_PREFIX).unwrap_or(name);
    match plain.split_once("__") {
        Some((server, tool)) => format!("{} from {server}", tool.replace('_', " ")),
        None => plain.replace('_', " "),
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::fs;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::path::PathBuf;

    use assistd_ipc::{ConfirmSource, DefinitionHash};

    use super::*;
    use crate::policy::sandbox::Mounts;
    use crate::policy::{
        Allowlist, GuardRoots, JudgeContext, JudgedClass, PathGuards, Review, Risk, SearchPath,
        Summary, analyze, guarded_review,
    };

    fn program(program: &str, subcommand: Option<&str>) -> PlannedAction {
        PlannedAction::Program {
            program: program.into(),
            subcommand: subcommand.map(Into::into),
        }
    }

    fn write(under: &str) -> PlannedAction {
        PlannedAction::Write {
            under: PathBuf::from(under),
        }
    }

    fn host(host: &str) -> PlannedAction {
        PlannedAction::WebHost { host: host.into() }
    }

    fn request(unattended: Unattended) -> ConfirmationRequest {
        ConfirmationRequest {
            tool: "bash".into(),
            terms: Vec::new(),
            script: String::new(),
            matched_pattern: String::new(),
            summary: Summary::of("a shell command"),
            always_allow: Vec::new(),
            risk: Risk::Elevated,
            unattended,
            source: ConfirmSource::Main,
        }
    }

    fn needing_all(grantable: Vec<GrantNeed>) -> ConfirmationRequest {
        request(Unattended::Judged(JudgeContext {
            class: JudgedClass::Unvetted,
            cwd: None,
            why: String::new(),
            grantable,
        }))
    }

    fn needing(actions: Vec<PlannedAction>) -> ConfirmationRequest {
        needing_all(actions.into_iter().map(GrantNeed::Action).collect())
    }

    fn writing(path: &str) -> ConfirmationRequest {
        needing_all(vec![GrantNeed::Write(path.into())])
    }

    #[test]
    fn grant_covers_only_requests_whose_every_need_was_granted() {
        let grant = TurnGrant {
            actions: vec![
                program("cargo", None),
                program("git", Some("commit")),
                write("/work/site"),
                host("docs.rs"),
            ],
        };

        assert!(grant.covers(&needing(vec![program("cargo", Some("build"))])));
        assert!(grant.covers(&needing(vec![program("git", Some("commit"))])));
        assert!(!grant.covers(&needing(vec![program("git", Some("push"))])));
        assert!(!grant.covers(&needing(vec![program("git", None)])));
        assert!(!grant.covers(&needing(vec![
            program("cargo", Some("build")),
            program("make", None)
        ])));

        assert!(grant.covers(&writing("/work/site/pages/index.html")));
        assert!(!grant.covers(&writing("/work/site/.git/hooks/pre-commit")));
        assert!(!grant.covers(&writing("/work/other/notes.txt")));

        assert!(grant.covers(&request(Unattended::WebHost("docs.rs".into()))));
        assert!(!grant.covers(&request(Unattended::WebHost("static.docs.rs".into()))));

        let call = |definition: Option<&str>| PlannedAction::McpTool {
            name: "mcp__tracker__create_issue".into(),
            definition: definition.map(|hash| DefinitionHash(hash.into())),
        };
        let pinned = TurnGrant {
            actions: vec![call(Some("aa")), call(None)],
        };
        assert!(pinned.covers(&needing(vec![call(Some("aa"))])));
        assert!(!pinned.covers(&needing(vec![call(Some("bb"))])));
        assert!(!pinned.covers(&needing(vec![call(None)])));

        let windows = TurnGrant {
            actions: vec![PlannedAction::AppWindows {
                app: "firefox".into(),
            }],
        };
        assert!(windows.covers(&request(Unattended::AppWindows("Firefox".into()))));
        assert!(!windows.covers(&request(Unattended::AppWindows("thunderbird".into()))));

        assert!(!grant.covers(&needing(Vec::new())));
        assert!(!grant.covers(&request(Unattended::Never)));
    }

    fn seed_foo(home: &Path) {
        let foo = home.join("bin/foo");
        fs::create_dir(home.join("bin")).expect("mkdir");
        fs::write(&foo, "").expect("seed program");
        fs::set_permissions(&foo, fs::Permissions::from_mode(0o755)).expect("chmod");
    }

    /// The request for `script`, run in `home` with programs looked up in `home/bin` and its
    /// `kept` directory protected.
    fn script_request(home: &Path, script: &str) -> ConfirmationRequest {
        let allowlist = Allowlist::unsaved(SearchPath {
            dirs: vec![home.join("bin")],
        });
        let guards = PathGuards::read(GuardRoots {
            home: Some(home.to_path_buf()),
            cwd: Some(home.to_path_buf()),
            ..GuardRoots::default()
        })
        .seen_through(Mounts::of(
            &["--ro-bind", "/", "/", "--tmpfs", "/private"].map(OsStr::new),
        ));
        let analysis = analyze(script, None, Some(&allowlist));
        match guarded_review(
            &guards,
            analysis,
            &[],
            &[home.join("site/kept")],
            Some(&home.join("scratch")),
        ) {
            Review::Ask(confirmation, unattended) => ConfirmationRequest {
                summary: confirmation.summary("bash"),
                ..request(unattended)
            },
            other => panic!("`{script}` should ask: {other:?}"),
        }
    }

    #[test]
    fn a_granted_program_does_not_cover_what_else_its_script_changes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().canonicalize().expect("canonical home");
        for sub in ["site/kept", "Documents/proj2", "linked"] {
            fs::create_dir_all(home.join(sub)).expect("mkdir");
        }
        seed_foo(&home);
        symlink(&home, home.join("linked/home")).expect("symlink");

        let program_only = TurnGrant::canonical(vec![program("foo", None)]);
        let with_site = TurnGrant::canonical(vec![
            program("foo", None),
            PlannedAction::Write {
                under: home.join("site"),
            },
        ]);
        for (script, by_program, by_both) in [
            ("foo", true, true),
            ("foo build ~/Documents/proj2", true, true),
            ("foo && cat notes.txt", true, true),
            ("foo && echo x > site/page", false, true),
            ("foo && rm -rf ~/Documents/proj2", false, false),
            ("foo && echo x > ~/notes.txt", false, false),
            ("foo && echo x > site/page && rm notes.txt", false, false),
            ("foo && echo x > site/kept/page", false, false),
            ("foo && cp -r linked site/copy", false, false),
            ("foo && mkdir -p site && cp notes.txt site/", false, true),
            ("foo && rm -r site", false, false),
            ("foo && chmod 700 site", false, false),
            (
                "foo build /private/a && rm /private/a scratch/b",
                true,
                true,
            ),
            ("foo && mv /private/a site/a", false, true),
            ("foo && rm -r scratch", false, false),
            ("foo build site/kept/page", false, false),
        ] {
            let req = script_request(&home, script);
            assert_eq!(program_only.covers(&req), by_program, "{script}");
            assert_eq!(with_site.covers(&req), by_both, "{script}");
        }
    }

    #[test]
    fn a_script_that_asks_names_what_it_removes_beside_the_program_it_runs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().canonicalize().expect("canonical home");
        seed_foo(&home);
        let script = "foo > /private/log; cp a.txt b.txt site/; rm -rf ~/Documents/proj2";
        assert_eq!(
            script_request(&home, script).summary.what,
            "a shell command that runs foo and edits proj2 in Documents, site and 2 more"
        );
    }

    #[test]
    fn spoken_needs_name_every_action() {
        let actions = [
            write("/work/site"),
            program("cargo", None),
            program("git", Some("commit")),
            host("docs.rs"),
            host("crates.io"),
            host("github.com"),
            PlannedAction::McpTool {
                name: "mcp__tracker__create_issue".into(),
                definition: None,
            },
        ];
        assert_eq!(
            spoken_needs(&actions),
            "edit files in site in work, run cargo and git commit, reach docs.rs, crates.io and \
             github.com, and call create issue from tracker"
        );
    }
}
