use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use tokio::sync::mpsc;

use assistd_ipc::{
    AnticipatedAction, Event, EventBody, PermissionMode, Plan, PlanId, PlanStep, PlannedAction,
    TaskAllowance,
};
use assistd_tools::test_support::{bash_policy, inert_sandbox};
use assistd_tools::{
    ActionCheck, ApprovalGate, Approvals, ConfirmRouter, ConfirmationGate, IpcConfirmationGate,
    OpenPrompts, OutputCap, PresentSpec, SearchPath, SharedDirs, ToolOutput, ToolRegistry,
    TurnContext,
};

use super::REFUSED_NOTE;
use super::recommend::recommended_mode;
use crate::build_tools::{
    PlanningCommandDeps, PlanningToolDeps, planning_commands, planning_tools,
};

fn planning_registry() -> Arc<ToolRegistry> {
    let gate: Arc<dyn ConfirmationGate> = Arc::new(IpcConfirmationGate);
    let sandbox = inert_sandbox(SharedDirs::default());
    let commands = planning_commands(PlanningCommandDeps {
        bash_cfg: Arc::new(bash_policy()),
        approved_hosts: ApprovalGate::new(Arc::clone(&gate), Arc::new(Approvals::unsaved())),
        sandbox: Arc::clone(&sandbox),
        confirmation_gate: gate,
        search: None,
        docs: None,
        stored_search: None,
    });
    planning_tools(PlanningToolDeps {
        commands,
        output_cap: Arc::new(OutputCap::new(PresentSpec::default())),
        scratch_dir: None,
        checks: ActionCheck::new(sandbox.search_path(), None),
    })
    .registry
}

async fn run(tools: &ToolRegistry, turn: &TurnContext, line: &str) -> ToolOutput {
    tools
        .get("run")
        .expect("planning offers run")
        .invoke(turn, json!({ "command": line }))
        .await
        .expect("run answers")
}

/// Whether `line` puts a confirmation prompt on a client's wire; the prompt is denied.
async fn gate_prompts(tools: &ToolRegistry, line: &str) -> bool {
    let (wire, mut prompts) = mpsc::channel(8);
    let router = ConfirmRouter::new(
        "r".into(),
        wire,
        Duration::from_millis(1),
        None,
        OpenPrompts::default(),
    );
    run(tools, &TurnContext::answered_by(router), line).await;
    matches!(
        prompts.try_recv(),
        Ok(Event {
            body: EventBody::ConfirmRequest { .. },
            ..
        })
    )
}

#[tokio::test]
async fn planning_refuses_everything_the_gate_would_prompt_for() {
    let dir = tempfile::tempdir().unwrap();
    let kept = dir.path().join("kept");
    std::fs::write(&kept, "notes").unwrap();
    let made = dir.path().join("made");
    let (kept_arg, made_arg) = (kept.display(), made.display());
    let lines = [
        format!("cat {kept_arg}"),
        format!("ls {}", dir.path().display()),
        format!("bash 'wc -c {kept_arg}'"),
        format!("bash 'rm {kept_arg}'"),
        format!("bash 'touch {made_arg}'"),
        "bash 'curl -s https://example.invalid/'".to_string(),
        "web fetch https://example.invalid/".to_string(),
        format!("write {made_arg} hi"),
        "wm focus 1".to_string(),
    ];
    let tools = planning_registry();
    let mut prompted_lines = 0;
    for line in &lines {
        let prompted = gate_prompts(&tools, line).await;
        let router = ConfirmRouter::for_planning("p".into());
        let planning = TurnContext::answered_by(Arc::clone(&router));
        let output = run(&tools, &planning, line).await;
        assert_eq!(router.refused_while_planning() > 0, prompted, "{line}");
        assert_eq!(
            output.output.contains(REFUSED_NOTE),
            prompted,
            "{line}: {}",
            output.output
        );
        prompted_lines += usize::from(prompted);
    }
    assert!(prompted_lines >= 3, "only {prompted_lines} lines asked");
    assert!(kept.exists());
    assert!(!made.exists());
}

#[test]
fn recommends_auto_only_when_offered_and_the_least_permissive_mode_on_ties() {
    let action = |action| AnticipatedAction {
        action,
        problem: None,
        outlook: Default::default(),
    };
    let push = PlannedAction::Program {
        program: "git".into(),
        subcommand: Some("push".into()),
    };
    let plan = Plan {
        id: PlanId("p".into()),
        summary: String::new(),
        steps: vec![PlanStep {
            description: String::new(),
            actions: vec![
                action(push.clone()),
                action(PlannedAction::WebHost {
                    host: "example.org".into(),
                }),
            ],
        }],
    };
    let checks = ActionCheck::new(SearchPath { dirs: Vec::new() }, None);
    let allowed = Vec::from_iter(TaskAllowance::web_host("example.org"));

    let offered = recommended_mode(&plan, &checks, &allowed, true);
    assert_eq!(offered.mode, PermissionMode::Auto);
    assert_eq!(offered.covers, vec![push.clone()]);
    assert!(offered.still_asks.is_empty());

    let withheld = recommended_mode(&plan, &checks, &allowed, false);
    assert_eq!(withheld.mode, PermissionMode::Manual);
    assert!(withheld.covers.is_empty());
    assert_eq!(withheld.still_asks, vec![push]);
}
