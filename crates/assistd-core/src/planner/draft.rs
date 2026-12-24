//! The plan, or the rewritten task prompt with its plan, as the model writes it, held to a
//! schema by grammar, and the [`Plan`] it becomes once its actions are read and checked.

use serde::Deserialize;
use serde_json::{Map, Value, json};

use assistd_ipc::task::MAX_TASK_PROMPT_BYTES;
use assistd_ipc::{AnticipatedAction, Plan, PlanId, PlanStep, PlannedAction};
use assistd_tools::{ActionCheck, Tool, ToolRegistry};
use assistd_utils::path::expand_tilde_from_env;

use super::WorkPermissions;

const SUMMARY_MAX_CHARS: usize = 800;
/// A character is at most four bytes, so a prompt of this many always fits a task prompt.
const PROMPT_MAX_CHARS: usize = MAX_TASK_PROMPT_BYTES / 4;
const STEPS_MAX_ITEMS: usize = 16;
const DESCRIPTION_MAX_CHARS: usize = 400;
const ACTIONS_MAX_ITEMS: usize = 8;
const TARGET_MAX_CHARS: usize = 300;
const SUBCOMMAND_MAX_CHARS: usize = 64;

/// The model's plan, before its actions are checked.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PlanDraft {
    summary: String,
    steps: Vec<DraftStep>,
}

/// The model's rewritten task prompt and the plan of it, before its actions are checked.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RefinementDraft {
    prompt: String,
    summary: String,
    steps: Vec<DraftStep>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DraftStep {
    description: String,
    actions: Vec<DraftAction>,
}

/// An anticipated action as the model names it: a kind and the one thing it applies to.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct DraftAction {
    kind: DraftKind,
    target: String,
    subcommand: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum DraftKind {
    Program,
    WebHost,
    McpTool,
    App,
    AppWindows,
    Write,
}

impl PlanDraft {
    /// The JSON schema the plan request is held to by grammar.
    pub(super) fn schema() -> Map<String, Value> {
        let step = json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "description": text(DESCRIPTION_MAX_CHARS),
                "actions": {
                    "type": "array",
                    "items": DraftAction::schema(),
                    "maxItems": ACTIONS_MAX_ITEMS
                }
            },
            "required": ["description", "actions"]
        });
        Map::from_iter([
            ("type".into(), json!("object")),
            ("additionalProperties".into(), json!(false)),
            (
                "properties".into(),
                json!({
                    "summary": text(SUMMARY_MAX_CHARS),
                    "steps": {"type": "array", "items": step, "maxItems": STEPS_MAX_ITEMS}
                }),
            ),
            ("required".into(), json!(["summary", "steps"])),
        ])
    }

    /// The plan under a fresh id, each step's repeated actions merged and every action checked
    /// by `checks` against `tools` and the work's `permissions`. Blocks on the filesystem.
    pub(super) fn into_plan(
        self,
        checks: &ActionCheck,
        tools: &ToolRegistry,
        permissions: &WorkPermissions,
    ) -> Plan {
        let steps = self
            .steps
            .into_iter()
            .map(|step| PlanStep {
                description: step.description.trim().to_string(),
                actions: anticipated(step.actions, checks, tools, permissions),
            })
            .collect();
        Plan {
            id: PlanId(uuid::Uuid::new_v4().to_string()),
            summary: self.summary.trim().to_string(),
            steps,
        }
    }
}

impl RefinementDraft {
    /// The JSON schema the refinement request is held to by grammar: the plan's, with the
    /// prompt ahead of it.
    pub(super) fn schema() -> Map<String, Value> {
        let mut schema = PlanDraft::schema();
        let prompt = json!({"type": "string", "minLength": 1, "maxLength": PROMPT_MAX_CHARS});
        let mut properties = Map::from_iter([("prompt".into(), prompt)]);
        if let Some(Value::Object(plan)) = schema.remove("properties") {
            properties.extend(plan);
        }
        schema.insert("properties".into(), Value::Object(properties));
        schema.insert("required".into(), json!(["prompt", "summary", "steps"]));
        schema
    }

    /// The rewritten prompt, trimmed, and the plan draft.
    pub(super) fn into_parts(self) -> (String, PlanDraft) {
        let plan = PlanDraft {
            summary: self.summary,
            steps: self.steps,
        };
        (self.prompt.trim().to_string(), plan)
    }
}

impl DraftAction {
    /// The JSON schema of one anticipated action.
    pub(super) fn schema() -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["program", "web_host", "mcp_tool", "app", "app_windows", "write"]
                },
                "target": text(TARGET_MAX_CHARS),
                "subcommand": text(SUBCOMMAND_MAX_CHARS)
            },
            "required": ["kind", "target"]
        })
    }

    /// The action named, an MCP tool pinned to the definition `tools` holds for it.
    fn into_action(self, tools: &ToolRegistry) -> PlannedAction {
        let target = self.target.trim().to_string();
        match self.kind {
            DraftKind::Program => PlannedAction::Program {
                program: target,
                subcommand: self
                    .subcommand
                    .map(|subcommand| subcommand.trim().to_string())
                    .filter(|subcommand| !subcommand.is_empty()),
            },
            DraftKind::WebHost => PlannedAction::WebHost {
                host: target.to_ascii_lowercase(),
            },
            DraftKind::McpTool => PlannedAction::McpTool {
                definition: tools.get(&target).and_then(Tool::definition),
                name: target,
            },
            DraftKind::App => PlannedAction::App {
                desktop_entry: target,
            },
            DraftKind::AppWindows => PlannedAction::AppWindows { app: target },
            DraftKind::Write => PlannedAction::Write {
                under: expand_tilde_from_env(&target),
            },
        }
    }
}

/// `actions`, each once, with what `checks` finds wrong with it and whether the work's
/// `permissions` let it run unasked. Blocks on the filesystem.
pub(super) fn anticipated(
    actions: Vec<DraftAction>,
    checks: &ActionCheck,
    tools: &ToolRegistry,
    permissions: &WorkPermissions,
) -> Vec<AnticipatedAction> {
    let mut distinct: Vec<PlannedAction> = Vec::new();
    for action in actions.into_iter().map(|action| action.into_action(tools)) {
        if !distinct.contains(&action) {
            distinct.push(action);
        }
    }
    distinct
        .into_iter()
        .map(|action| AnticipatedAction {
            problem: checks.problem(&action, tools),
            outlook: checks.outlook(&action, permissions.mode, &permissions.allowed_hosts),
            action,
        })
        .collect()
}

fn text(max_chars: usize) -> Value {
    json!({"type": "string", "maxLength": max_chars})
}
