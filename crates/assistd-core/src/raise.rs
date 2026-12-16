//! The `raise` tool: the main agent puts a question to the user, with answers to pick from,
//! and waits for what they say.

use std::borrow::Cow;
use std::time::Instant;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};

use assistd_ipc::{Question, QuestionAnswer, RAISE_TOOL};
use assistd_tools::{Tool, ToolError, ToolOutput, TurnContext};

const QUESTION_MAX_CHARS: usize = 400;
const OPTION_MAX_CHARS: usize = 120;
const MIN_OPTIONS: usize = 2;
const MAX_OPTIONS: usize = 6;

const DESCRIPTION: &str = "Raise a question with the user and wait for the answer. They pick one \
     of your options or answer in their own words. Use it when the work turns on something \
     only the user can settle and the answer changes what you do next: which of several \
     things they meant, a choice between real alternatives, a detail you cannot find out. \
     First look for the answer with your other tools. Do not use it to ask permission, since \
     a command that needs approval asks for itself, nor to ask whether to go on, nor for \
     a choice with an obvious default: take the default and say so. Ask one question per \
     call. When a sub-agent's report leaves a question open, raise it yourself.";

const QUESTION_PARAMETER: &str = "The question, complete in itself and ending in a question \
     mark: the user may see nothing else. No Markdown.";

const OPTIONS_PARAMETER: &str = "The answers you suggest, each a few words, distinct, and the \
     one you recommend first. Leave out \"other\": the user can always type another answer.";

const DISMISSED: &str = "The user closed the question without answering. Do not raise it again. \
     If the rest of the work does not depend on it, go on and say what you assumed; otherwise \
     stop and say what you need to know.";

const UNANSWERED: &str = "Nobody answered the question. Do not raise it again this turn. If the \
     rest of the work does not depend on it, go on and say what you assumed; otherwise stop \
     and say what you need to know.";

/// Puts a question to whoever answers the turn's prompts.
#[derive(Debug)]
pub(crate) struct RaiseTool;

/// A question as the model writes it.
#[derive(Debug, Deserialize)]
struct Draft {
    question: String,
    options: Vec<String>,
}

#[async_trait]
impl Tool for RaiseTool {
    fn name(&self) -> &str {
        RAISE_TOOL
    }

    fn description(&self) -> Cow<'_, str> {
        DESCRIPTION.into()
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "maxLength": QUESTION_MAX_CHARS,
                    "description": QUESTION_PARAMETER
                },
                "options": {
                    "type": "array",
                    "items": { "type": "string", "maxLength": OPTION_MAX_CHARS },
                    "minItems": MIN_OPTIONS,
                    "maxItems": MAX_OPTIONS,
                    "description": OPTIONS_PARAMETER
                }
            },
            "required": ["question", "options"]
        })
    }

    fn bounded_by_tool_deadline(&self) -> bool {
        false
    }

    fn reads_host(&self, _args: &Value) -> bool {
        false
    }

    async fn invoke(&self, turn: &TurnContext, args: Value) -> Result<ToolOutput, ToolError> {
        let start = Instant::now();
        let question = question_in(args)?;
        let answer = match turn.router() {
            Some(router) => router.raise(question).await,
            None => None,
        };
        let reply = match answer {
            Some(QuestionAnswer::Answered { text }) => format!("The user answered: {text}"),
            Some(QuestionAnswer::Dismissed) => DISMISSED.to_string(),
            None => UNANSWERED.to_string(),
        };
        Ok(ToolOutput::text(reply, start.elapsed()))
    }
}

/// The question in `args`, trimmed. Errors unless it has text and from [`MIN_OPTIONS`] to
/// [`MAX_OPTIONS`] options that do too, all short enough to show.
fn question_in(args: Value) -> Result<Question, ToolError> {
    let draft: Draft = serde_json::from_value(args).map_err(|error| {
        ToolError::InvalidArgs(format!("the question could not be read: {error}"))
    })?;
    if !(MIN_OPTIONS..=MAX_OPTIONS).contains(&draft.options.len()) {
        return Err(ToolError::InvalidArgs(format!(
            "`options` must hold {MIN_OPTIONS} to {MAX_OPTIONS} answers"
        )));
    }
    let text = trimmed_within("question", &draft.question, QUESTION_MAX_CHARS)?;
    let options = draft
        .options
        .iter()
        .map(|option| trimmed_within("options", option, OPTION_MAX_CHARS))
        .collect::<Result<_, _>>()?;
    Ok(Question { text, options })
}

fn trimmed_within(argument: &str, text: &str, max_chars: usize) -> Result<String, ToolError> {
    let text = text.trim();
    if text.is_empty() || text.chars().count() > max_chars {
        return Err(ToolError::InvalidArgs(format!(
            "`{argument}` must be text of 1 to {max_chars} characters"
        )));
    }
    Ok(text.to_string())
}
