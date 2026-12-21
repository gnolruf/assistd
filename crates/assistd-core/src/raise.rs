//! The `raise` tool: the main agent puts questions to the user, with answers to pick from,
//! and waits for what they say; a sub-agent's go to the agent that set its task instead.

use std::borrow::Cow;
use std::iter;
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
const MAX_QUESTIONS: usize = 4;

const DESCRIPTION: &str = "Raise a question with the user, or up to four at once, and wait for the \
     answers. They pick one of your options or answer in their own words. Use it when the work turns on something \
     only the user can settle and the answer changes what you do next: which of several \
     things they meant, a choice between real alternatives, a detail you cannot find out. \
     First look for the answer with your other tools. Do not use it to ask permission, since \
     a command that needs approval asks for itself, nor to ask whether to go on, nor for \
     a choice with an obvious default: take the default and say so. When you \
     already know several questions the work needs settled, put them in one call; keep a \
     question that depends on another's answer for a later call. When a sub-agent's report \
     is `asking`, raise the questions of it that you cannot answer yourself.";

const CALLER_DESCRIPTION: &str = "Raise a question, or up to four at once, with the agent \
     that set your task, which answers from what it knows or asks the user. Use it when the \
     work turns on something only they can settle and the answer changes what you do next: \
     which of several things was meant, a choice between real alternatives, a detail you \
     cannot find out. First look for the answer with your other tools. Do not use it for a \
     choice with an obvious default: take the default and say so in your answer. Your work \
     stops at this call and goes on when the answers arrive as your next message, so put \
     every question you have in the one call, and before it write in a few lines what you \
     have found so far, which is shown with the questions.";

/// What a sub-agent is told of the questions it raised.
const PASSED_UP: &str = "Your questions went to the agent that set your task, and your work \
     stops here. Its answers come as your next message: go on from them.";

const QUESTION_PARAMETER: &str = "The question, complete in itself and ending in a question \
     mark: the user may see nothing else. No Markdown.";

const OPTIONS_PARAMETER: &str = "The answers you suggest, each a few words, distinct, and the \
     one you recommend first. Leave out \"other\": the user can always type another answer.";

const QUESTIONS_PARAMETER: &str = "The questions, in the order to ask them. Usually one.";

const NOT_ANSWERED: &str = "(not answered)";

/// Follows answers that leave a question open.
const UNANSWERED: &str = "Do not raise an unanswered question again this turn. If the rest of \
     the work does not depend on it, go on and say what you assumed; otherwise stop and say \
     what you need to know.";

/// Puts questions to whoever answers the turn's prompts.
#[derive(Debug)]
pub(crate) struct RaiseTool;

/// Passes a sub-agent's questions to the agent that set its task, which ends its run.
#[derive(Debug)]
pub(crate) struct RaiseToCaller;

#[derive(Debug, Deserialize)]
struct RaiseArgs {
    questions: Vec<Draft>,
}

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
        questions_schema()
    }

    fn bounded_by_tool_deadline(&self) -> bool {
        false
    }

    fn reads_host(&self, _args: &Value) -> bool {
        false
    }

    async fn invoke(&self, turn: &TurnContext, args: Value) -> Result<ToolOutput, ToolError> {
        let start = Instant::now();
        let questions = questions_in(args)?;
        let answers = match turn.router() {
            Some(router) => router.raise(questions.clone()).await,
            None => None,
        };
        let reply = answers_reply(&questions, answers.unwrap_or_default());
        Ok(ToolOutput::text(reply, start.elapsed()))
    }
}

#[async_trait]
impl Tool for RaiseToCaller {
    fn name(&self) -> &str {
        RAISE_TOOL
    }

    fn description(&self) -> Cow<'_, str> {
        CALLER_DESCRIPTION.into()
    }

    fn parameters_schema(&self) -> Value {
        questions_schema()
    }

    fn reads_host(&self, _args: &Value) -> bool {
        false
    }

    async fn invoke(&self, turn: &TurnContext, args: Value) -> Result<ToolOutput, ToolError> {
        let start = Instant::now();
        turn.pass_up(questions_in(args)?);
        Ok(ToolOutput::text(PASSED_UP, start.elapsed()))
    }
}

fn questions_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "questions": {
                "type": "array",
                "items": question_schema(),
                "minItems": 1,
                "maxItems": MAX_QUESTIONS,
                "description": QUESTIONS_PARAMETER
            }
        },
        "required": ["questions"]
    })
}

fn question_schema() -> Value {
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

/// What the model is told: each question with its answer, those past the last of `answers`
/// being unanswered, and what to do about any that are.
fn answers_reply(questions: &[Question], answers: Vec<QuestionAnswer>) -> String {
    let answers = answers
        .into_iter()
        .map(|answer| match answer {
            QuestionAnswer::Answered { text } => Some(text),
            QuestionAnswer::Skipped => None,
        })
        .chain(iter::repeat(None));
    let answered: Vec<(&Question, Option<String>)> = questions.iter().zip(answers).collect();
    if answered.iter().all(|(_, answer)| answer.is_none()) {
        return format!("The user did not answer. {UNANSWERED}");
    }
    if let [(_, Some(only))] = answered.as_slice() {
        return format!("The user answered: {only}");
    }
    let mut reply = "The user answered:".to_string();
    for (question, answer) in &answered {
        let answer = answer.as_deref().unwrap_or(NOT_ANSWERED);
        reply.push_str(&format!("\n- {} {answer}", question.text));
    }
    if answered.iter().any(|(_, answer)| answer.is_none()) {
        reply.push_str(&format!("\n{UNANSWERED}"));
    }
    reply
}

fn questions_in(args: Value) -> Result<Vec<Question>, ToolError> {
    let args: RaiseArgs = serde_json::from_value(args).map_err(|error| {
        ToolError::InvalidArgs(format!("the questions could not be read: {error}"))
    })?;
    if !(1..=MAX_QUESTIONS).contains(&args.questions.len()) {
        return Err(ToolError::InvalidArgs(format!(
            "`questions` must hold 1 to {MAX_QUESTIONS} questions"
        )));
    }
    args.questions.iter().map(question_from).collect()
}

fn question_from(draft: &Draft) -> Result<Question, ToolError> {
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
