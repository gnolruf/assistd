//! A question the agent raised: one of its options or the user's own words answers it, on
//! the reply's connection or for the paused task run that asked.

use std::time::Instant;

use assistd_ipc::{Question, QuestionAnswer, Request, RequestBody, TaskRunId};
use crossterm::event::{KeyCode, KeyEvent};
use uuid::Uuid;

use super::{AnswerTo, App};
use crate::choice_list::{ChoiceKey, ChoiceList};

/// An answer the question prompt offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuestionChoice {
    /// The question's option at this index.
    Option(usize),
    /// The words typed on the last row.
    OwnWords,
    Dismiss,
}

/// A question the active reply or a paused task run waits on the user to answer.
pub(crate) struct QuestionPrompt {
    pub question: Question,
    question_id: String,
    pub answer_to: AnswerTo,
    /// The question's options, then the row the user's own answer is typed on.
    pub choices: ChoiceList<QuestionChoice>,
}

impl QuestionPrompt {
    pub(crate) fn new(question_id: String, question: Question, answer_to: AnswerTo) -> Self {
        let choices = (0..question.options.len())
            .map(QuestionChoice::Option)
            .chain([QuestionChoice::OwnWords])
            .collect();
        Self {
            question,
            question_id,
            answer_to,
            choices: ChoiceList::on_first_row(choices, QuestionChoice::Dismiss),
        }
    }

    pub(super) fn question_id(&self) -> &str {
        &self.question_id
    }

    /// The answer `choice` gives; `None` for the user's own words before any are typed.
    fn answer(&self, choice: QuestionChoice) -> Option<QuestionAnswer> {
        let text = match choice {
            QuestionChoice::Option(index) => self.question.options.get(index).cloned(),
            QuestionChoice::OwnWords => self.choices.message(),
            QuestionChoice::Dismiss => return Some(QuestionAnswer::Dismissed),
        };
        text.map(|text| QuestionAnswer::Answered { text })
    }
}

impl App {
    /// Show the reply's `question` in place of an open task run's, which stays paused.
    pub(super) fn open_question(&mut self, question_id: String, question: Question) {
        self.question = Some(QuestionPrompt::new(question_id, question, AnswerTo::Reply));
        self.type_ahead.arm(Instant::now());
    }

    /// Show the question paused run `run` waits on.
    pub(super) fn open_task_run_question(
        &mut self,
        run: TaskRunId,
        question_id: String,
        question: Question,
    ) {
        let answer_to = AnswerTo::TaskRun(run);
        self.question = Some(QuestionPrompt::new(question_id, question, answer_to));
        self.type_ahead.arm(Instant::now());
    }

    /// The choice list takes the keys that pick an option or type an answer; PgUp/PgDn
    /// scroll the transcript behind the question.
    pub(super) fn on_question_key(&mut self, ev: KeyEvent) {
        let Some(prompt) = self.question.as_mut() else {
            return;
        };
        match (prompt.choices.on_key(ev), ev.code) {
            (ChoiceKey::Answered(choice), _) => self.resolve_question(choice),
            (ChoiceKey::Passed, KeyCode::PageUp) => {
                self.output.scroll_page_up(self.last_output_height);
            }
            (ChoiceKey::Passed, KeyCode::PageDown) => {
                self.output.scroll_page_down(self.last_output_height);
            }
            (ChoiceKey::Taken | ChoiceKey::Passed, _) => {}
        }
    }

    /// Send the answer `choice` gives and close the question, which stays open while that
    /// is nothing yet.
    fn resolve_question(&mut self, choice: QuestionChoice) {
        let Some(answer) = self
            .question
            .as_ref()
            .and_then(|prompt| prompt.answer(choice))
        else {
            return;
        };
        let Some(prompt) = self.question.take() else {
            return;
        };
        match prompt.answer_to {
            AnswerTo::Reply => self.send_on_reply(Request::new(
                Uuid::new_v4().to_string(),
                RequestBody::AnswerQuestion {
                    question_id: prompt.question_id,
                    answer,
                },
            )),
            AnswerTo::TaskRun(run) => {
                self.answer_task_run_question(run, prompt.question_id, answer);
            }
        }
    }
}
