//! The questions the agent raised: each is answered on a page of its own, by an option or the
//! user's own words, and a last page submits the answers on the reply's connection or to the
//! paused task run that asked.

use std::time::Instant;

use assistd_ipc::{Question, QuestionAnswer, Request, RequestBody, TaskRunId};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use uuid::Uuid;

use super::{AnswerTo, App};
use crate::choice_list::{ChoiceKey, ChoiceList};

/// An answer a question's page offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuestionChoice {
    /// The question's option at this index.
    Option(usize),
    /// The words typed on the last row.
    OwnWords,
    /// Close every question, leaving those not answered yet unanswered.
    Dismiss,
}

/// What a key did to a [`QuestionPrompt`].
enum QuestionKey {
    /// The answers go to the agent as they stand.
    Finished,
    Taken,
    /// The prompt has no use for it.
    Passed,
}

/// One question and the answer picked for it so far.
pub(crate) struct QuestionPage {
    pub question: Question,
    /// The question's options, then the row the user's own answer is typed on.
    pub choices: ChoiceList<QuestionChoice>,
    pub picked: Option<QuestionChoice>,
}

impl QuestionPage {
    fn new(question: Question) -> Self {
        let choices = (0..question.options.len())
            .map(QuestionChoice::Option)
            .chain([QuestionChoice::OwnWords])
            .collect();
        Self {
            question,
            choices: ChoiceList::on_first_row(choices, QuestionChoice::Dismiss),
            picked: None,
        }
    }

    /// The answer as it stands; `None` before one is picked, and for the user's own words
    /// while there are none.
    pub(crate) fn answer(&self) -> Option<String> {
        match self.picked? {
            QuestionChoice::Option(index) => self.question.options.get(index).cloned(),
            QuestionChoice::OwnWords => self.choices.message(),
            QuestionChoice::Dismiss => None,
        }
    }
}

/// Questions the active reply or a paused task run waits on the user to answer.
pub(crate) struct QuestionPrompt {
    raise_id: String,
    pub answer_to: AnswerTo,
    pages: Vec<QuestionPage>,
    /// The page on screen; the one past the questions submits the answers.
    shown: usize,
}

impl QuestionPrompt {
    pub(crate) fn new(raise_id: String, questions: Vec<Question>, answer_to: AnswerTo) -> Self {
        Self {
            raise_id,
            answer_to,
            pages: questions.into_iter().map(QuestionPage::new).collect(),
            shown: 0,
        }
    }

    pub(super) fn raise_id(&self) -> &str {
        &self.raise_id
    }

    pub(crate) fn pages(&self) -> &[QuestionPage] {
        &self.pages
    }

    /// The question on screen and its place among them, from 1; `None` on the submit page.
    pub(crate) fn shown_question(&self) -> Option<(usize, &QuestionPage)> {
        Some((self.shown + 1, self.pages.get(self.shown)?))
    }

    /// Answering a question shows the next page; Left and Right turn pages without answering.
    /// Enter on the submit page, or Esc or Ctrl+C on any, finishes.
    fn on_key(&mut self, ev: KeyEvent) -> QuestionKey {
        match ev.code {
            KeyCode::Left => {
                self.shown = self.shown.saturating_sub(1);
                return QuestionKey::Taken;
            }
            KeyCode::Right => {
                self.shown = (self.shown + 1).min(self.pages.len());
                return QuestionKey::Taken;
            }
            _ => {}
        }
        let Some(page) = self.pages.get_mut(self.shown) else {
            return on_submit_page_key(ev);
        };
        match page.choices.on_key(ev) {
            ChoiceKey::Answered(QuestionChoice::Dismiss) => return QuestionKey::Finished,
            ChoiceKey::Answered(choice) => {
                page.picked = Some(choice);
                if page.answer().is_some() {
                    self.shown += 1;
                }
            }
            ChoiceKey::Taken => {}
            ChoiceKey::Passed => return QuestionKey::Passed,
        }
        QuestionKey::Taken
    }

    fn answers(&self) -> Vec<QuestionAnswer> {
        self.pages
            .iter()
            .map(|page| match page.answer() {
                Some(text) => QuestionAnswer::Answered { text },
                None => QuestionAnswer::Skipped,
            })
            .collect()
    }
}

fn on_submit_page_key(ev: KeyEvent) -> QuestionKey {
    match ev.code {
        KeyCode::Enter | KeyCode::Esc => QuestionKey::Finished,
        KeyCode::Char('c') if ev.modifiers.contains(KeyModifiers::CONTROL) => QuestionKey::Finished,
        _ => QuestionKey::Passed,
    }
}

impl App {
    /// Show the reply's `questions` in place of an open task run's, which stays paused.
    pub(super) fn open_questions(&mut self, raise_id: String, questions: Vec<Question>) {
        self.question = Some(QuestionPrompt::new(raise_id, questions, AnswerTo::Reply));
        self.type_ahead.arm(Instant::now());
    }

    /// Show the questions paused run `run` waits on.
    pub(super) fn open_task_run_questions(
        &mut self,
        run: TaskRunId,
        raise_id: String,
        questions: Vec<Question>,
    ) {
        let answer_to = AnswerTo::TaskRun(run);
        self.question = Some(QuestionPrompt::new(raise_id, questions, answer_to));
        self.type_ahead.arm(Instant::now());
    }

    /// The prompt takes the keys that answer, turn pages and submit; PgUp/PgDn scroll the
    /// transcript behind it.
    pub(super) fn on_question_key(&mut self, ev: KeyEvent) {
        let Some(prompt) = self.question.as_mut() else {
            return;
        };
        match (prompt.on_key(ev), ev.code) {
            (QuestionKey::Finished, _) => self.submit_answers(),
            (QuestionKey::Passed, KeyCode::PageUp) => {
                self.output.scroll_page_up(self.last_output_height);
            }
            (QuestionKey::Passed, KeyCode::PageDown) => {
                self.output.scroll_page_down(self.last_output_height);
            }
            (QuestionKey::Taken | QuestionKey::Passed, _) => {}
        }
    }

    /// Send the answers as they stand and close the prompt.
    fn submit_answers(&mut self) {
        let Some(prompt) = self.question.take() else {
            return;
        };
        let answers = prompt.answers();
        match prompt.answer_to {
            AnswerTo::Reply => self.send_on_reply(Request::new(
                Uuid::new_v4().to_string(),
                RequestBody::AnswerQuestions {
                    raise_id: prompt.raise_id,
                    answers,
                },
            )),
            AnswerTo::TaskRun(run) => {
                self.answer_task_run_questions(run, prompt.raise_id, answers);
            }
        }
    }
}
