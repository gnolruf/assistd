//! `/tasks`: the tasks panel drawn in place of the transcript, its requests sent on
//! connections of their own, and the answers to the prompts paused task runs wait on.

use assistd_ipc::{Event, QuestionAnswer, TaskQueueSnapshot, TaskRunId};
use crossterm::event::KeyEvent;
use uuid::Uuid;

use super::{AnswerTo, App, ConfirmAnswer, Panel, WireStream};
use crate::tasks::{
    PanelAction, RunOffers, TasksPanel, paused_prompts, task_answer, task_confirm, waits_on,
};

impl App {
    pub(super) fn open_tasks_panel(&mut self) {
        let offers = RunOffers {
            auto_mode: self.auto_mode_offered,
            agents: self.agents.iter().map(|agent| agent.name.clone()).collect(),
        };
        let panel = TasksPanel::new(offers, self.task_queue.clone());
        self.panel = Some(Panel::Tasks(Box::new(panel)));
        self.send_tasks_requests();
    }

    pub(crate) fn task_queue(&self) -> Option<&TaskQueueSnapshot> {
        self.task_queue.as_ref()
    }

    pub(super) fn on_tasks_key(&mut self, ev: KeyEvent) {
        let Some(Panel::Tasks(panel)) = self.panel.as_mut() else {
            return;
        };
        let action = panel.on_key(ev);
        self.send_tasks_requests();
        match action {
            PanelAction::Stay => {}
            PanelAction::Close => self.panel = None,
            PanelAction::Resume(target) => {
                self.panel = None;
                self.switch_branch(target);
            }
            PanelAction::Answer(run, prompt) => self.open_task_run_prompt(run, prompt),
        }
    }

    pub(super) fn on_tasks_event(&mut self, ev: Event) {
        if let Some(Panel::Tasks(panel)) = self.panel.as_mut() {
            panel.on_event(ev);
            self.send_tasks_requests();
        }
    }

    pub(super) fn fail_tasks_stream(&mut self, message: &str) {
        if let Some(Panel::Tasks(panel)) = self.panel.as_mut() {
            panel.on_connection_lost(message);
        }
    }

    /// Keep `snapshot` for the panel, saying when a run newly waits on a prompt and closing
    /// an open task-run prompt the run no longer waits on.
    pub(super) fn on_task_queue(&mut self, snapshot: TaskQueueSnapshot) {
        let newly_paused = paused_prompts(&snapshot)
            .find(|(run, prompt)| {
                self.task_queue
                    .as_ref()
                    .is_none_or(|known| !waits_on(known, *run, prompt.id()))
            })
            .map(|(run, _)| run);
        if let Some(run) = newly_paused {
            self.set_notice(&format!("task run {run} needs input · answer it in /tasks"));
        }
        let stale = |answer_to: AnswerTo, prompt_id: &str| match answer_to {
            AnswerTo::TaskRun(run) => !waits_on(&snapshot, run, prompt_id),
            AnswerTo::Reply => false,
        };
        let closed_confirmation = self
            .confirmation
            .take_if(|prompt| stale(prompt.answer_to, &prompt.confirm_id));
        let closed_question = self
            .question
            .take_if(|prompt| stale(prompt.answer_to, prompt.question_id()));
        if closed_confirmation.is_some() || closed_question.is_some() {
            self.set_notice("the task run no longer waits on that prompt");
        }
        if let Some(Panel::Tasks(panel)) = self.panel.as_mut() {
            panel.set_queue(snapshot.clone());
            self.send_tasks_requests();
        }
        self.task_queue = Some(snapshot);
    }

    /// Send `answer` for confirmation `confirm_id` of paused run `run`, through the panel
    /// when it is open so its outcome shows there.
    pub(super) fn answer_task_run(
        &mut self,
        run: TaskRunId,
        confirm_id: String,
        answer: ConfirmAnswer,
    ) {
        if let Some(Panel::Tasks(panel)) = self.panel.as_mut() {
            panel.answer_paused(run, confirm_id, answer);
            self.send_tasks_requests();
            return;
        }
        let req = task_confirm(Uuid::new_v4().to_string(), run, confirm_id, answer);
        self.spawn_one_shot(req, WireStream::Status, "task confirm");
    }

    /// Send `answer` to question `question_id` of paused run `run`, as
    /// [`answer_task_run`](Self::answer_task_run) sends a confirmation's.
    pub(super) fn answer_task_run_question(
        &mut self,
        run: TaskRunId,
        question_id: String,
        answer: QuestionAnswer,
    ) {
        if let Some(Panel::Tasks(panel)) = self.panel.as_mut() {
            panel.answer_question(run, question_id, answer);
            self.send_tasks_requests();
            return;
        }
        let req = task_answer(Uuid::new_v4().to_string(), run, question_id, answer);
        self.spawn_one_shot(req, WireStream::Status, "task answer");
    }

    fn send_tasks_requests(&mut self) {
        let Some(Panel::Tasks(panel)) = self.panel.as_mut() else {
            return;
        };
        for request in panel.take_requests() {
            self.spawn_one_shot(request, WireStream::Tasks, "tasks");
        }
    }
}
