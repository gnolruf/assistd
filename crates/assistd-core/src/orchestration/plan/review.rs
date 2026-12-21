//! A step's review: the check a step may carry, as parsed, and running it once the step
//! has reported, with a fresh checker each round and the step's sub-agent revising its
//! answer in between.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::iter;
use std::mem;
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Map, Value, json};
use tracing::{info, warn};

use assistd_config::{AgentSpec, AgentTool};
use assistd_ipc::{Access, AgentId, HostName, LlmEvent, RelayStepPlan, RelayVerdict};
use assistd_tools::{HostReads, TurnContext};

use super::{
    Assignment, Handed, Handoff, PartKind, PartPosition, PlanRun, Reported, StepFailed, StepLinks,
    StepPosition, StepRun, run_as_step, shown_in, starts_once_more, wire_number,
};
use crate::agent::AgentTask;
use crate::agent::kept::SubAgent;
use crate::orchestration::answers::delete_answer_files;
use crate::orchestration::brief::Brief;
use crate::orchestration::call::{handed_sites, quoted_names};
use crate::orchestration::lane::Seat;
use crate::orchestration::report::{
    CHECK_NOTES_TOKENS, RelayReport, ReviewEnd, Reviewed, step_named,
};

/// Opens a checker's task, before the task the answer it checks was given for.
const CHECK_INTRO: &str = "You are checking an answer another sub-agent gave, before it goes \
     back to the agent that set the task. Do not do the task again and do not rewrite the \
     answer. Read the answer, test what it claims against the files and pages you can \
     reach, and find what is wrong, unsupported or missing. The task it was given, which \
     is not yours to do:";

/// Introduces what a step's `review` says to check for, in a checker's task.
const CHECK_FOR: &str = "What to check the answer for:";

/// Tells a checker what to reply, after what it checks for.
const CHECK_REPLY: &str = "Reply with what you found. If the answer meets the check, say so \
     in a sentence or two. If it does not, list each change it needs, the most important \
     first, and make each one specific enough to act on without your sources: name the \
     claim, say what is wrong with it and what you found instead, with the path or URL. Ask \
     only for changes the check calls for. The sub-agent that wrote the answer is sent your \
     reply and revises from it. After your reply you are asked for a verdict, accept or \
     revise.";

/// Tells a checker of a revised answer about the check before its own.
const CHECK_AGAIN: &str = "This answer was revised after an earlier check, whose report is \
     below with it. See first whether the changes that check asked for were made, then \
     check the rest. Do not raise a point the earlier check could have raised and did not, \
     unless the answer is wrong without it.";

/// Introduces the reports a checker is handed in its task.
const CHECK_HANDOFF_INTRO: &str = "The answer to check is the report below under its step's \
     number; after a revision, the report of the check before yours follows it. The whole \
     of an answer, after any working notes, is the file its `artifacts` line names, and the \
     files its sub-agent left are listed under that line:";

/// What names the earlier check's report among those a checker is handed.
const EARLIER_CHECK: &str = "the check before yours";

/// Asks a checker that has reported for its verdict, held to [`verdict_schema`].
const VERDICT_INSTRUCTION: &str = "Give your verdict on the answer you checked, as JSON. \
     \"accept\": the answer meets the check as it stands, or what you found would not change \
     what it tells its reader. \"revise\": your reply names at least one change the answer \
     needs.";

/// Opens the turn that sends a step's sub-agent the report of a check of its answer.
const REVISE_INTRO: &str = "Your answer was checked by another sub-agent before it goes back \
     to the agent that set your task, and the check asks for changes. Its report is below. \
     Go through each point: where it holds, look again at your sources and correct the \
     answer; where it is wrong, keep what you wrote and say why in one line. Then reply \
     with your whole answer again, revised, in the shape the first had: this reply \
     replaces it, and the caller never sees the earlier one. Files in your out directory \
     are handed over again as they are when you finish, so change them there if the answer \
     changes them.";

/// Why a check gave no verdict though its checker reported.
const VERDICT_NOT_GIVEN: &str = "its checker reported, and the request for its verdict failed";

/// Why an answer is not revised when its sub-agent's run cannot take another turn.
const NOT_CONTINUED: &str = "its sub-agent's run stopped early and takes no further turn";

/// Why an answer is not revised when its sub-agent stops at questions for its caller.
const ASKED_INSTEAD: &str = "its sub-agent stopped at the questions above instead";

/// Why an answer is not revised when the check's report cannot be shown to its sub-agent.
const NOTES_NOT_HANDED: &str = "the check's report could not be handed to its sub-agent";

/// What a step's `review` asks for: a kind of sub-agent that checks the step's answer,
/// what for, and in how many rounds at most.
#[derive(Debug)]
pub(in crate::orchestration) struct Review {
    spec: Arc<AgentSpec>,
    check: String,
    /// At least 1.
    rounds: usize,
    /// The web hosts each checker is handed to read; empty unless it reaches the web.
    sites: Vec<HostName>,
}

impl Review {
    /// The `review` in a step's `args`, its checkers handed the step's `sites` when they
    /// reach the web; `None` for a step with none. Refuses an `agent` not among `agents`,
    /// a blank `check`, and `rounds` outside 1 to `max_rounds`.
    pub(in crate::orchestration) fn parse(
        args: &Value,
        agents: &[Arc<AgentSpec>],
        sites: &[HostName],
        max_rounds: usize,
    ) -> Result<Option<Self>, String> {
        let Some(review) = args.get("review").filter(|review| !review.is_null()) else {
            return Ok(None);
        };
        if !review.is_object() {
            return Err(
                "`review` must be an object with `agent`, `check` and, to take fewer \
                 rounds than the most allowed, `rounds`"
                    .into(),
            );
        }
        let named = review.get("agent").and_then(Value::as_str);
        let spec = agents
            .iter()
            .find(|spec| named == Some(spec.name.as_str()))
            .ok_or_else(|| {
                format!(
                    "`review.agent` must be one of {} (got {named:?})",
                    quoted_names(agents, |_| true)
                )
            })?;
        let check = review
            .get("check")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|check| !check.is_empty())
            .ok_or(
                "`review.check` (non-empty string) is required: what the checker checks the \
                 answer for",
            )?;
        let sites = if spec.tools.holds(AgentTool::Web) {
            handed_sites(spec, sites.to_vec())?
        } else {
            Vec::new()
        };
        Ok(Some(Self {
            spec: Arc::clone(spec),
            check: check.to_owned(),
            rounds: parse_rounds(review, max_rounds)?,
            sites,
        }))
    }

    /// The definition each round's checker is started from.
    pub(in crate::orchestration) fn spec(&self) -> &Arc<AgentSpec> {
        &self.spec
    }

    /// What the answer is checked for.
    pub(in crate::orchestration) fn check(&self) -> &str {
        &self.check
    }

    /// The web hosts each checker is handed to read.
    pub(in crate::orchestration) fn sites(&self) -> &[HostName] {
        &self.sites
    }

    /// What a checker is started on: the task the answer was given for, what to check it
    /// for, what to reply, and when the answer was `revised` that an earlier check's
    /// report comes with it.
    fn task_for(&self, answered: &str, revised: bool) -> String {
        let mut task = CHECK_INTRO.to_owned();
        for line in answered.lines() {
            let _ = write!(task, "\n> {line}");
        }
        let _ = write!(task, "\n\n{CHECK_FOR}\n{}\n\n{CHECK_REPLY}", self.check);
        if revised {
            let _ = write!(task, "\n\n{CHECK_AGAIN}");
        }
        task
    }
}

/// A check that reported, with the verdict its checker gave when asked for one.
#[derive(Debug)]
struct Checked {
    run: StepRun,
    verdict: Option<RelayVerdict>,
}

impl AsRef<RelayReport> for Checked {
    fn as_ref(&self) -> &RelayReport {
        self.run.as_ref()
    }
}

impl Reported for Checked {}

/// The reply a verdict request is held to.
#[derive(Deserialize)]
struct VerdictReply {
    verdict: RelayVerdict,
}

/// A step that reported and whose answer is under review: what its checks and its
/// revisions share.
pub(super) struct ReviewedStep<'run> {
    pub(super) plan: &'run PlanRun<'run>,
    pub(super) work: &'run Assignment,
    pub(super) review: &'run Review,
    pub(super) position: StepPosition,
    /// The step's sub-agent, as events name it.
    pub(super) agent: AgentId,
    pub(super) seat: &'run Seat<'run>,
}

impl ReviewedStep<'_> {
    /// `run`, the step's, after its review, its report saying how that ended. Each round
    /// a fresh checker reads the answer, and the step's sub-agent revises it when changes
    /// are asked for, until a check accepts it, the rounds end, or one cannot be finished.
    pub(super) async fn review(&self, mut run: StepRun, touched: &mut Vec<Access>) -> StepRun {
        let mut earlier = None;
        let mut round = 1;
        let end = loop {
            let checked = self.check(round, &run.handoff, earlier.take(), touched);
            let notes = match checked.await {
                Ok(Checked {
                    verdict: Some(RelayVerdict::Accept),
                    ..
                }) => break ReviewEnd::Accepted,
                Ok(Checked {
                    verdict: Some(RelayVerdict::Revise),
                    run: check,
                }) => check.handoff,
                Ok(Checked { verdict: None, .. }) => {
                    break ReviewEnd::NoVerdict(VERDICT_NOT_GIVEN.into());
                }
                Err(failed) => break ReviewEnd::NoVerdict(failed.source.told().into()),
            };
            if round == self.review.rounds {
                break changes_asked(notes, None);
            }
            if let Err(why) = self.revise(&mut run, &notes, touched).await {
                break changes_asked(notes, Some(why));
            }
            earlier = Some(notes);
            round += 1;
        };
        let accepted = matches!(end, ReviewEnd::Accepted);
        info!(target: "assistd::relay", step = self.position.step, rounds = round, accepted, "review ended");
        run.reviewed(Reviewed { rounds: round, end })
    }

    /// Start a fresh checker on `answer` as the check of round `round`, handed the report
    /// of the `earlier` round's check too, and ask it for its verdict once it has
    /// reported. A check the model server failed is started once more.
    async fn check(
        &self,
        round: usize,
        answer: &Arc<Handoff>,
        earlier: Option<Arc<Handoff>>,
        touched: &mut Vec<Access>,
    ) -> Result<Checked, StepFailed> {
        let work = self.check_work(round, earlier.is_some());
        let links = self.check_links(answer, earlier);
        let number = self.announce(&work).await;
        let position = StepPosition {
            part: Some(PartPosition {
                number,
                kind: PartKind::Check { round },
            }),
            ..self.position
        };
        let mut checked = self.check_once(&work, position, &links, touched).await;
        if starts_once_more(&checked) {
            checked = self.check_once(&work, position, &links, touched).await;
        }
        self.plan.count_server_failure(&checked);
        checked
    }

    /// Run a new sub-agent on `work`, a check, as the run at `position`, ask it for its
    /// verdict in the step's seat before the run ends, and tell the turn what it gave.
    async fn check_once(
        &self,
        work: &Assignment,
        position: StepPosition,
        links: &StepLinks,
        touched: &mut Vec<Access>,
    ) -> Result<Checked, StepFailed> {
        let (plan, seat) = (self.plan, self.seat);
        let kind = work.spec.name.as_str();
        run_as_step(position, kind, plan.turn, move |agent| async move {
            let run = plan
                .orchestrator
                .run_subagent(work, links, agent, seat, plan.turn, touched)
                .await?;
            let verdict = match &run.sub_agent {
                Some(checker) => verdict_of(checker, seat, plan.turn).await,
                None => None,
            };
            if let Some(verdict) = verdict {
                let check = wire_number(position.number());
                let given = LlmEvent::RelayCheckVerdict { check, verdict };
                plan.turn.emit(given).await;
            }
            Ok(Checked { run, verdict })
        })
        .await
    }

    /// What the checker of round `round` is started on: the review's check of the step's
    /// task, with the step's inputs when it reads files, and no review of its own.
    fn check_work(&self, round: usize, revised: bool) -> Assignment {
        let review = self.review;
        let inputs = if review.spec.tools.reads_files() {
            self.work.inputs.clone()
        } else {
            Vec::new()
        };
        Assignment {
            brief: Brief::of(
                format!("check, round {round}"),
                review.task_for(&self.work.brief.task, revised),
            ),
            spec: Arc::clone(&review.spec),
            inputs,
            sites: review.sites.clone(),
            item: None,
            review: None,
        }
    }

    /// What a checker is handed: the step's `answer`, then the report of the `earlier`
    /// round's check. Its own report is sure of the room a check's notes are shown in.
    fn check_links(&self, answer: &Arc<Handoff>, earlier: Option<Arc<Handoff>>) -> StepLinks {
        let answer = Handed {
            named: step_named(self.position.step),
            handoff: Arc::clone(answer),
        };
        let earlier = earlier.map(|handoff| Handed {
            named: EARLIER_CHECK.to_owned(),
            handoff,
        });
        let handed: Vec<Handed> = iter::once(answer).chain(earlier).collect();
        let shared = self.plan.orchestrator.handoff_tokens(handed.len());
        StepLinks {
            host_data: handed.iter().any(|handed| handed.handoff.read_host),
            report_tokens: CHECK_NOTES_TOKENS.min(shared),
            handed,
            missing: Vec::new(),
            intro: CHECK_HANDOFF_INTRO,
            asks_caller: false,
        }
    }

    /// Number the check `work` is on from the last step or part announced, tell the turn
    /// that the step's answer is checked by it, and return its number.
    async fn announce(&self, work: &Assignment) -> usize {
        let mut announced = self.plan.announced.lock().await;
        *announced += 1;
        let step = wire_number(self.position.step);
        let check = RelayStepPlan {
            task: self.review.check.clone(),
            ..work.brief.planned(work.spec.name.as_str(), vec![step])
        };
        let planned = LlmEvent::RelayCheckPlanned { step, check };
        self.plan.turn.emit(planned).await;
        *announced
    }

    /// Send the step's sub-agent `notes`, the handoff of a check that asked for changes,
    /// as its next turn, and make `run` what that turn reports. A sub-agent sent what a
    /// checker read of this machine has read it too. Errors with why the answer stays.
    async fn revise(
        &self,
        run: &mut StepRun,
        notes: &Handoff,
        touched: &mut Vec<Access>,
    ) -> Result<(), &'static str> {
        let plan = self.plan;
        let Some(mut sub_agent) = run.sub_agent.take() else {
            return Err(NOT_CONTINUED);
        };
        let shown = match shown_in(&notes.report, Arc::clone(&sub_agent.quarantine)).await {
            Ok(shown) => shown,
            Err(error) => {
                warn!(target: "assistd::relay", %error, "cannot hand a check's report to the sub-agent it checked");
                run.sub_agent = Some(sub_agent);
                return Err(NOTES_NOT_HANDED);
            }
        };
        if notes.read_host {
            sub_agent
                .host_reads
                .get_or_insert_with(HostReads::default)
                .record();
        }
        let notes_tokens = plan.orchestrator.handoff_tokens(1);
        let task = AgentTask::from(format!("{REVISE_INTRO}\n{}", shown.render(notes_tokens)));
        let revised = plan
            .orchestrator
            .report_from(sub_agent, task, self.agent, self.seat, plan.turn, touched)
            .await
            .map_err(|error| error.told())?;
        let asked = revised.handoff.asks();
        let superseded = mem::replace(run, revised);
        delete_answer_files(vec![superseded.handoff.report.saved_as().to_path_buf()]).await;
        if asked {
            return Err(ASKED_INSTEAD);
        }
        Ok(())
    }
}

/// How a review ends when its last check asked for the changes in `notes` and the answer
/// does not have them: no round was left, or it was not revised for the reason `unrevised`
/// gives.
fn changes_asked(notes: Arc<Handoff>, unrevised: Option<&'static str>) -> ReviewEnd {
    ReviewEnd::ChangesAsked {
        notes: Box::new(Arc::unwrap_or_clone(notes).report),
        unrevised: unrevised.map(Cow::Borrowed),
    }
}

/// What `checker`, whose run has reported, makes of the answer it checked: one more
/// request over its history in `seat`, held to [`verdict_schema`]. `None` when the
/// request fails or its reply is no verdict.
async fn verdict_of(
    checker: &SubAgent,
    seat: &Seat<'_>,
    turn: &TurnContext,
) -> Option<RelayVerdict> {
    let history = checker.agent.history();
    let request = || history.complete_with_schema(VERDICT_INSTRUCTION.to_owned(), verdict_schema());
    let reply = match seat.asked(checker, turn, request).await? {
        Ok(reply) => reply,
        Err(error) => {
            warn!(target: "assistd::relay", %error, "a checker's verdict request failed");
            return None;
        }
    };
    serde_json::from_str::<VerdictReply>(&reply)
        .inspect_err(
            |error| warn!(target: "assistd::relay", %error, "a checker's verdict is unreadable"),
        )
        .ok()
        .map(|reply| reply.verdict)
}

/// The JSON schema a verdict request is held to by grammar.
fn verdict_schema() -> Map<String, Value> {
    Map::from_iter([
        ("type".into(), json!("object")),
        ("additionalProperties".into(), json!(false)),
        (
            "properties".into(),
            json!({"verdict": {"type": "string", "enum": ["accept", "revise"]}}),
        ),
        ("required".into(), json!(["verdict"])),
    ])
}

/// The most rounds `review` asks for: its `rounds`, or `max_rounds` when it names none.
/// Refuses a number outside 1 to `max_rounds`.
fn parse_rounds(review: &Value, max_rounds: usize) -> Result<usize, String> {
    let Some(rounds) = review.get("rounds").filter(|rounds| !rounds.is_null()) else {
        return Ok(max_rounds);
    };
    rounds
        .as_u64()
        .and_then(|rounds| usize::try_from(rounds).ok())
        .filter(|rounds| (1..=max_rounds).contains(rounds))
        .ok_or_else(|| {
            format!(
                "`review.rounds` must be a number from 1 to {max_rounds}, the most rounds a \
                 review may take (got {rounds})"
            )
        })
}
