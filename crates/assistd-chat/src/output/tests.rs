use std::time::Duration;

use assistd_config::{ThemeColor, ThemeConfig};
use assistd_ipc::{RelayMap, RelayStepEnd, RelayVerdict, ToolReport};
use ratatui_image::picker::Picker;

use super::*;

fn line_text(line: &Line<'static>) -> String {
    line.spans.iter().map(|s| s.content.as_ref()).collect()
}

fn item_text(it: &OutputItem) -> String {
    match it {
        OutputItem::Banner { model_name } => format!("[banner:{model_name}]"),
        OutputItem::Text(text, _) => text.clone(),
        OutputItem::Prompt(prompt) => format!("> {}", prompt.text),
        OutputItem::Assistant(text) => text.clone(),
        OutputItem::Tool(b) => format!("[tool:{}]", b.command),
        OutputItem::Thinking(t) => format!(
            "[thinking:{}:{}]",
            if t.timing.is_live() { "live" } else { "done" },
            t.text
        ),
        OutputItem::Compaction(c) => format!(
            "[compaction:{}]",
            if c.timing.is_live() { "live" } else { "done" }
        ),
    }
}

fn item_texts(p: &OutputPane) -> Vec<String> {
    p.items.iter().map(item_text).collect()
}

fn rendered_lines(p: &mut OutputPane, w: u16, h: u16) -> Vec<String> {
    let (lines, _) = p.render_view(w, h, &Theme::default());
    lines.iter().map(line_text).collect()
}

fn last_thinking(p: &mut OutputPane) -> &mut ThinkingBlock {
    match p.items.last_mut() {
        Some(OutputItem::Thinking(t)) => t,
        _ => panic!("expected a Thinking item last"),
    }
}

fn push_seq_30(p: &mut OutputPane) {
    let body: String =
        (0..30).map(|i| format!("line {i}\n")).collect::<String>() + "[exit:0 | 1ms]";
    p.push_tool_block("seq 30".into(), body, 0, 1);
}

fn body_rows(rendered: &[String]) -> Vec<&str> {
    rendered
        .iter()
        .map(String::as_str)
        .filter(|l| l.starts_with("▎ line "))
        .collect()
}

fn footer(inner_w: usize, text: &str) -> String {
    format!("▎ {}{text}", " ".repeat(inner_w - text.chars().count()))
}

#[test]
fn streamed_delimiters_restyle_the_open_reply() {
    let mut p = OutputPane::new();
    p.append_assistant("a **b");
    assert_eq!(rendered_lines(&mut p, 40, 5), ["a **b"]);
    p.append_assistant("old** c");
    assert_eq!(rendered_lines(&mut p, 40, 5), ["a bold c"]);
}

#[test]
fn push_user_mid_stream_closes_open_assistant() {
    let mut p = OutputPane::new();
    p.append_assistant("half");
    p.push_user("new question");
    assert_eq!(p.open_assistant, None);
    assert_eq!(item_texts(&p), ["half", "", "> new question", ""]);
}

#[test]
fn tool_block_renders_header_body_and_one_right_aligned_footer() {
    let mut p = OutputPane::new();
    p.push_tool_block("ls /tmp".into(), "a\nb\n[exit:0 | 5ms]".into(), 0, 5);
    assert_eq!(
        rendered_lines(&mut p, 40, 10),
        [
            "▎ $ ls /tmp".to_string(),
            "▎ a".to_string(),
            "▎ b".to_string(),
            footer(38, "[exit:0 | 5ms]"),
            String::new(),
        ]
    );
}

#[test]
fn tool_block_collapsed_when_over_threshold() {
    let mut p = OutputPane::new();
    push_seq_30(&mut p);
    let rendered = rendered_lines(&mut p, 60, 80);
    let expected: Vec<String> = (0..COLLAPSED_HEAD_LINES)
        .map(|i| format!("▎ line {i}"))
        .collect();
    assert_eq!(body_rows(&rendered), expected);
    assert!(
        rendered.contains(&"▎ … (20 more lines, Tab to expand)".to_string()),
        "{rendered:#?}"
    );
}

#[test]
fn collapsed_block_keeps_stderr_lines_visible() {
    let mut body = String::new();
    for i in 0..25 {
        body.push_str(&format!("stdout line {i}\n"));
    }
    body.push_str("[stderr] [grep]\tboom\n");
    body.push_str("[exit:1 | 3ms]");
    let mut p = OutputPane::new();
    p.push_tool_block("grep foo bar".into(), body, 1, 3);
    let rendered = rendered_lines(&mut p, 80, 80);
    assert!(
        rendered.contains(&"▎ [stderr] [grep] boom".to_string()),
        "{rendered:#?}"
    );
    assert!(
        rendered.contains(&"▎ … (15 more lines, Tab to expand)".to_string()),
        "{rendered:#?}"
    );
}

#[test]
fn begin_thinking_prunes_empty_open_assistant() {
    let mut p = OutputPane::new();
    p.begin_assistant();
    p.append_thinking("first thoughts");
    assert_eq!(
        item_texts(&p),
        ["[thinking:live:first thoughts]"],
        "reasoning replaces the empty block a submit opened"
    );
    assert_eq!(p.open_assistant, None);
}

#[test]
fn toggle_last_expandable_prefers_most_recent_item() {
    let mut p = OutputPane::new();
    p.push_tool_block("ls".into(), "a\n[exit:0 | 1ms]".into(), 0, 1);
    p.append_thinking("recent reasoning");
    p.finish_thinking();
    assert!(p.toggle_last_expandable());
    assert!(last_thinking(&mut p).expanded);
    match &p.items[0] {
        OutputItem::Tool(b) => assert!(b.expanded, "tool block must remain expanded"),
        _ => panic!("expected Tool item at index 0"),
    }

    let mut q = OutputPane::new();
    q.append_thinking("earlier reasoning");
    q.finish_thinking();
    q.push_tool_block("ls".into(), "a\n[exit:0 | 1ms]".into(), 0, 1);
    assert!(q.toggle_last_expandable());
    match q.items.last() {
        Some(OutputItem::Tool(b)) => assert!(!b.expanded, "toggle should have collapsed"),
        _ => panic!("expected Tool item last"),
    }
}

/// An image `width` by `height` pixels mentioned as `path`, drawn in cells of 10 by 20.
fn prompt_image(path: &str, width: u32, height: u32) -> PromptImage {
    let image = image::DynamicImage::new_rgb8(width, height);
    PromptImage {
        path: path.to_owned(),
        protocol: Picker::halfblocks().new_resize_protocol(image),
    }
}

fn assert_matches_full_rewrap(p: &mut OutputPane, width: u16) {
    p.sync_wrap(width, &Theme::default());
    let mut full = WrapCache::default();
    full.sync(
        &p.items,
        &p.agent_names,
        width,
        p.verbose,
        &Theme::default(),
    );
    let incremental: Vec<String> = p.wrap.lines.iter().map(line_text).collect();
    let expected: Vec<String> = full.lines.iter().map(line_text).collect();
    assert_eq!(incremental, expected, "width {width}");
    assert_eq!(p.wrap.lines, full.lines, "width {width}");
    assert_eq!(p.wrap.starts, full.starts, "width {width}");
    assert_eq!(p.wrap.thumbnails, full.thumbnails, "width {width}");
}

/// A viewport width and the pane mutation applied before checking it.
type Step = (u16, fn(&mut OutputPane));

#[test]
fn incremental_rewrap_matches_full_rewrap() {
    let mut p = OutputPane::new();
    let steps: &[Step] = &[
        (40, |p| p.push_user("what is in /tmp and why")),
        (40, |p| p.begin_assistant()),
        (40, |p| p.append_thinking("let me look ")),
        (40, |p| {
            p.append_thinking("at the directory\n\nwith ls");
            if let BlockTiming::Live { started_at } = &mut last_thinking(p).timing {
                *started_at -= Duration::from_millis(5500);
            }
        }),
        (40, |p| p.refresh_live_block()),
        (40, |p| assert!(p.toggle_last_expandable())),
        (40, |p| p.append_thinking(" and some more reasoning")),
        (40, |p| p.finish_thinking()),
        (40, push_seq_30),
        (40, |p| p.append_assistant("The directory holds ")),
        (40, |p| {
            p.append_assistant("thirty files that are all quite long");
        }),
        (13, |p| p.append_assistant("\nsecond line")),
        (13, |p| p.append_assistant("\n")),
        (13, |p| assert!(p.toggle_last_expandable())),
        (80, |p| p.append_assistant("third line")),
        (80, |p| {
            p.push_user_with_images(
                "what is @/tmp/cat.png",
                vec![prompt_image("/tmp/cat.png", 4, 4)],
            );
        }),
        (80, |p| p.append_assistant("after the image")),
        (80, |p| p.set_verbose(true)),
        (9, |p| p.append_assistant(" still streaming")),
        (9, |p| p.set_verbose(false)),
        (9, |p| p.finish_assistant()),
        (0, |p| p.push_user("follow-up")),
        (25, |p| p.append_assistant("a reply to be undone")),
        (25, |p| assert_eq!(p.pop_last_user_exchange(), 3)),
        (25, |p| p.append_assistant("fresh reply")),
        (25, |p| p.clear()),
        (25, |p| p.push_info("empty again")),
    ];
    for &(width, step) in steps {
        step(&mut p);
        assert_matches_full_rewrap(&mut p, width);
    }
}

#[test]
fn streaming_delta_rewraps_only_the_open_reply() {
    let mut p = OutputPane::new();
    push_seq_30(&mut p);
    p.append_assistant("hello");
    p.sync_wrap(40, &Theme::default());
    let before_tail = p.wrap.starts[1];
    p.append_assistant(" world");
    assert!(p.wrap.stale.is_empty());
    p.sync_wrap(40, &Theme::default());
    assert_eq!(p.wrap.starts, [0, before_tail]);
    assert_eq!(line_text(&p.wrap.lines[before_tail]), "hello world");
}

const STREAMED_REPLY: &str = "\
Here is the plan, with **bold** text that wraps past the edge of a narrow pane.

1. first step

1. second step

**Then** some code:

```sh
echo one

echo two
```

| name | size |
|------|------|
| a.txt | 12 |

> a quote

## Done

- [x] shipped
";

#[test]
fn streamed_reply_settles_blocks_and_still_matches_a_full_rewrap() {
    let mut p = OutputPane::new();
    p.push_user("go");
    p.begin_assistant();
    assert_matches_full_rewrap(&mut p, 30);
    let mut settled = Vec::new();
    for chunk in STREAMED_REPLY.as_bytes().chunks(5) {
        p.append_assistant(std::str::from_utf8(chunk).unwrap());
        assert_matches_full_rewrap(&mut p, 30);
        settled.extend(p.wrap.streaming.as_ref().map(|reply| reply.settled_bytes));
    }
    let boundaries: Vec<&str> = settled
        .chunk_by(|a, b| a == b)
        .map(|run| STREAMED_REPLY[run[0]..].lines().next().unwrap())
        .collect();
    assert_eq!(
        boundaries,
        [
            "Here is the plan, with **bold** text that wraps past the edge of a narrow pane.",
            "**Then** some code:",
            "```sh",
            "| name | size |",
            "> a quote",
            "## Done",
        ]
    );
    p.finish_assistant();
    assert!(p.wrap.streaming.is_none());
    assert_matches_full_rewrap(&mut p, 30);
}

#[test]
fn scrolling_addresses_lines_past_u16_max() {
    let mut p = OutputPane::new();
    let total = 70_000;
    for i in 0..total {
        p.push_info(&format!("line {i}"));
    }
    let rows = 2 * total;
    let first_visible = |p: &mut OutputPane| {
        let (lines, start) = p.render_view(80, 10, &Theme::default());
        (start, line_text(&lines[0]), lines.len())
    };
    assert_eq!(
        first_visible(&mut p),
        (rows - 10, format!("line {}", total - 5), 10)
    );
    p.scroll_lines_up(2);
    assert_eq!(
        first_visible(&mut p),
        (rows - 12, format!("line {}", total - 6), 10)
    );
    p.scroll_offset = rows - 10 - 132_000;
    assert_eq!(first_visible(&mut p), (132_000, "line 66000".into(), 10));
    p.scroll_offset = usize::MAX;
    assert_eq!(first_visible(&mut p), (0, "line 0".into(), 10));
    assert_eq!(p.scroll_offset(), rows - 10);
}

#[test]
fn running_tool_block_shows_its_command_until_the_result_fills_it() {
    let mut p = OutputPane::new();
    p.begin_tool_block("ls /tmp".into());
    assert_eq!(
        rendered_lines(&mut p, 40, 10),
        ["▎ $ ls /tmp", "▎ running… (0s)", ""]
    );
    assert_eq!(p.live_block_seconds(), Some(0));

    p.finish_tool_block("a\nb\n[exit:0 | 5ms]".into(), 0, 5);
    assert_eq!(
        rendered_lines(&mut p, 40, 10),
        [
            "▎ $ ls /tmp".to_string(),
            "▎ a".to_string(),
            "▎ b".to_string(),
            footer(38, "[exit:0 | 5ms]"),
            String::new(),
        ]
    );
    assert_eq!(p.live_block_seconds(), None);
}

#[test]
fn abandoned_tool_block_ends_as_a_failure() {
    let mut p = OutputPane::new();
    p.abandon_running_tool();
    assert!(p.items.is_empty());

    p.begin_tool_block("sleep 60".into());
    p.abandon_running_tool();
    let lines = rendered_lines(&mut p, 40, 10);
    assert_eq!(lines[1], "▎ [stderr] no result received");
    assert_eq!(lines[2], footer(38, "[exit:-1 | 0ms]"));
}

#[test]
fn a_new_theme_restyles_rows_already_wrapped() {
    let mut p = OutputPane::new();
    p.push_error("boom");
    let error_color = |p: &mut OutputPane, theme: &Theme| {
        let (lines, _) = p.render_view(80, 10, theme);
        lines
            .iter()
            .flat_map(|line| &line.spans)
            .find(|span| span.content == "!! boom")
            .and_then(|span| span.style.fg)
    };
    let default = Theme::default();
    assert_eq!(error_color(&mut p, &default), Some(default.error));
    let config = ThemeConfig {
        error: ThemeColor::Magenta,
        ..ThemeConfig::default()
    };
    assert_eq!(
        error_color(&mut p, &Theme::new(&config)),
        Some(Color::Magenta)
    );
}

#[test]
fn tool_output_keeps_tab_stops_and_breaks_lines_at_carriage_returns() {
    let mut p = OutputPane::new();
    let output = "all:\n\tcc a.c\nab\tc\n10%\r50%\r\ndone\r\n[exit:0 | 1ms]";
    p.push_tool_block("cat\tMakefile".into(), output.into(), 0, 1);
    let rendered = rendered_lines(&mut p, 40, 20);
    assert_eq!(
        rendered[..7],
        [
            "▎ $ cat     Makefile",
            "▎ all:",
            "▎         cc a.c",
            "▎ ab      c",
            "▎ 10%",
            "▎ 50%",
            "▎ done",
        ]
    );
}

#[test]
fn streamed_text_expands_tabs_and_joins_a_crlf_split_across_deltas() {
    let mut p = OutputPane::new();
    p.append_assistant("```\nif x {\r");
    p.append_assistant("\n\treturn\tx\r}\n```");
    assert_eq!(
        rendered_lines(&mut p, 40, 5),
        ["if x {", "    return  x", "}"]
    );

    let mut p = OutputPane::new();
    p.set_verbose(true);
    p.append_thinking("a\r");
    p.append_thinking("\n漢\tb");
    p.finish_thinking();
    assert_eq!(rendered_lines(&mut p, 40, 5)[1..3], ["▎ a", "▎ 漢      b"]);
}

fn run_call(command: &str) -> EventBody {
    EventBody::ToolCall {
        name: "run".into(),
        args: serde_json::json!({ "command": command }),
    }
}

fn run_result() -> EventBody {
    EventBody::ToolResult {
        name: "run".into(),
        result: ToolReport {
            output: "out".into(),
            ..ToolReport::default()
        },
    }
}

#[test]
fn a_running_sub_agent_shows_its_four_latest_turns_and_a_discard_drops_the_step_in_flight() {
    let sub_agent = AgentId(7);
    let mut p = OutputPane::new();
    p.apply_agent_event(EventBody::ToolCall {
        name: "relay".into(),
        args: serde_json::json!({ "task": "find it" }),
    });
    p.apply_agent_event(EventBody::RelayPlanned {
        steps: vec![RelayStepPlan {
            description: "find it".into(),
            task: "find it".into(),
            agent: "file_review".into(),
            after: Vec::new(),
            map: None,
        }],
    });
    p.apply_agent_event(EventBody::RelayStepStarted { step: 1, sub_agent });
    let streamed = [
        run_call("ls"),
        run_result(),
        run_call("wc -l a.txt"),
        run_result(),
        EventBody::ReasoningDelta {
            text: "look first".into(),
        },
        EventBody::Delta {
            text: "The cau".into(),
        },
        EventBody::StepDiscarded,
        EventBody::Delta {
            text: "Two files so far.\nMore soon.".into(),
        },
        run_call("head a.txt"),
        run_result(),
        run_call("grep -n cause a.txt"),
        run_result(),
        run_call("tail a.txt"),
    ];
    for body in streamed {
        p.apply_sub_agent_event(&[sub_agent], body);
    }
    p.apply_sub_agent_event(
        &[AgentId(8)],
        EventBody::Delta {
            text: "from nobody".into(),
        },
    );

    assert_eq!(p.items.len(), 1, "{:?}", item_texts(&p));
    assert_eq!(
        rendered_lines(&mut p, 60, 10),
        [
            "> file_review · find it · 5 tool uses · 0s",
            "  Two files so far.",
            "  $ head a.txt",
            "  $ grep -n cause a.txt",
            "  $ tail a.txt …",
            "",
        ]
    );
}

#[test]
fn a_step_is_numbered_when_it_waits_on_another_or_is_waited_on() {
    let step = |description: &str, after: &[u32]| RelayStepPlan {
        description: description.into(),
        task: description.into(),
        agent: "file_review".into(),
        after: after.to_vec(),
        map: None,
    };
    let mut p = OutputPane::new();
    p.apply_agent_event(EventBody::ToolCall {
        name: "relay".into(),
        args: serde_json::json!({ "steps": [] }),
    });
    p.apply_agent_event(EventBody::RelayPlanned {
        steps: vec![
            step("prices", &[]),
            step("reviews", &[]),
            step("compare", &[1, 2]),
            step("write up", &[3]),
            step("notes", &[]),
        ],
    });

    assert_eq!(
        rendered_lines(&mut p, 60, 10),
        [
            "1. file_review · prices",
            "2. file_review · reviews · after none",
            "3. file_review · compare · after 1, 2",
            "4. file_review · write up",
            ">  file_review · notes",
            "",
        ]
    );
}

fn relay_call_planning(steps: &[(&str, &str, &[u32])]) -> [EventBody; 2] {
    let steps = steps
        .iter()
        .map(|(agent, description, after)| RelayStepPlan {
            description: (*description).into(),
            task: (*description).into(),
            agent: (*agent).into(),
            after: after.to_vec(),
            map: None,
        })
        .collect();
    [
        EventBody::ToolCall {
            name: "relay".into(),
            args: serde_json::json!({ "steps": [] }),
        },
        EventBody::RelayPlanned { steps },
    ]
}

fn answered(step: u32, answer_file: &str, duration_ms: u64) -> EventBody {
    EventBody::RelayStepEnded {
        step,
        end: RelayStepEnd::Answered {
            answer_file: answer_file.into(),
            reused: false,
        },
        duration_ms,
    }
}

/// A relay whose one sub-agent lists a directory and then relays two steps of its own,
/// numbering its sub-agents as it is numbered itself: the first has answered and the
/// second is on its first call.
fn pane_with_a_sub_agent_relaying() -> OutputPane {
    let lead = [AgentId(1)];
    let (first, second) = ([AgentId(1), AgentId(1)], [AgentId(1), AgentId(2)]);
    let mut p = OutputPane::new();
    for body in relay_call_planning(&[("lead", "review the crate", &[])]) {
        p.apply_agent_event(body);
    }
    p.apply_agent_event(EventBody::RelayStepStarted {
        step: 1,
        sub_agent: AgentId(1),
    });
    let [own_relay, own_plan] = relay_call_planning(&[
        ("file_review", "module a", &[]),
        ("file_review", "module b", &[1]),
    ]);
    let started = |step, sub_agent| EventBody::RelayStepStarted { step, sub_agent };
    let said = |text: &str| EventBody::Delta { text: text.into() };
    let streamed: [(&[AgentId], EventBody); 11] = [
        (&lead, run_call("ls")),
        (&lead, run_result()),
        (&lead, own_relay),
        (&lead, own_plan),
        (&lead, started(1, AgentId(1))),
        (&first, run_call("cat a.rs")),
        (&first, run_result()),
        (&first, said("Module a is fine.")),
        (&lead, answered(1, "/data/relay-a.txt", 20_000)),
        (&lead, started(2, AgentId(2))),
        (&second, run_call("cat b.rs")),
    ];
    for (path, body) in streamed {
        p.apply_sub_agent_event(path, body);
    }
    p
}

#[test]
fn a_sub_agents_own_relay_is_drawn_as_its_sub_agents_indented_under_its_line() {
    let mut p = pane_with_a_sub_agent_relaying();
    assert_eq!(p.items.len(), 1, "{:?}", item_texts(&p));
    assert_eq!(
        rendered_lines(&mut p, 60, 10),
        [
            "> lead · review the crate · 2 tool uses · 0s",
            "  $ ls",
            "  1. file_review · module a",
            "     Done (1 tool use · 20s)",
            "  2. file_review · module b · 1 tool use · 0s",
            "     $ cat b.rs …",
            "",
        ]
    );

    let (outer, second) = (AgentId(1), AgentId(2));
    p.apply_sub_agent_event(&[outer, second], run_result());
    let ending = [
        answered(2, "/data/relay-b.txt", 5_000),
        run_result(),
        EventBody::Delta {
            text: "Both are fine.".into(),
        },
    ];
    for body in ending {
        p.apply_sub_agent_event(&[outer], body);
    }
    p.apply_agent_event(answered(1, "/data/relay-1.txt", 30_000));
    p.apply_agent_event(run_result());
    assert_eq!(
        rendered_lines(&mut p, 60, 10),
        [
            "> lead · review the crate",
            "  Done (2 tool uses · 30s)",
            ""
        ]
    );

    p.set_verbose(true);
    assert_eq!(
        rendered_lines(&mut p, 60, 20),
        [
            "> lead · review the crate",
            "  $ ls",
            "  1. file_review · module a",
            "     $ cat a.rs",
            "     Module a is fine.",
            "     Done (1 tool use · 20s)",
            "     report saved to /data/relay-a.txt",
            "  2. file_review · module b",
            "     $ cat b.rs",
            "     Done (1 tool use · 5s)",
            "     report saved to /data/relay-b.txt",
            "  Both are fine.",
            "  Done (2 tool uses · 30s)",
            "  report saved to /data/relay-1.txt",
            "",
        ]
    );
}

#[test]
fn a_reviewed_step_lists_its_checks_while_it_runs_and_says_how_its_review_ended() {
    let planned = |description: &str, after: &[u32]| RelayStepPlan {
        description: description.into(),
        task: description.into(),
        agent: "file_review".into(),
        after: after.to_vec(),
        map: None,
    };
    let started = |step, agent| EventBody::RelayStepStarted {
        step,
        sub_agent: AgentId(agent),
    };
    let checked = |round: u32| EventBody::RelayCheckPlanned {
        step: 1,
        check: planned(&format!("check, round {round}"), &[1]),
    };
    let verdict = |check, verdict| EventBody::RelayCheckVerdict { check, verdict };
    let mut p = OutputPane::new();
    p.apply_agent_event(EventBody::ToolCall {
        name: "relay".into(),
        args: serde_json::json!({ "task": "find it" }),
    });
    p.apply_agent_event(EventBody::RelayPlanned {
        steps: vec![planned("find it", &[])],
    });
    p.apply_agent_event(started(1, 1));
    p.apply_agent_event(checked(1));
    p.apply_agent_event(started(2, 2));
    p.apply_sub_agent_event(&[AgentId(2)], run_call("cat cache.rs"));
    assert_eq!(
        rendered_lines(&mut p, 70, 10),
        [
            "> file_review · find it · checking, round 1 · 0 tool uses · 0s",
            "  > file_review · check, round 1 · 1 tool use · 0s",
            "    $ cat cache.rs …",
            "",
        ]
    );

    p.apply_sub_agent_event(&[AgentId(2)], run_result());
    p.apply_agent_event(verdict(2, RelayVerdict::Revise));
    p.apply_agent_event(answered(2, "/data/relay-check.txt", 4_000));
    p.apply_sub_agent_event(&[AgentId(1)], run_call("cat cache.rs"));
    assert_eq!(
        rendered_lines(&mut p, 70, 10),
        [
            "> file_review · find it · revising, round 1 · 1 tool use · 0s",
            "  $ cat cache.rs …",
            "  > file_review · check, round 1 · Revise (1 tool use · 4s)",
            "",
        ]
    );

    p.apply_sub_agent_event(&[AgentId(1)], run_result());
    p.apply_agent_event(checked(2));
    p.apply_agent_event(started(3, 3));
    p.apply_agent_event(verdict(3, RelayVerdict::Accept));
    p.apply_agent_event(answered(3, "/data/relay-check.txt", 2_000));
    p.apply_agent_event(answered(1, "/data/relay-1.txt", 30_000));
    p.apply_agent_event(run_result());
    assert_eq!(
        rendered_lines(&mut p, 70, 10),
        [
            "> file_review · find it · accepted after 2 rounds",
            "  Done (1 tool use · 30s)",
            "",
        ]
    );
}

#[test]
fn a_map_step_counts_its_items_over_a_list_of_its_runs_and_opens_to_their_turns() {
    let part = |description: &str, after: &[u32]| RelayStepPlan {
        description: description.into(),
        task: description.into(),
        agent: "file_review".into(),
        after: after.to_vec(),
        map: None,
    };
    let map = RelayStepPlan {
        map: Some(RelayMap {
            over: "~/book/*.md".into(),
            join: "merge the summaries".into(),
        }),
        ..part("sum up", &[])
    };
    let started = |step, agent| EventBody::RelayStepStarted {
        step,
        sub_agent: AgentId(agent),
    };
    let mut p = OutputPane::new();
    p.apply_agent_event(EventBody::ToolCall {
        name: "relay".into(),
        args: serde_json::json!({ "task": "sum up" }),
    });
    p.apply_agent_event(EventBody::RelayPlanned { steps: vec![map] });
    assert_eq!(
        rendered_lines(&mut p, 60, 10),
        ["> file_review · sum up · over ~/book/*.md", ""]
    );

    p.apply_agent_event(EventBody::RelayMapExpanded {
        step: 1,
        parts: vec![
            part("~/book/one.md", &[]),
            part("~/book/two.md", &[]),
            part("~/book/three.md", &[]),
            part("Join 2 reports", &[2, 3]),
            part("Join 2 reports", &[5, 4]),
        ],
    });
    p.apply_agent_event(started(2, 1));
    p.apply_agent_event(answered(2, "/data/relay-one.txt", 9_000));
    p.apply_agent_event(started(3, 2));
    p.apply_sub_agent_event(&[AgentId(2)], run_call("cat two.md"));
    assert_eq!(
        rendered_lines(&mut p, 60, 10),
        [
            "> file_review · sum up · 1 of 3 · 0s",
            "  1. file_review · ~/book/one.md · Done (0 tool uses · 9s)",
            "  2. file_review · ~/book/two.md · 1 tool use · 0s",
            "     $ cat two.md …",
            "  3. file_review · ~/book/three.md",
            "  4. file_review · Join 2 reports",
            "  5. file_review · Join 2 reports",
            "",
        ]
    );

    p.apply_sub_agent_event(&[AgentId(2)], run_result());
    p.apply_agent_event(answered(3, "/data/relay-two.txt", 9_000));
    p.apply_agent_event(started(4, 3));
    p.apply_agent_event(answered(4, "/data/relay-three.txt", 9_000));
    p.apply_agent_event(started(5, 4));
    assert_eq!(
        rendered_lines(&mut p, 60, 10),
        [
            "> file_review · sum up · 3 of 3 · joining · 0s",
            "  1. file_review · ~/book/one.md · Done (0 tool uses · 9s)",
            "  2. file_review · ~/book/two.md · Done (1 tool use · 9s)",
            "  3. file_review · ~/book/three.md · Done (0 tool uses · 9s)",
            "  4. file_review · Join 2 reports · 0 tool uses · 0s",
            "  5. file_review · Join 2 reports",
            "",
        ]
    );

    p.apply_agent_event(answered(5, "/data/relay-join.txt", 9_000));
    p.apply_agent_event(started(6, 5));
    p.apply_agent_event(answered(6, "/data/relay-last.txt", 9_000));
    p.apply_agent_event(answered(1, "/data/relay-last.txt", 50_000));
    p.apply_agent_event(run_result());
    assert_eq!(
        rendered_lines(&mut p, 60, 10),
        ["> file_review · sum up · 3 of 3", "  Done (50s)", ""]
    );

    p.set_verbose(true);
    assert_eq!(
        rendered_lines(&mut p, 60, 30),
        [
            "> file_review · sum up · 3 of 3",
            "  1. file_review · ~/book/one.md",
            "     Done (0 tool uses · 9s)",
            "     report saved to /data/relay-one.txt",
            "  2. file_review · ~/book/two.md",
            "     $ cat two.md",
            "     Done (1 tool use · 9s)",
            "     report saved to /data/relay-two.txt",
            "  3. file_review · ~/book/three.md",
            "     Done (0 tool uses · 9s)",
            "     report saved to /data/relay-three.txt",
            "  4. file_review · Join 2 reports",
            "     Done (0 tool uses · 9s)",
            "     report saved to /data/relay-join.txt",
            "  5. file_review · Join 2 reports",
            "     Done (0 tool uses · 9s)",
            "     report saved to /data/relay-last.txt",
            "  Done (50s)",
            "  report saved to /data/relay-last.txt",
            "",
        ]
    );
}

#[test]
fn a_long_map_lists_fifteen_rows_around_the_run_it_has_reached() {
    let part = |description: String, after: Vec<u32>| RelayStepPlan {
        task: description.clone(),
        description,
        agent: "file_review".into(),
        after,
        map: None,
    };
    let map = RelayStepPlan {
        map: Some(RelayMap {
            over: "~/book/*.md".into(),
            join: "merge the summaries".into(),
        }),
        ..part("sum up".into(), Vec::new())
    };
    let mut parts: Vec<RelayStepPlan> = (1..=20)
        .map(|chapter| part(format!("ch{chapter}.md"), Vec::new()))
        .collect();
    parts.push(part("Join 20 reports".into(), (2..=21).collect()));
    let mut p = OutputPane::new();
    p.apply_agent_event(EventBody::ToolCall {
        name: "relay".into(),
        args: serde_json::json!({ "task": "sum up" }),
    });
    p.apply_agent_event(EventBody::RelayPlanned { steps: vec![map] });
    p.apply_agent_event(EventBody::RelayMapExpanded { step: 1, parts });
    let run_part = |p: &mut OutputPane, place: u32| {
        p.apply_agent_event(EventBody::RelayStepStarted {
            step: place + 1,
            sub_agent: AgentId(place),
        });
        let listed = rendered_lines(p, 70, 30);
        p.apply_agent_event(answered(place + 1, "/data/relay.txt", 9_000));
        listed
    };

    let at_first = run_part(&mut p, 1);
    assert_eq!(at_first.len(), 17);
    assert_eq!(at_first[1], "  1.  file_review · ch1.md · 0 tool uses · 0s");
    assert_eq!(at_first[14], "  14. file_review · ch14.md");
    assert_eq!(at_first[15], "  … 7 later");

    for place in 2..=8 {
        run_part(&mut p, place);
    }
    let at_ninth = run_part(&mut p, 9);
    assert_eq!(at_ninth.len(), 17);
    assert_eq!(at_ninth[1], "  … 4 earlier");
    assert_eq!(
        at_ninth[2],
        "  5.  file_review · ch5.md · Done (0 tool uses · 9s)"
    );
    assert_eq!(at_ninth[6], "  9.  file_review · ch9.md · 0 tool uses · 0s");
    assert_eq!(at_ninth[14], "  17. file_review · ch17.md");
    assert_eq!(at_ninth[15], "  … 4 later");

    for place in 10..=20 {
        run_part(&mut p, place);
    }
    let at_join = run_part(&mut p, 21);
    assert_eq!(at_join.len(), 17);
    assert_eq!(at_join[1], "  … 7 earlier");
    assert_eq!(
        at_join[15],
        "  21. file_review · Join 20 reports · 0 tool uses · 0s"
    );
}

fn stored(role: Role, content: &str, command: Option<&str>) -> EventBody {
    EventBody::HistoryEntry {
        seq: 0,
        role,
        content: content.into(),
        reasoning: String::new(),
        reasoning_ms: None,
        tool_name: command.map(|_| "run".into()),
        tool_args: command.map(|command| serde_json::json!({ "command": command })),
        exit_code: command.map(|_| 0),
        duration_ms: command.map(|_| 12),
        compaction_ms: None,
        turn_stats: None,
    }
}

#[test]
fn a_step_started_again_shows_its_new_sub_agent_alone_and_one_never_started_shows_why() {
    let mut p = OutputPane::new();
    let plan = [
        ("file_review", "find it", &[][..]),
        ("file_review", "fix it", &[1]),
    ];
    for body in relay_call_planning(&plan) {
        p.apply_agent_event(body);
    }
    let started = |sub_agent| EventBody::RelayStepStarted { step: 1, sub_agent };
    let failed = |step, message: &str, duration_ms| EventBody::RelayStepEnded {
        step,
        end: RelayStepEnd::Failed {
            message: message.into(),
        },
        duration_ms,
    };

    p.apply_agent_event(started(AgentId(1)));
    p.apply_sub_agent_event(&[AgentId(1)], run_call("ls"));
    p.apply_sub_agent_event(&[AgentId(1)], run_result());
    p.apply_agent_event(failed(1, "the server went away", 1_000));
    p.apply_agent_event(started(AgentId(2)));
    p.apply_agent_event(failed(1, "the server is still away", 2_000));
    p.apply_agent_event(failed(2, "not started: step 1 gave no report", 0));

    assert_eq!(
        rendered_lines(&mut p, 70, 10),
        [
            "1. file_review · find it",
            "   Failed: the server is still away (0 tool uses · 2s)",
            "2. file_review · fix it",
            "   Failed: not started: step 1 gave no report (0 tool uses · 0s)",
            "",
        ]
    );
}

#[test]
fn a_finished_sub_agent_shows_how_it_ended_and_its_turns_only_when_expanded() {
    let mut p = OutputPane::new();
    p.push_history_entry(stored(Role::Tool, "the whole report", Some("relay it")));
    let planned = |description: &str| RelayStepPlan {
        description: description.into(),
        task: description.into(),
        agent: "file_review".into(),
        after: Vec::new(),
        map: None,
    };
    p.apply_agent_event(EventBody::RelayPlanned {
        steps: vec![planned("find it"), planned("count it")],
    });
    for (step, sub_agent) in [(1, AgentId(1)), (2, AgentId(2))] {
        p.apply_agent_event(EventBody::RelayStepStarted { step, sub_agent });
    }
    let history = [
        stored(Role::Assistant, "Looking.", None),
        stored(Role::Tool, "a.txt", Some("ls")),
        stored(Role::Assistant, "Found it.", None),
    ];
    for entry in history {
        p.apply_sub_agent_event(&[AgentId(1)], entry);
    }
    p.apply_agent_event(EventBody::RelayStepEnded {
        step: 1,
        end: RelayStepEnd::Answered {
            answer_file: "/data/relay-1.txt".into(),
            reused: false,
        },
        duration_ms: 41_000,
    });
    p.apply_agent_event(EventBody::RelayStepEnded {
        step: 2,
        end: RelayStepEnd::Failed {
            message: "the model stopped".into(),
        },
        duration_ms: 2_000,
    });

    assert_eq!(p.items.len(), 1, "{:?}", item_texts(&p));
    assert_eq!(
        rendered_lines(&mut p, 60, 10),
        [
            "> file_review · find it",
            "  Done (1 tool use · 41s)",
            "> file_review · count it",
            "  Failed: the model stopped (0 tool uses · 2s)",
            "",
        ]
    );
    p.set_verbose(true);
    assert_eq!(
        rendered_lines(&mut p, 60, 10)[..6],
        [
            "> file_review · find it",
            "  Looking.",
            "  $ ls",
            "  Found it.",
            "  Done (1 tool use · 41s)",
            "  report saved to /data/relay-1.txt",
        ]
    );
}

#[test]
fn a_prompt_is_drawn_under_its_images_side_by_side_and_a_chip_for_each_mention() {
    let theme = Theme::default();
    let mut p = OutputPane::new();
    p.push_info("above");
    p.push_user_with_images(
        "@rust_review compare @/pics/wide.png with @/pics/tall.png and @/pics/dot.png using \
         @\"/my notes/a b.md\" not @bob, then @/pics/wide.png again",
        vec![
            prompt_image("/pics/wide.png", 400, 40),
            prompt_image("/pics/tall.png", 100, 400),
            prompt_image("/pics/dot.png", 4, 4),
        ],
    );
    p.set_agent_names(vec!["rust_review".into()]);

    let slots = |p: &mut OutputPane, width| -> Vec<(usize, u16, u16, u16)> {
        p.thumbnail_layout(width, &theme)
            .iter()
            .map(|slot| (slot.row, slot.column, slot.size.width, slot.size.height))
            .collect()
    };
    assert_eq!(
        slots(&mut p, 80),
        [(7, 0, 32, 2), (2, 37, 4, 7), (8, 50, 1, 1)]
    );
    assert_eq!(
        slots(&mut p, 40),
        [(2, 0, 32, 2), (5, 3, 4, 7), (11, 16, 1, 1)]
    );

    let (lines, _) = p.render_view(80, u16::MAX, &theme);
    let rows: Vec<String> = lines
        .iter()
        .map(|line| line_text(line).replace('\u{a0}', "_"))
        .collect();
    assert!(rows[2..9].iter().all(String::is_empty));
    assert_eq!(
        rows[9..],
        [
            "           [wide.png]             [tall.png]  [dot.png]  [@rust_review]",
            "[a_b.md]",
            "> @rust_review compare wide.png with tall.png and dot.png using a_b.md not @bob,",
            "  then wide.png again                                                           ",
            ""
        ]
    );
    let spans: Vec<&Span<'_>> = lines[9..].iter().flat_map(|line| &line.spans).collect();
    let labels: Vec<&str> = spans
        .iter()
        .filter(|span| span.style.add_modifier.contains(Modifier::BOLD))
        .filter(|span| span.style.bg == Some(theme.user_message))
        .map(|span| span.content.as_ref())
        .collect();
    assert_eq!(
        labels,
        [
            "@rust_review",
            "wide.png",
            "tall.png",
            "dot.png",
            "a\u{a0}b.md",
            "wide.png"
        ]
    );
}
