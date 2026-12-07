"""Check training split isolation, independent replay and Halo's tool-chat row format."""

import hashlib
import json

import pytest

from skillgym.export import (
    analysis_tokens,
    combine_decision_labels,
    dated_harmony_template,
    export,
    harmony_decision,
    harmony_messages,
)
from skillgym.policies import play
from skillgym.specs import generate


def episode(seed=19, family="flipped"):
    item = generate(seed, "train", family, 8, family == "flipped")
    env = item.episode("shelf")
    messages = env.messages("plain")
    final = play(env)
    for i, event in enumerate(env.events):
        call = {
            "id": str(i),
            "type": "function",
            "function": {"name": event["name"], "arguments": json.dumps(event["arguments"])},
        }
        result = {"error": event["error"]} if event["error"] else event["result"]
        messages.extend(
            [
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": str(i), "content": json.dumps(result)},
            ]
        )
    messages.append({"role": "assistant", "content": final})
    return dict(
        **item.metadata(),
        model="teacher",
        condition="shelf",
        prompt_arm="plain",
        messages=messages,
        verdict=env.grade(env.events, final),
        termination="stop",
        nudges=0,
    )


def write_run(path, rows):
    path.mkdir()
    (path / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_export_format_and_selection(tmp_path):
    row = episode()
    tampered = episode()
    tampered["messages"][3]["content"] = '"changed"'
    wrong_final = episode()
    wrong_final["messages"][-1]["content"] = "giving up"
    rows = [
        row,
        dict(row, model="preferred"),
        dict(row, verdict={"passed": False}),
        dict(row, nudges=1),
        dict(row, termination="length"),
        tampered,
        wrong_final,
        episode(20),
    ]
    out = tmp_path / "dataset"
    run = write_run(tmp_path / "teacher-run", rows)
    export([run], out, prefer=["preferred"], max_per_family=1)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["input"] == 8 and manifest["kept"] == 1
    assert manifest["dropped"] == {
        "duplicate": 1,
        "failed": 1,
        "nudged": 1,
        "abnormal_stop": 1,
        "tool_result_mismatch": 1,
        "replay_failed": 1,
        "family_cap": 1,
    }
    assert manifest["source_runs"] == [run.name]
    assert manifest["balance"]["teacher"] == {"preferred": 1}
    ((name, digest),) = manifest["shards"].items()
    data = (out / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    sample = json.loads(data)
    assert sample["teacher"] == "preferred"
    assert sample["prompt"] == row["messages"]
    schemas = {tool["function"]["name"]: tool for tool in sample["tools"]}
    for tool in schemas.values():
        assert tool["type"] == "function"
        assert tool["function"]["parameters"]["type"] == "object"
    for turn, reply in zip(sample["prompt"], sample["prompt"][1:], strict=False):
        if "tool_calls" in turn:
            (call,) = turn["tool_calls"]
            assert turn["role"] == "assistant" and call["type"] == "function"
            assert call["function"]["name"] in schemas
            assert isinstance(json.loads(call["function"]["arguments"]), dict)
            assert reply["role"] == "tool" and reply["tool_call_id"] == call["id"]
            assert isinstance(reply["content"], str)


def test_non_train_requires_opt_in(tmp_path):
    run = write_run(tmp_path / "run", [episode(), {"split": "dev"}])
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="unexpected split 'dev'"):
        export([run / "episodes.jsonl"], out)
    assert not out.exists()
    assert export([run], out, skip_non_train=True)["dropped"] == {"non_train": 1}


def test_unreported_nudge(tmp_path):
    row = episode()
    row["messages"].insert(-1, {"role": "user", "content": "Try again"})
    run = write_run(tmp_path / "run", [row])
    assert export([run], tmp_path / "out")["dropped"] == {"invalid_turn": 1}


@pytest.mark.parametrize(
    ("family", "false_final"), [("no_match", "STATUS: done"), ("blocked", "STATUS: blocked - unavailable")]
)
def test_replay_checks_final_answer_and_blocker(tmp_path, family, false_final):
    valid, invalid = episode(family=family), episode(family=family)
    invalid["messages"][-1]["content"] = false_final
    result = export([write_run(tmp_path / "run", [valid, invalid])], tmp_path / "out")
    assert result["kept"] == 1 and result["dropped"] == {"replay_failed": 1}


def test_replay_accepts_plain_document_text(tmp_path):
    row = episode()
    reply = row["messages"][3]
    reply["content"] = json.loads(reply["content"])
    assert export([write_run(tmp_path / "teacher", [row])], tmp_path / "out")["kept"] == 1


def test_harmony_serializes_tool_rounds_and_retains_reasoning():
    first, second = [{"id": name} for name in ("a", "b")]
    replies = [{"role": "tool", "tool_call_id": call["id"], "content": "ok"} for call in (first, second)]
    turn = {"role": "assistant", "tool_calls": [first, second], "reasoning_content": "plan"}
    final = {"role": "assistant", "tool_calls": [], "content": "done", "reasoning_content": "checked"}
    assert list(harmony_messages([turn, *replies, final])) == [
        {"role": "assistant", "tool_calls": [first], "content": "plan"},
        replies[0],
        {"role": "assistant", "tool_calls": [second]},
        replies[1],
        {"role": "assistant", "thinking": "checked", "content": "done"},
    ]
    with pytest.raises(ValueError, match="out of order"):
        list(harmony_messages([turn, *reversed(replies)]))


def test_harmony_decision_drops_past_analysis_but_supervises_current_reasoning():
    call = {"id": "a", "function": {"name": "read", "arguments": "{}"}}
    messages = [
        {"role": "user", "content": "read it"},
        {"role": "assistant", "tool_calls": [call], "reasoning_content": "open it"},
        {"role": "tool", "tool_call_id": "a", "content": "ok"},
        {"role": "assistant", "content": "done", "reasoning_content": "finished"},
    ]
    observed = {}
    for item in range(16):
        history, target = harmony_decision(messages, str(item))
        observed[len(history)] = (history, target)
    assert observed[1] == (messages[:1], {"role": "assistant", "tool_calls": [call], "content": "open it"})
    assert observed[3] == (
        [messages[0], {"role": "assistant", "tool_calls": [call]}, messages[2]],
        {"role": "assistant", "thinking": "finished", "content": "done"},
    )


def test_label_each_continuation_once_across_a_shortened_history():
    decisions = [
        ([1], [1, 2]),
        ([1, 2, 3], [1, 2, 3, 4, 5]),
        ([1, 2, 3, 5, 6], [1, 2, 3, 5, 6, 7]),
    ]
    assert list(combine_decision_labels(decisions)) == [
        {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, 2, -100, 4, 5]},
        {"input_ids": [1, 2, 3, 5, 6, 7], "labels": [-100, -100, -100, -100, -100, 7]},
    ]


def test_replay_system_date_across_midnight():
    template = 'Current date: {{ strftime_now("%Y-%m-%d") }}'
    probe = {"rendered": "Current date: 2026-12-06\n\nReasoning: medium"}
    assert dated_harmony_template(template, [probe]) == 'Current date: {{ "2026-12-06" }}'
    with pytest.raises(ValueError):
        dated_harmony_template(template, [probe, {"rendered": "Current date: 2026-12-07"}])


def test_analysis_payload_excludes_harmony_headers_and_tool_arguments():
    opening = [4, 8, 5]
    for ids, expected in (
        ([4, 9, 5, 42, 3], []),
        ([4, 8, 5, 3], []),
        ([4, 8, 5, 42, 43, 3, 4, 9, 5, 88], [42, 43]),
        ([4, 8, 5, 42], [42]),
    ):
        assert analysis_tokens(ids, opening, {3}) == expected
