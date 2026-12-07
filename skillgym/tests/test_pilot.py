"""Check native tool exchange, experiment controls and uncertainty estimates."""

import json
import sys
from io import BytesIO
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from skillgym import pilot
from skillgym.episode import Episode
from skillgym.specs import generate
from skillgym.workflows import WORKFLOWS, workflow_choices


@pytest.mark.parametrize("key", ["fixture-token", ""])
def test_native_round_trip(monkeypatch, key):
    item = generate(34, family="no_match")
    calls = []

    def respond(req, timeout):
        assert req.get_header("Authorization") == ("Bearer " + key if key else None)
        assert timeout == 2
        payload = json.loads(req.data)
        assert payload["seed"] == 34
        if not calls:
            calls.append(payload)
            raise HTTPError(req.full_url, 429, "retry", {}, BytesIO(b"busy"))
        calls.append(payload)
        if len(calls) == 2:
            msg = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "one",
                        "type": "function",
                        "function": {
                            "name": item.required[0].tool,
                            "arguments": json.dumps(item.arguments(item.required[0])),
                        },
                    }
                ],
            }
        else:
            last = payload["messages"][-1]
            assert last["tool_call_id"] == "one" and json.loads(last["content"])["available"]
            msg = {"role": "assistant", "content": f"ANSWER: {item.world[item.skill.domain.metric]}\nSTATUS: done"}
        return BytesIO(
            json.dumps(
                {"choices": [{"message": msg, "finish_reason": "stop"}], "usage": {"total_tokens": 20}}
            ).encode()
        )

    monkeypatch.setattr(pilot, "urlopen", respond)
    monkeypatch.setattr(pilot.time, "sleep", lambda _: None)
    opts = SimpleNamespace(
        model="mock",
        max_tokens=100,
        max_turns=2,
        timeout=2,
        base_url="https://invalid",
        condition="shelf",
        prompt_arm="plain",
        empty_turn_nudges=0,
        max_tool_calls=60,
    )
    row = pilot.run_episode(item, opts, key)
    assert row["verdict"]["passed"] and row["token_usage"] == {"total_tokens": 40}
    assert "fixture-token" not in json.dumps(row)
    assert row["termination"] == "stop" and len(calls) == 3


def test_capture_generated_tokens(monkeypatch):
    item = generate(34, family="no_match")

    def respond(req, timeout):
        payload = json.loads(req.data)
        assert payload["chat_template_kwargs"] == {"reasoning_effort": "high"}
        assert payload["return_token_ids"]
        choice = {"message": {"role": "assistant", "content": "STATUS: done"}, "token_ids": [21, 34]}
        return BytesIO(json.dumps({"choices": [choice], "usage": {"completion_tokens": 2}}).encode())

    monkeypatch.setattr(pilot, "urlopen", respond)
    opts = SimpleNamespace(
        model="fixture",
        max_tokens=32,
        max_turns=1,
        timeout=2,
        base_url="https://invalid",
        condition="shelf",
        prompt_arm="plain",
        empty_turn_nudges=0,
        max_tool_calls=60,
        reasoning_effort="high",
        capture_token_ids=True,
    )
    row = pilot.run_episode(item, opts, "")
    assert row["generated_token_ids"] == [[21, 34]]
    assert row["termination"] == "stop"


def test_test_gate_before_credentials(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["pilot", "--base-url", "unused", "--model", "test", "--api-key-file", "missing", "--split", "test"],
    )
    with pytest.raises(SystemExit):
        pilot.main()
    assert "test requires --allow-test" in capsys.readouterr().err


def test_prompt_conditions_and_interval():
    item = generate(7)
    for condition in ("shelf", "preloaded", "no_skill"):
        env = Episode(item, condition)
        text = env.messages("plain")[0]["content"]
        assert (item.skill.path in text) == (condition == "preloaded")
        assert (item.skill.name in text) == (condition != "no_skill")
        assert "load_skill" in env.signatures()
        if condition == "no_skill":
            assert "error" in env.call("load_skill", {"name": item.skill.name})
    assert pilot.rate(5, 10)["wilson95"] == pytest.approx([0.23659, 0.76341], abs=1e-5)


def _scripted_endpoint(monkeypatch, replies):
    sent = []

    def respond(req, timeout):
        sent.append(json.loads(req.data))
        msg = replies[len(sent) - 1]
        return BytesIO(json.dumps({"choices": [{"message": msg, "finish_reason": "stop"}]}).encode())

    monkeypatch.setattr(pilot, "urlopen", respond)
    return sent


def _options(**changes):
    base = {
        "model": "mock",
        "max_tokens": 100,
        "max_turns": 6,
        "timeout": 2,
        "base_url": "https://invalid",
        "condition": "shelf",
        "prompt_arm": "plain",
        "empty_turn_nudges": 0,
        "max_tool_calls": 60,
    }
    return SimpleNamespace(**base | changes)


def _inspect_call(item, call_id):
    step = item.required[0]
    function = {"name": step.tool, "arguments": json.dumps(item.arguments(step))}
    return {"role": "assistant", "tool_calls": [{"id": call_id, "type": "function", "function": function}]}


def test_empty_turn_is_nudged_only_when_enabled(monkeypatch):
    item = generate(34, family="no_match")
    replies = [
        {"role": "assistant", "content": ""},
        _inspect_call(item, "one"),
        {"role": "assistant", "content": f"ANSWER: {item.world[item.skill.domain.metric]}\nSTATUS: done"},
    ]

    sent = _scripted_endpoint(monkeypatch, replies)
    row = pilot.run_episode(item, _options(), "fixture-token")
    assert len(sent) == 1 and row["nudges"] == 0 and not row["verdict"]["passed"]

    sent = _scripted_endpoint(monkeypatch, replies)
    row = pilot.run_episode(item, _options(empty_turn_nudges=1), "fixture-token")
    assert len(sent) == 3 and row["nudges"] == 1 and row["verdict"]["passed"]
    assert sent[1]["messages"][-1] == {"role": "user", "content": pilot.UNFINISHED_TURN_NUDGE}


def test_tool_call_budget_ends_the_episode(monkeypatch):
    item = generate(34, family="no_match")
    sent = _scripted_endpoint(monkeypatch, [_inspect_call(item, str(i)) for i in range(6)])
    row = pilot.run_episode(item, _options(max_tool_calls=2), "fixture-token")
    assert row["termination"] == "tool_call_budget" and len(row["event_log"]) == 2 and len(sent) == 3


@pytest.mark.parametrize("split", ("train", "dev"))
def test_pilot_samples_only_workflow_choices(split):
    opts = SimpleNamespace(split=split, n=120, families=["applies"], shelf_size=4, seed=31, allow_test=False)
    assert {item.skill.workflow for item in pilot.items(opts)} == set(workflow_choices(split))
    for workflow in set(WORKFLOWS) - set(workflow_choices("dev")):
        opts.workflow = workflow
        assert next(pilot.items(opts)).skill.workflow == workflow


def test_pilot_pair_sampling():
    opts = SimpleNamespace(
        split="dev", n=24, families=["flipped", "reference_flipped"], shelf_size=4, seed=31, allow_test=False
    )
    samples = list(pilot.items(opts))
    assert len(samples) == 24
    for a, b in zip(samples[::2], samples[1::2], strict=True):
        assert a.pair_id == b.pair_id and a.id != b.id
    assert sum(s.family == "reference_flipped" for s in samples) < 12


def test_loaded_procedure_reaches_model_as_markdown(monkeypatch):
    item = generate(34)
    call = {"name": "load_skill", "arguments": json.dumps({"name": item.skill.name})}
    sent = _scripted_endpoint(
        monkeypatch,
        [
            {"role": "assistant", "tool_calls": [{"id": "one", "type": "function", "function": call}]},
            {"role": "assistant", "content": "STATUS: done"},
        ],
    )
    pilot.run_episode(item, _options(), "fixture-token")
    assert sent[1]["messages"][-1]["content"] == Episode(item).document(item.skill)
