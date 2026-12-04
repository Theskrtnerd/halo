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


def test_native_round_trip(monkeypatch):
    item = generate(34, family="no_match")
    calls = []

    def respond(req, timeout):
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
            msg = {"role": "assistant", "content": "STATUS: done"}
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
    )
    row = pilot.run_episode(item, opts, "fixture-token")
    assert row["verdict"]["passed"] and row["token_usage"] == {"total_tokens": 40}
    assert "fixture-token" not in json.dumps(row)
    assert row["termination"] == "stop" and len(calls) == 3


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
        assert ("load_skill" in env.signatures()) == (condition != "no_skill")
    assert pilot.rate(5, 10)["wilson95"] == pytest.approx([0.23659, 0.76341], abs=1e-5)
