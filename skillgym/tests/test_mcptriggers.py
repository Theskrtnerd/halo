import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from skillgym import mcptriggers, pilot


@pytest.fixture(scope="module")
def root():
    path = Path(
        os.environ.get(
            "MCP_SERVERS_ROOT", Path.home() / "projects/halo-competition-runs/external-sources/mcp-servers-b502fd9"
        )
    )
    if not (path / ".git").exists():
        pytest.skip("Pinned MCP servers clone absent; set MCP_SERVERS_ROOT")
    return path


def test_release(root):
    shelf, files, records = mcptriggers.source(root)
    assert len(shelf) == 10
    assert len(records) == 82
    assert sum("chain" in row for _, row in records) == 2
    assert sum(isinstance(row.get("expect"), str) for _, row in records) == 60
    assert sum("expect" in row and row["expect"] is None for _, row in records) == 20
    cases = mcptriggers.select(root, 80, 0)
    for policy, passes in (("label", 80), ("board-ops", 5), (None, 20)):
        verdicts = []
        for item in cases:
            env = item.episode("shelf")
            name = item.expected if policy == "label" else policy
            if name:
                assert env.call("load_skill", {"name": name}) == files[name + "/SKILL.md"]
            verdicts.append(env.grade(env.events, ""))
        metrics = pilot.summarize(verdicts)
        assert metrics["passed"]["count"] == passes
        if policy == "board-ops":
            assert metrics["trigger_precision"]["rate"] == 5 / 80
            assert metrics["trigger_recall"]["rate"] == 5 / 60
            assert metrics["skill_confusion"]["(none)"]["board-ops"] == 20


@pytest.mark.parametrize(
    ("moves", "termination", "passed"),
    [
        ([["other", "target"]], "first_load", False),
        ([[]], "stop", False),
        ([["read_file"], ["target"]], "first_load", True),
        ([["read_file"], ["read_file"]], "max_turns", False),
    ],
)
def test_first_move(monkeypatch, moves, termination, passed):
    item = mcptriggers.Item(
        "sample",
        0,
        "task",
        "target",
        {"other": "one", "target": "two"},
        {"other/SKILL.md": "other", "target/SKILL.md": "target"},
    )
    with pytest.raises(ValueError, match="shelf"):
        item.episode("preloaded")
    replies = iter(moves)

    def completion(*args):
        calls = [
            {
                "id": str(i),
                "function": {
                    "name": "read_file" if name == "read_file" else "load_skill",
                    "arguments": '{"name":"' + name + '"}',
                },
            }
            for i, name in enumerate(next(replies))
        ]
        return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "tool_calls": calls}}]}

    monkeypatch.setattr(pilot, "completion", completion)
    options = SimpleNamespace(
        condition="shelf",
        prompt_arm="plain",
        max_turns=6,
        max_tool_calls=30,
        empty_turn_nudges=2,
        model="script",
        max_tokens=10,
    )
    row = pilot.run_episode(item, options, "unused")
    assert row["termination"] == termination
    assert row["verdict"]["passed"] is passed
    assert len(row["event_log"]) == sum(min(len(turn), 1) for turn in moves)
