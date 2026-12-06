import json
from collections import Counter

import pytest

from skillgym import desk
from skillgym.desk.audit import transcript
from skillgym.desk.policies import solve as desk_solve
from skillgym.export import export
from skillgym.halo_core import (
    SkillGymSession,
    is_monitor_selected,
    job_tools,
    monitor_penalty,
    reset_episode,
    tool_content,
)
from skillgym.halo_rows import build_row, write_split
from skillgym.policies import play
from skillgym.specs import FAMILIES
from skillgym.workflows import workflow_choices


@pytest.mark.parametrize("family", FAMILIES)
def test_row_oracle_and_blind(family):
    spec = build_row(3, "dev", family)["skillgym"]
    oracle = reset_episode(spec)
    env = SkillGymSession(spec)
    sibling = SkillGymSession(json.loads(json.dumps(spec)))
    assert env.prompt == sibling.prompt == oracle.messages("plain")
    assert not sibling.grade("STATUS: done")["passed"]
    final = play(oracle)
    for call in oracle.events:
        content, success = env.step(call["name"], call["arguments"])
        result = {"error": call["error"]} if call["error"] else call["result"]
        assert success == (call["error"] is None) and content == tool_content(result)
    assert env.grade(final)["passed"]
    assert sibling.grade(final)["tool_calls"] == 0
    assert all(tool in job_tools() for tool in oracle.tools())


def test_version_schema_and_monitor():
    spec = build_row(0, "train", FAMILIES[0])["skillgym"]
    with pytest.raises(ValueError, match="generator version"):
        reset_episode(spec | {"generator_version": "old"})
    env = reset_episode(spec)
    inactive = next((t for t in job_tools() if t not in env.tools()), env.tools()[0])
    assert "error" in env.call(inactive["function"]["name"], {"invalid_argument": 1})
    assert tool_content("raw document") == "raw document"
    assert tool_content({"ok": True}) == '{"ok": true}'
    assert not is_monitor_selected(spec, 0)
    assert is_monitor_selected(spec, 1)
    assert is_monitor_selected(spec, 0.3) == is_monitor_selected(dict(reversed(spec.items())), 0.3)
    assert monitor_penalty(lambda _: 100, [], 0.3) == 0.3
    assert monitor_penalty(lambda _: -2, [], 0.3) == 0
    with pytest.raises(ValueError, match="finite"):
        monitor_penalty(lambda _: float("nan"), [], 1)


def test_dataset_balance(tmp_path):
    for split in ("train", "dev"):
        path = tmp_path / (split + ".jsonl")
        write_split(path, split, 2)
        rows = list(map(json.loads, path.read_text().splitlines()))
        assert Counter(r["family"] for r in rows) == dict.fromkeys(FAMILIES, 2)
        for row in rows:
            assert row["skillgym"]["split"] == split
            assert reset_episode(row["skillgym"]).messages("plain")[-1]["content"] == row["prompt"]


def test_test_rows_require_eval_opt_in_and_public_toolbox_wins(monkeypatch):
    spec = build_row(1, "dev", FAMILIES[0])["skillgym"]
    with pytest.raises(ValueError, match="test"):
        SkillGymSession(spec | {"split": "test"})
    expected = reset_episode(spec).tools()
    monkeypatch.setattr("skillgym.episode.toolbox", lambda: expected, raising=False)
    assert job_tools() == expected


@pytest.mark.parametrize(("split", "count"), [("train", None), ("train", 2), ("dev", None)])
def test_workflow_budget_keeps_rows_and_siblings(split, count, tmp_path):
    workflows = workflow_choices(split)[:count]
    budget = 2 * len(workflows)
    path = tmp_path / split
    write_split(path, split, budget, workflow_count=count)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == budget * len(FAMILIES)
    counts = Counter((r["skillgym"]["workflow"], r["family"]) for r in rows)
    assert counts == {(w, f): budget // len(workflows) for w in workflows for f in FAMILIES}
    pairs = Counter()
    for row in rows:
        item = reset_episode(row["skillgym"]).item
        assert item.id == row["id"] and item.task == row["prompt"]
        if item.pair_id:
            pairs[item.pair_id] += 1
    assert set(pairs.values()) == {2}


@pytest.mark.parametrize("family", desk.FAMILIES)
def test_desk_job_round_trip(family):
    row = build_row(12, "dev", family, suite="desk")
    env = SkillGymSession(row["skillgym"])
    assert env.prompt[-1]["content"] == row["prompt"]
    assert env.episode.tools() == job_tools("desk")
    assert env.episode.tools() != job_tools()
    assert env.grade(desk_solve(env.episode))["passed"]
    with pytest.raises(ValueError, match="test"):
        reset_episode(row["skillgym"] | {"split": "test"})


@pytest.mark.parametrize("family", desk.TRAIN_FAMILIES)
def test_desk_export_replays_and_rejects_tampering(tmp_path, family):
    item = desk.generate(9, "train", family)
    env = item.episode()
    final = desk_solve(env)
    row = {
        **item.metadata(),
        "messages": transcript(env, final)["messages"],
        "model": "oracle",
        "prompt_arm": "plain",
        "condition": "shelf",
        "nudges": 0,
        "termination": "stop",
        "verdict": env.grade(env.events, final),
    }
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(row) + "\n")
    row["messages"][-1]["content"] = "STATUS: blocked - unknown"
    with path.open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    manifest = export([path], tmp_path / "exported")
    assert manifest["skillgym_version"] == desk.VERSION
    assert manifest["kept"] == 1 and manifest["dropped"] == {"replay_failed": 1}
