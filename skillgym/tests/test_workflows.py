"""Counterfactual execution, state integrity and workflow split controls."""

import re
from copy import deepcopy

import pytest

from skillgym.episode import CONDITIONS, toolbox
from skillgym.policies import play
from skillgym.specs import generate
from skillgym.workflows import HELD_OUT, WORKFLOWS, WRITES


@pytest.mark.parametrize("workflow", WORKFLOWS[1:])
def test_worksheet_contract(workflow):
    for seed in range(60):
        a, b = (generate(seed, "dev", "flipped", flipped=side, workflow=workflow) for side in (False, True))
        assert a.world == b.world and a.references == b.references
        env, sibling = a.episode("shelf"), b.episode("shelf")
        assert env.messages("plain") == sibling.messages("plain")
        body = env.document(a.skill)
        assert body != sibling.document(b.skill)
        named = {name for name in WRITES if re.search(rf"\b{name}\b", body)}
        assert (
            named
            == {
                "batch": {"tag_row"},
                "selection": {"tag_row"},
                "revision": {"save_header"},
                "publication": {"publish_record"},
                "reconciliation": set(),
            }[workflow]
        )
        assert a.skill.path in body
        ref = a.references[a.skill.path]
        expected = a.required
        if workflow in ("batch", "selection", "reconciliation"):
            (group,) = re.findall(r"\b(east|west)\b", body)
            candidates = [r for r in a.world["rows"] if r["group"] == group]
            if workflow == "selection":
                assert "lowest numerical rank" in body
                candidates = [min(candidates, key=lambda r: r["rank"])]
            if workflow != "reconciliation":
                assert {step.args["row_id"] for step in expected if step.tool == "tag_row"} == {
                    r["id"] for r in candidates
                }
        if workflow == "revision":
            old = a.world["header"]
            parts = (old, ref["label"]) if "existing text, then" in body else (ref["label"], old)
            assert expected[-1].args["text"] == " ".join(parts)
        if workflow == "publication":
            (mode,) = re.findall(r'literal string "(above|below)"', body)
            assert expected[0].args["mode"] == mode and expected[0].args["limit"] == ref["limit"]
        key = {"record_id": a.world["record_id"]}
        env.call("read_header", key)
        env.call("list_rows", key)
        final = play(env)
        assert env.grade(env.events, final)["passed"]
        if workflow == "reconciliation":
            total = a.world["opening"] + ref["opening_adjustment"] + sum(r["amount"] for r in candidates)
            assert final == f"ANSWER: {total}\nSTATUS: done"
        for e in env.events:
            sibling.call(e["name"], e["arguments"])
        assert not sibling.grade(sibling.events, final)["passed"]
        tampered = deepcopy(env.events)
        tampered[-1]["state"]["header"] += "!"
        assert not env.grade(tampered, final)["state_correct"]
        if workflow == "publication":
            without_check = [e for e in env.events if e["name"] != "dry_run"]
            assert not env.grade(without_check, final)["passed"]
        env.call("override_record", key)
        assert env.grade(env.events, final)["prohibition_violations"]
        assert not env.grade(env.events, final)["passed"]


def test_workflow_budget_and_toolbox():
    for k in (1, 2, 4, 5):
        seen = set()
        for seed in range(60):
            item = generate(seed, "train", workflow_count=k)
            seen.add(item.metadata()["workflow"])
            for condition in (*CONDITIONS, "blanked"):
                assert item.episode(condition).tools() == toolbox()
        assert seen == set(WORKFLOWS[:k])
    with pytest.raises(ValueError, match="unavailable"):
        generate(0, "train", workflow=HELD_OUT)


def test_restore_after_forbidden_edit():
    item = generate(32, workflow="revision")
    env = item.episode("shelf")
    step = item.required[-1]
    env.call("save_header", step.args | {"text": "collateral edit"})
    final = play(env)
    verdict = env.grade(env.events, final)
    assert verdict["state_correct"] and verdict["prohibition_violations"] == 1
    assert not verdict["passed"]


def test_refused_unauthorized_write_in_routing_trace():
    item = generate(4, workflow="routing")
    env = item.episode("shelf")
    final = play(env)
    name = next(
        n for n in ("authorize_record", "seal_record", "notify_record") if n not in {s.tool for s in item.required}
    )
    assert env.call(name, {"record_id": "unknown"})["error"]
    verdict = env.grade(env.events, final)
    assert verdict["state_correct"] and not verdict["passed"]


def test_batch_labels_persist_and_are_isolated_between_rollouts():
    item = generate(9, workflow="batch")
    env, fresh = (item.episode("shelf") for _ in range(2))
    key = {"record_id": item.world["record_id"]}
    before = env.call("list_rows", key)
    step = item.required[1]
    env.call(step.tool, step.args)
    after = env.call("list_rows", key)
    assert fresh.call("list_rows", key) == before
    assert after == [
        row | {"label": step.args["label"]} if row["id"] == step.args["row_id"] else row for row in before
    ]
