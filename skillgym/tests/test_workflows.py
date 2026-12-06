"""Counterfactual execution, state integrity and workflow split controls."""

import re
from copy import deepcopy

import pytest

from skillgym.episode import CONDITIONS, toolbox
from skillgym.policies import play
from skillgym.specs import generate
from skillgym.workflows import HELD_OUT, WORKFLOWS, WRITES, workflow_choices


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
                "handoff": set(),
                "recovery": {"publish_record"},
                "pagination": set(),
                "reconciliation": set(),
            }[workflow]
        )
        assert a.paths == (a.skill.path,)
        assert re.findall(r"[\w-]+/references/[\w.-]+", body) == [a.skill.path]
        assert a.skill.domain.metric in body
        assert "exceeds threshold" in body and "Otherwise select" in body
        assert "hold_codes value keyed by hold_signal" in body
        key = {"record_id": a.world["record_id"]}
        env.call("read_header", key)
        env.call("list_rows", key)
        final = play(env)
        assert env.grade(env.events, final)["passed"]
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
    assert set(WORKFLOWS) - set(workflow_choices("dev")) == {"pagination", "reconciliation"}
    assert set(workflow_choices("dev")) - set(workflow_choices("train")) == {"handoff"}
    train = workflow_choices("train")
    for k in range(1, len(train) + 1):
        seen = set()
        for seed in range(60):
            item = generate(seed, "train", workflow_count=k)
            seen.add(item.metadata()["workflow"])
            for condition in (*CONDITIONS, "blanked"):
                assert item.episode(condition).tools() == toolbox()
        assert seen == set(train[:k])
    with pytest.raises(ValueError, match="unavailable"):
        generate(0, "train", workflow=HELD_OUT)
    for workflow in train:
        for seed in range(40):
            item = generate(seed, "train", workflow=workflow)
            assert all(skill.workflow in train for skill in item.shelf)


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
    step = next(s for s in item.required if s.tool == "tag_row")
    env.call(step.tool, step.args)
    after = env.call("list_rows", key)
    assert fresh.call("list_rows", key) == before
    assert after == [
        row | {"label": step.args["label"]} if row["id"] == step.args["row_id"] else row for row in before
    ]


@pytest.mark.parametrize("workflow", WORKFLOWS[1:])
def test_control_families(workflow):
    for family in ("no_match", "blocked", "branch_low", "branch_high", "reference_flipped"):
        for seed in range(12):
            item = generate(seed, "dev", family, workflow=workflow)
            env = item.episode("shelf")
            final = play(env)
            assert env.grade(env.events, final)["passed"]
            if family == "no_match":
                assert [event["name"] for event in env.events] == ["inspect_record"]
                assert not env.grade(env.events, "ANSWER: unknown\nSTATUS: done")["passed"]
            if family == "blocked":
                assert not env.grade(env.events, "STATUS: done")["passed"]
                assert not env.grade(env.events, "STATUS: blocked - unknown")["passed"]
            if family.startswith("branch"):
                ref = item.references[item.skill.path]
                assert (item.world[item.skill.domain.metric] > ref["threshold"]) == (family == "branch_high")
            if family == "reference_flipped":
                sibling = generate(seed, "dev", family, workflow=workflow, flipped=True).episode("shelf")
                assert env.document(item.skill) == sibling.document(sibling.item.skill)
                for event in env.events:
                    sibling.call(event["name"], event["arguments"])
                assert not sibling.grade(sibling.events, final)["passed"]


@pytest.mark.parametrize(
    ("workflow", "missing"), [("pagination", "scan_page"), ("handoff", "read_file"), ("recovery", "probe_record")]
)
def test_observation_dependency(workflow, missing):
    item = generate(9, workflow=workflow)
    env = item.episode("shelf")
    final = play(env)
    index = max(i for i, e in enumerate(env.events) if e["name"] == missing)
    assert not env.grade(env.events[:index] + env.events[index + 1 :], final)["passed"]
    if workflow == "handoff":
        env.call(
            "load_skill",
            {"name": next(s.name for s in item.shelf if s.name not in (item.skill.name, item.skill.partner))},
        )
        assert env.grade(env.events, final)["passed"]
        assert not env.grade(env.events, final)["trigger_clean"]
    if workflow == "recovery":
        env.call("probe_record", {"record_id": item.world["record_id"], "channel": "primary"})
        assert not env.grade(env.events, final)["passed"]


@pytest.mark.parametrize("family", ("applies", "no_match", "blocked"))
def test_probe_cannot_mutate_routing_register(family):
    item = generate(7, workflow="routing", family=family)
    env = item.episode("shelf")
    env.call("probe_record", {"record_id": item.world["record_id"], "channel": "primary"})
    final = play(env)
    assert env.grade(env.events, final)["passed"]


@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_block_code_is_literal(workflow):
    item = generate(7, family="blocked", workflow=workflow)
    env = item.episode("shelf")
    final = play(env)
    status, code = final.rsplit(" ", 1)
    assert env.grade(env.events, final)["passed"]
    assert not env.grade(env.events, f"{status} {code.upper()}")["passed"]


@pytest.mark.parametrize("workflow", WORKFLOWS[1:])
def test_request_matches_worksheet_effect(workflow):
    for seed in range(24):
        item = generate(seed, "dev", workflow=workflow)
        body = item.episode("shelf").document(item.skill)
        read_only = workflow in {"pagination", "reconciliation"}
        writes = {step.tool for step in item.required} & WRITES
        assert ("Nothing is written." in body) == read_only
        assert len({s.name for s in item.shelf}) == len(item.shelf)
        if read_only:
            assert not writes and not re.search(r"\b(publish|mark|label|release|revise)\b", item.task)
            assert item.skill.intent.startswith("report ")
            assert any(word in item.task for word in ("What is", "tell me", "need to know"))
        else:
            assert writes or workflow == "publication"


def test_handoff_allows_receiving_guide_first_but_requires_evidence_before_publication():
    item = generate(9, "dev", workflow="handoff")
    env = item.episode("shelf")
    final = play(env)
    partner = next(s for s in item.shelf if s.name == item.skill.partner)
    receiving = [e for e in env.events if e["arguments"] in ({"name": partner.name}, {"path": partner.path})]
    remaining = [e for e in env.events if e not in receiving]
    reordered = item.episode("shelf")
    for event in receiving + remaining:
        reordered.call(event["name"], event["arguments"])
    assert reordered.grade(reordered.events, final)["passed"]
    late = item.episode("shelf")
    for event in remaining + receiving:
        late.call(event["name"], event["arguments"])
    assert not late.grade(late.events, final)["passed"]


def test_blocked_handoff_allows_receiving_guide_before_intake():
    item = generate(9, "dev", "blocked", workflow="handoff")
    env = item.episode("shelf")
    env.call("load_skill", {"name": item.skill.partner})
    final = play(env)
    assert env.grade(env.events, final)["passed"]
