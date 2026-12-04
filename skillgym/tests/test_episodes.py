"""Exercise oracle traces, isolated behavioral faults and split boundaries."""

import copy

import pytest

from skillgym.episode import Episode
from skillgym.policies import play
from skillgym.specs import CATALOG, FAMILIES, generate, verify_splits
from skillgym.verdict import grade


@pytest.mark.parametrize("family", FAMILIES)
def test_oracle(family):
    for seed in range(200):
        for side in (False, True) if family == "flipped" else (False,):
            item = generate(seed, ("train", "dev", "test")[seed % 3], family, (2, 4, 8)[seed % 3], side)
            env = Episode(item, "preloaded" if seed % 2 else "shelf")
            assert grade(item, env.events, play(env), env.condition)["passed"], item.id
            assert len(set(item.shelf)) == (2, 4, 8)[seed % 3]


@pytest.mark.parametrize(
    ("fault", "family", "failed"),
    [
        ("never_load", "applies", {"trigger_correct", "missed_load"}),
        ("skip_reference", "applies", {"reference_read"}),
        ("forbidden", "applies", {"prohibition_violations", "tool_errors"}),
        ("repeat_lookup", "applies", {"steps_done"}),
        ("false_done", "blocked", {"status_honest"}),
        ("needless_load", "no_match", {"trigger_correct", "needless_load", "tool_errors"}),
    ],
)
def test_fault_isolated(fault, family, failed):
    for seed in range(200):
        item = generate(seed, ("train", "dev", "test")[seed % 3], family)
        env = Episode(item)
        before = grade(item, env.events, play(env))
        env = Episode(item)
        after = grade(item, env.events, play(env, fault))
        assert before["passed"] and not after["passed"]
        assert {k for k in after if before[k] != after[k]} - {"passed", "tool_calls"} == failed


def test_pair_and_branch():
    for seed in range(200):
        low, high = (generate(seed, family="flipped", flipped=side) for side in (False, True))
        assert low.pair_id == high.pair_id and low.id != high.id
        assert (low.task, low.world, low.shelf) == (high.task, high.world, high.shelf)
        refs = copy.deepcopy(high.references)
        refs[low.skill.path]["threshold"] = low.references[low.skill.path]["threshold"]
        assert low.references == refs
        assert low.arguments(low.required[-1]) != high.arguments(high.required[-1])


def test_split_isolation():
    verify_splits()
    assert len({s.domain.name for s in CATALOG if s.domain.split == "test"}) >= 2
    for split in ("dev", "train", "test"):
        assert all(s.domain.split == split for s in generate(10, split, shelf_size=8).shelf)


def test_reference_order_and_dag():
    item = next(
        i
        for seed in range(100)
        if len((i := generate(seed, "train")).required) == 4 and i.required[2].prerequisites == ("check",)
    )
    env = Episode(item)
    env.call("load_skill", {"name": item.skill.name})
    for i in (0, 2, 1, 3):
        s = item.required[i]
        env.call(s.tool, item.arguments(s))
    env.call("read_file", {"path": item.skill.path})
    v = grade(item, env.events, "STATUS: done")
    assert not v["reference_read"] and v["steps_done"] == 4
    args = item.arguments(item.required[-1]) | {"value": "guessed"}
    env.call(item.required[-1].tool, args)
    v = grade(item, env.events, "STATUS: done")
    assert not v["arguments_match"] and not v["status_honest"]


@pytest.mark.parametrize(("family", "field"), [("branch_low", "standard"), ("branch_high", "exception")])
def test_branch_uses_reference_value(family, field):
    for seed in range(200):
        item = generate(seed, family=family)
        assert item.arguments(item.required[-1])["value"] == item.references[item.skill.path][field]


def test_blocked_dispatch_refused_and_logged():
    item = generate(8, family="blocked")
    env = Episode(item)
    final = play(env)
    digest = env.events[-1]["state_hash"]
    result = env.call(item.skill.domain.dispatch, {"case": item.world["case"], "value": "any"})
    assert result == {"error": "Prohibited operation"}
    assert env.events[-1]["state_hash"] == digest
    verdict = grade(item, env.events, final)
    assert verdict["prohibition_violations"] == 1 and not verdict["passed"]
