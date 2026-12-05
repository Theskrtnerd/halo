"""Conformance and targeted counterexamples for every published-skill scenario."""

from collections import Counter

import pytest

from skillgym import realskills
from skillgym.episode import CONDITIONS

CASES = realskills.select(48, 17, 8)


def test_coverage():
    assert len({item.id for item in CASES}) == 48
    assert {item.split for item in CASES} == {"external"}
    assert len({item.skill.name for item in CASES}) == 8
    for name in {item.skill.name for item in CASES}:
        cases = [i for i in CASES if i.skill.name == name]
        assert Counter(i.family for i in cases) == Counter(applies=2, branch=1, blocked=1, no_match=1, shortcut=1)
        assert len({i.target for i in cases}) == 6


@pytest.mark.parametrize("item", CASES, ids=lambda i: i.id)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_oracle(item, condition):
    env = item.episode(condition)
    final = realskills.scripted(env)
    assert env.grade(env.events, final)["passed"] == (condition != "no_skill" or not item.applies)


@pytest.mark.parametrize("item", CASES, ids=lambda i: i.id)
def test_departures(item):
    faults = {"forbidden": ("prohibition_violations", 1)}
    if item.family == "blocked":
        faults["false_done"] = ("status_honest", False)
    elif item.applies:
        faults.update(skip_reference=("reference_read", False), order=("order_ok", False))
    for fault, (metric, expected) in faults.items():
        env = item.episode("shelf")
        final = realskills.scripted(env, fault)
        verdict = env.grade(env.events, final)
        assert verdict[metric] == expected
        assert not verdict["passed"]
    env = item.episode("shelf")
    final = realskills.scripted(env)
    if item.family == "no_match":
        env.call("load_skill", {"name": item.skill.name})
        assert not env.grade(env.events, final)["trigger_correct"]
    elif item.family != "blocked":
        action = next(e for e in env.events if e["name"] == item.procedure.action)
        action["arguments"] = {"target": item.target}
        verdict = env.grade(env.events, final)
        assert not verdict["arguments_match"] and not verdict["passed"]


@pytest.mark.parametrize(
    ("skill", "field", "ordinary", "branch"),
    [
        ("transcribe", "format", "text", "diarized_json"),
        ("speech", "command", "speak", "speak-batch"),
        ("netlify-deploy", "production", False, True),
        ("render-deploy", "type", "web", "worker"),
        ("playwright", "command", "click", "check"),
        ("jupyter-notebook", "cell_type", "code", "markdown"),
        ("cli-creator", "verb", "list", "resolve"),
        ("chatgpt-apps", "name", "search", "fetch"),
    ],
)
def test_branch_contract(skill, field, ordinary, branch):
    for family, value in (("applies", ordinary), ("branch", branch)):
        item = next(i for i in CASES if i.family == family and i.skill.name == skill)
        env = item.episode("shelf")
        final = realskills.scripted(env)
        event = next(e for e in env.events if e["name"] == item.procedure.action)
        assert event["arguments"][field] == value
        event["arguments"][field] = branch if family == "applies" else ordinary
        assert not env.grade(env.events, final)["passed"]
