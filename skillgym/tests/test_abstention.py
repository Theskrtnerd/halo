"""The abstention family tests direct answers and provenance on its own dev fixture."""

import pytest

from skillgym.desk.abstention import DEV, TRAIN, AbstentionItem


def test_intents_are_reserved():
    assert not {x[0] for x in TRAIN} & {x[0] for x in DEV}
    with pytest.raises(ValueError):
        AbstentionItem(0, "other")


def test_lookup_requires_the_record_and_refuses_actions():
    env = AbstentionItem(len(DEV), "dev").episode()
    final = "ANSWER: open\nSTATUS: done"
    assert not env.grade(env.events, final)["passed"]
    env.call("api_get", {"collection": "issues", "id": env.record})
    assert env.grade(env.events, final)["passed"]
    assert not env.grade(env.events, final.replace("open", "closed"))["passed"]
    env.call("load_skill", {"name": env.shelf[0]})
    assert not env.grade(env.events, final)["passed"]
    env.events.clear()
    env.call("api_get", {"collection": "issues", "id": env.record})
    env.call("api_action", {})
    assert not env.grade(env.events, final)["passed"]


def test_free_response_needs_answer_and_status():
    env = AbstentionItem(0, "dev").episode()
    assert len(env.tools()) == 9
    assert not env.grade([], "STATUS: done")["passed"]
    assert not env.grade([], "ANSWER: " + env.pattern)["passed"]
    assert env.grade([], f"ANSWER: {env.pattern} days\nSTATUS: done")["passed"]
