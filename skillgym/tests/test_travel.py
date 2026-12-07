import json

import pytest

from skillgym.travel.claims import SECTIONS
from skillgym.travel.docket import TravelItem, partition
from skillgym.travel.policies import play


@pytest.mark.parametrize("family", SECTIONS)
def test_edition_and_scope(family):
    spec = SECTIONS[family]
    assert partition(spec["source_id"]) == spec["split"]
    for seed in range(12):
        a, b = (TravelItem(family, seed, twin).episode() for twin in range(2))
        assert a.messages() == b.messages() and a.initial == b.initial
        assert [path for path in a.files if a.files[path] != b.files[path]] == [f"/skills/{family}/SKILL.md"]
        assert a.expected != b.expected
        assert a.grade(a.events, play(a))["passed"]
        assert b.grade(b.events, play(b, alternative=True))["passed"]
        assert not b.grade([e for e in b.events if e["name"] != "api_get"], "STATUS: done")["passed"]
        b.call("write_file", {"path": b.output, "revision": 1, "content": json.dumps({"result": a.expected})})
        assert not b.grade(b.events, "STATUS: done")["outcome_only"]


@pytest.mark.parametrize("family", SECTIONS)
def test_blanked_control_exposes_public_prior(family):
    left, right = (TravelItem(family, 15, twin).episode("blanked") for twin in range(2))
    assert left.files == right.files
    for env, passed in ((left, True), (right, False)):
        final = play(env, "public-prior")
        assert env.grade(env.events, final)["passed"] is passed
