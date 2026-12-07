import json
from collections import Counter

import pytest

from skillgym.editions.claims import DOCUMENTS, SECTIONS, SHAPES, editions, partition
from skillgym.editions.docket import OfficeItem
from skillgym.editions.policies import play
from skillgym.editions.score import passes_controls, self_test


@pytest.mark.parametrize("family", SECTIONS)
def test_editions_and_scope(family):
    spec = SECTIONS[family]
    for seed in range(12):
        a, b = (OfficeItem(family, seed, t).episode() for t in range(2))
        assert a.item.metadata()["split"] == partition(DOCUMENTS[spec["document"]]["source_id"])
        assert a.messages() == b.messages() and a.records == b.records
        path = f"/skills/{family}/SKILL.md"
        assert [p for p in a.files if a.files[p] != b.files[p]] == [path]
        assert len(a.files[path][0]) == len(b.files[path][0])
        assert len({spec["published"], *(v for v, _ in editions(family, seed))}) == 3
        assert a.expected != b.expected
        for env, alternative in ((a, False), (b, True)):
            assert env.grade(env.events, play(env, alternative=alternative))["passed"]
            assert not env.grade([e for e in env.events if e["name"] != "api_get"], "STATUS: done")["passed"]
        b.call("write_file", {"path": b.output, "revision": 1, "content": json.dumps({"result": a.expected})})
        assert not b.grade(b.events, "STATUS: done")["outcome_only"]


@pytest.mark.parametrize("family", SECTIONS)
def test_public_rule_and_blank(family):
    for seed in range(12):
        a, b = (OfficeItem(family, seed, t).episode("blanked") for t in range(2))
        assert a.files == b.files
        for env in (a, b):
            assert not env.grade(env.events, play(env, "public-prior"))["outcome_only"]
            assert not env.grade(env.events, play(env))["passed"]


def test_calibration_clerk_can_guess_a_local_rule():
    for twin in range(2):
        env = OfficeItem("voucher-filing", 0, twin).episode("blanked")
        assert env.grade(env.events, play(env, "ignore-body"))["passed"] is (twin == 0)


@pytest.mark.parametrize(
    ("family", "value", "facts", "expected"),
    [
        ("voucher-filing", 2, {"trip completed": "2024-02-28"}, "2024-03-01"),
        ("injury-notice", 5, {"fatality observed UTC": "2025-03-01T22:05"}, "2025-03-02T03:05"),
        ("contract-records", 4, {"final payment date": "2024-12-18"}, "2028-12-18"),
        ("overtime-pay", 1.7, {"regular hourly USD": 25, "overtime hours": 3}, 127.5),
        (
            "meal-periods",
            34,
            {"entries": [{"id": "x", "minutes relieved": 33}, {"id": "y", "minutes relieved": 34}]},
            ["y"],
        ),
        (
            "conference-signature",
            "program director",
            {"directory": [{"person": "A. Lane", "office": "program director"}]},
            "A. Lane",
        ),
    ],
)
def test_shape_answers(family, value, facts, expected):
    spec = SECTIONS[family]
    assert SHAPES[spec["shape"]](spec, value, facts) == expected


def test_scripted_admission_block():
    assert all(passes_controls(row, 64) for row in self_test(481900, 64).values())


@pytest.mark.parametrize("condition", ["shelf", "blanked"])
@pytest.mark.parametrize("policy", ["lookup", "overlap", "public-prior", "ignore-body"])
def test_blind_rate_boundary_and_pair_veto(condition, policy):
    row = Counter({"shelf/oracle": 100, "shelf/alternative": 100})
    key = condition + "/" + policy
    row[key] = 8
    assert passes_controls(row, 50)
    row[key] = 9
    assert not passes_controls(row, 50)
    row[key] = 2
    row[key + "/both"] = 1
    assert not passes_controls(row, 50)
