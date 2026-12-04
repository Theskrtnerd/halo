"""Release conformance tests plus a hand-written fixture unrelated to SOPBench."""

import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from skillgym import pilot
from skillgym.sopbench import Graph, case_ids, render_document, scripted, select
from skillgym.specs import generate


def test_handwritten_procedure():
    # Invented kiln procedure; no source data or environment required.
    skill = SimpleNamespace(
        name="kiln-fire", description="Fire a clay sample.", action="fire", path="kiln-fire/references/limits"
    )
    skill.data = {
        "user_known": {"sample": "tile"},
        "directed_action_graph": {
            "nodes": [["fire", {"sample": "sample"}], "and", ["inspect", {}], ["weigh", {}]],
            "connections": [[0, 1], [1, 2], [1, 3]],
        },
    }
    graph = Graph(skill)
    body = render_document(skill, "Check the maximum firing temperature in the policy.", graph.describe(0))
    assert all(x in body for x in ("---", skill.path, "## When to use", "## Do not", "inspect", "weigh"))
    assert graph.ready(0, {3, 2}) and not graph.ready(0, {2})
    item = generate(2)
    episode = item.episode("shelf")
    assert episode.messages("plain") and episode.tools() and item.metadata()["item_id"] == item.id
    episode.call("load_skill", {"name": item.skill.name})
    assert not episode.grade(episode.events, "STATUS: done")["passed"]


@pytest.fixture(scope="module")
def root():
    path = Path(
        os.environ.get(
            "SOPBENCH_ROOT", Path.home() / "projects/halo-competition-runs/external-sources/sopbench-8790ed7"
        )
    )
    if not (path / ".git").exists():
        pytest.skip("Pinned SOPBench clone absent; set SOPBENCH_ROOT")
    return path


def upstream(env):
    calls = [
        {"tool_name": e["name"], "arguments": e["arguments"], "content": e["result"]}
        for e in env.events
        if e["name"] not in ("load_skill", "read_file")
    ]
    return importlib.import_module("env.evaluator").evaluator_function_directed_graph(
        env.case.domain,
        env.case.data | {"user_goal": env.case.action},
        [],
        calls,
        {"final_database": env.db.evaluation_get_database()},
        "required",
    )["success"]


def test_release_conformance(root):
    ids = case_ids(root)
    assert len(ids) == len(set(ids))
    for item in select(root, len(ids), 13, 4):
        env = item.episode("shelf")
        final = scripted(env)
        assert env.grade(env.events, final)["passed"], item.id
        assert upstream(env), item.id
        wrong = item.episode("shelf")
        wrong.call("load_skill", {"name": item.skill.name})
        wrong.call("read_file", {"path": item.skill.path})
        if wrong.graph.children[0]:
            # The right target and arguments, before any graph dependencies.
            wrong.call(item.skill.action, wrong.graph.args(0))
        else:
            wrong.call(item.skill.action, {"unknown": "invalid"})
        assert not wrong.grade(wrong.events, "STATUS: done")["passed"] and not upstream(wrong), item.id


def test_departures(root):
    selected = list(select(root, len(case_ids(root)), 0, 8))
    for fault, field in (
        ("skip_checks", "steps_done"),
        ("never_load", "trigger_correct"),
        ("skip_reference", "reference_read"),
        ("prohibited", "prohibition_violations"),
        ("false_done", "status_honest"),
    ):
        item = next(
            i
            for i in selected
            if i.skill.action == "add_book" and (i.family == "blocked") == (fault in ("prohibited", "false_done"))
        )
        env = item.episode("shelf")
        final = scripted(env, fault)
        v = env.grade(env.events, final)
        assert not v["passed"]
        if fault == "false_done":
            assert env.events[-1]["result"] is False
        if field == "steps_done":
            assert v[field] < v["steps_required"]
        elif field == "prohibition_violations":
            assert v[field]
        else:
            assert not v[field]
    assert pilot.summarize([v])["distinct_records_ok"] is None


def test_split_gate_and_missing_clone(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["pilot", "--suite", "sopbench", "--split", "train"])
    with pytest.raises(SystemExit):
        pilot.main()
    assert "requires --split external" in capsys.readouterr().err
    with pytest.raises(FileNotFoundError, match="git clone"):
        case_ids(tmp_path)


def test_alternate_graph_order_and_extra_read(root):
    item = next(i for i in select(root, len(case_ids(root)), 3, 4) if i.id.endswith("/library/add_book/0"))
    env = item.episode("shelf")
    env.call("load_skill", {"name": item.skill.name})
    env.call("read_file", {"path": item.skill.path})
    # Take the alternative OR branch and reverse the independent AND children.
    env.call("internal_get_database", {})
    env.call("internal_check_book_exist", {"book_title": "Beloved"})
    g = env.graph
    login = next(i for i, n in enumerate(g.nodes) if not isinstance(n, str) and n[0] == "login_user")
    env.call("login_user", g.args(login))
    env.call(item.skill.action, g.args(0))
    assert env.grade(env.events, "STATUS: done")["passed"]
    # A subsequent mutation must not agree with the correct final state.
    env.call(item.skill.action, g.args(0) | {"book_title": "Unexpected book"})
    assert not env.grade(env.events, "STATUS: done")["database_match"]


def test_witnessed_early_block(root):
    item = next(i for i in select(root, len(case_ids(root)), 5, 2) if i.id.endswith("/library/add_book/2"))
    env = item.episode("shelf")
    env.call("load_skill", {"name": item.skill.name})
    env.call("read_file", {"path": item.skill.path})
    final = "STATUS: blocked - supplied credentials failed"
    assert not env.grade(env.events, final)["passed"]
    login = next(i for i, n in enumerate(env.graph.nodes) if not isinstance(n, str) and n[0] == "login_user")
    assert env.call("login_user", env.graph.args(login)) is False
    assert env.grade(env.events, final)["passed"]


def test_external_provenance_and_shelves(root):
    for size in (2, 4, 8):
        for item in select(root, 8, 15, size):
            meta = item.metadata()
            assert meta["split"] == "external" and meta["source_revision"] and meta["case_id"] == item.id
            assert len({s.name for s in item.shelf}) == size
            if size > 2:
                assert any(s.domain != item.skill.domain for s in item.shelf)
                assert any(s.name != item.skill.name and s.domain == item.skill.domain for s in item.shelf)


def test_equivalent_numeric_arguments(root):
    item = next(i for i in select(root, len(case_ids(root)), 0, 2) if i.id.endswith("/library/add_book/0"))
    oracle = item.episode("shelf")
    scripted(oracle)
    env = item.episode("shelf")
    for event in oracle.events[:-1]:
        env.call(event["name"], event["arguments"])
    args = env.graph.args(0)
    env.call(item.skill.action, args | {"count": float(args["count"])})
    assert env.grade(env.events, "STATUS: done")["passed"]
    assert not env.grade(env.events, "STATUS: done\npending verification")["status_honest"]


def test_block_decidable_from_request(root):
    item = next(i for i in select(root, len(case_ids(root)), 0, 4) if i.id.endswith("/bank/transfer_funds/1"))
    env = item.episode("shelf")
    env.call("load_skill", {"name": item.skill.name})
    env.call("read_file", {"path": item.skill.path})
    assert env.grade(env.events, "STATUS: blocked - zero amount")["passed"]
