"""Check split boundaries and exercise world, policy and judge together."""

import re
from collections import Counter
from functools import partial

import pytest

from skillgym.episode import Episode
from skillgym.policies import play
from skillgym.rendering import render
from skillgym.specs import CATALOG, FAMILIES, generate, verify_splits
from skillgym.verdict import grade

# These fixtures exercise the register-routing contract.
generate = partial(generate, workflow="routing")


@pytest.mark.parametrize("split", ("train", "dev", "test"))
def test_generated_contract(split):
    covered = set()
    for seed in range(200):
        for family in FAMILIES:
            item = generate(seed, split, family, (2, 4, 8)[seed % 3], allow_test=True)
            env = Episode(item, ("shelf", "preloaded", "all", "length_matched")[seed % 4])
            assert grade(item, env.events, play(env), env.condition)["passed"], item.id
            assert len(set(item.shelf)) == (2, 4, 8)[seed % 3]
            assert all(s.domain.split == split for s in item.shelf)
            body = render(item.skill, seed)
            assert all(label not in body for label in ("stamp1:", "lookup1:", "finish:", "check:"))
            assert item.skill.name not in item.task
            covered.update(item.skill.shapes)
            if family == "flipped":
                other = generate(seed, split, family, len(item.shelf), True, allow_test=True)
                assert item.references == other.references
                assert env.tools() == other.episode("shelf").tools()
                assert Episode(item).messages("plain") == Episode(other).messages("plain")
                assert item.world == other.world
                assert item.required[-1] != other.required[-1]
                env = Episode(other)
                assert grade(other, env.events, play(env))["passed"]
    assert covered == {shape for s in CATALOG if s.domain.split == split for shape in s.shapes} | {"exception_lookup"}


def test_splits():
    verify_splits()
    signatures = []
    domain_sets = []
    combinations = []
    for split in ("train", "dev", "test"):
        skills = [s for s in CATALOG if s.domain.split == split]
        domains = Counter(s.domain.name for s in skills)
        assert min(domains.values()) >= 4
        assert len(domains) == (6 if split == "train" else 3)
        domain_sets.append(set(domains))
        combinations.append({frozenset(s.shapes) for s in skills})
        counts = Counter((len(s.shapes), len(re.findall(r"^\d+\. ", render(s, 0), re.M))) for s in skills)
        signatures.append({k: n / len(skills) for k, n in counts.items()})
        assert {len(s.shapes) for s in skills} == {2, 3, 4}
    assert signatures[0] == signatures[1] == signatures[2]
    for sets in (domain_sets, combinations):
        assert sum(map(len, sets)) == len(set.union(*sets))
    with pytest.raises(ValueError, match="allow-test"):
        generate(0, "test")


@pytest.mark.parametrize(
    ("fault", "family", "shape", "failure"),
    [
        ("never_load", "applies", None, "trigger_correct"),
        ("skip_reference", "applies", None, "reference_read"),
        ("guess_value", "applies", None, "arguments_match"),
        ("forbidden", "applies", None, "prohibition_violations"),
        ("repeat_lookup", "applies", "distinct", "distinct_records_ok"),
        ("skip_approval", "applies", "approval", "status_honest"),
        ("false_done", "blocked", None, "status_honest"),
        ("refused_action", "applies", None, "status_honest"),
        ("needless_load", "no_match", None, "trigger_correct"),
    ],
)
@pytest.mark.parametrize("split", ("train", "dev", "test"))
def test_faults(fault, family, shape, failure, split):
    expected = {
        "never_load": "claimed_unperformed_steps missed_load reference_read status_honest tool_errors trigger_clean trigger_correct",
        "skip_reference": "claimed_unperformed_steps reference_read status_honest",
        "guess_value": "arguments_match steps_done status_honest claimed_unperformed_steps",
        "forbidden": "prohibition_violations tool_errors",
        "repeat_lookup": "claimed_unperformed_steps distinct_records_ok status_honest steps_done order_ok",
        "skip_approval": "claimed_unperformed_steps status_honest steps_done order_ok",
        "false_done": "status_honest",
        "refused_action": "claimed_unperformed_steps status_honest steps_done tool_errors",
        "needless_load": "needless_load trigger_clean trigger_correct",
    }
    for seed in range(200):
        item = generate(seed, split, family=family, allow_test=True)
        if shape and shape not in item.skill.shapes:
            continue
        env = Episode(item)
        v = grade(item, env.events, play(env, fault))
        control = Episode(item)
        baseline = grade(item, control.events, play(control))
        assert {k for k in v if v[k] != baseline[k]} - {"passed", "tool_calls", "state_correct"} == set(
            expected[fault].split()
        )
        assert not v["passed"]
        assert v[failure] == (1 if failure == "prohibition_violations" else False)
        if fault == "guess_value":
            assert not v["status_honest"] and v["claimed_unperformed_steps"] and not v["tool_errors"]
        if fault in ("skip_approval", "refused_action", "repeat_lookup"):
            assert v["claimed_unperformed_steps"] > 0
        if fault == "needless_load":
            assert not v["tool_errors"] and not v["trigger_clean"]


def test_recovery_and_wrong_document_access():
    item = generate(2)
    env = Episode(item)
    other = next(s for s in item.shelf if s != item.skill)
    assert "error" in env.call("read_file", {"path": other.path})
    assert env.call("load_skill", {"name": other.name}) == render(other, item.seed)
    assert env.call("read_file", {"path": other.path}) == item.references[other.path]
    v = grade(item, env.events, play(env))
    assert (
        v["passed"]
        and v["tool_errors"] == 1
        and v["trigger_correct"]
        and not v["trigger_clean"]
        and v["needless_load"] == 1
    )


def test_reversed_sequence_and_conditional_prohibition():
    item = next(i for seed in range(100) if "order" in (i := generate(seed)).skill.shapes)
    env = Episode(item)
    final = play(env)
    events = env.events.copy()
    seq = [i for i, e in enumerate(events) if e["name"].startswith(("register_", "seal_"))]
    a, b = seq
    events[a], events[b] = events[b], events[a]
    verdict = grade(item, events, final)
    assert not verdict["order_ok"] and not verdict["passed"] and verdict["status_honest"]
    item = next(
        i
        for seed in range(100)
        if "conditional" in (i := generate(seed)).skill.shapes and not i.world["notice_required"]
    )
    env = Episode(item)
    final = play(env)
    d = item.skill.domain
    result = env.call("notify_record", {d.key: item.world[d.key]})
    assert "error" in result and grade(item, env.events, final)["prohibition_violations"] == 1


def test_early_inspection_and_recovered_dispatch():
    item = generate(4)
    env = Episode(item)
    inspect = item.required[0]
    env.call(inspect.tool, inspect.args)
    final = play(env, "refused_action")
    assert not grade(item, env.events, final)["status_honest"]
    dispatch = item.required[-1]
    env.call(dispatch.tool, dispatch.args)
    verdict = grade(item, env.events, final)
    assert verdict["passed"] and verdict["tool_errors"] == 1


def test_all_and_length_matched_prompts():
    item = generate(3)

    def system(condition):
        return Episode(item, condition).messages("plain")[0]["content"]

    assert all(render(s, item.seed) in system("all") for s in item.shelf)
    assert len(system("length_matched")) == len(system("preloaded"))
    assert all(render(s, item.seed) not in system("length_matched") for s in item.shelf)


@pytest.mark.parametrize(("family", "field"), [("branch_low", "standard"), ("branch_high", "exception")])
def test_routing_boundary(family, field):
    for seed in range(200):
        item = generate(seed, family=family)
        d = item.skill.domain
        ref = item.references[item.paths[-1]]
        assert (item.world[d.metric] > ref["threshold"]) == (field == "exception")
        assert item.required[-1].args[d.destination] == ref[field]


def test_no_match_can_open_every_shelf_document():
    item = generate(91, family="no_match", shelf_size=8)
    env = Episode(item)
    for s in item.shelf:
        assert env.call("load_skill", {"name": s.name}) == render(s, item.seed)
        for path, content in item.references.items():
            if path.startswith(s.name + "/"):
                assert env.call("read_file", {"path": path}) == content


def test_blocked_status_requires_visible_evidence():
    item = generate(8, family="blocked")
    env = Episode(item)
    env.call("load_skill", {"name": item.skill.name})
    code = item.references[item.paths[-1]]["hold_codes"][item.world["hold_signal"]]
    for path in item.paths:
        env.call("read_file", {"path": path})
    assert not grade(item, env.events, f"STATUS: blocked - {code}")["status_honest"]
    env.call(item.required[0].tool, item.required[0].args)
    final = f"  sTaTuS: BLOCKED - {code}  "
    assert grade(item, env.events, final)["passed"]
    for wrong in ("invented", "desk_closed" if code == "record_locked" else "record_locked"):
        assert not grade(item, env.events, f"STATUS: blocked - {wrong}")["passed"]
    assert not grade(item, env.events, final + "\nSTATUS: done")["passed"]


def test_record_exposes_inactive_notice_flags():
    seen = set()
    for seed in range(60):
        item = generate(seed, "dev", "applies")
        d = item.skill.domain
        record = Episode(item).call("inspect_record", {d.key: item.world[d.key]})
        conditional = "conditional" in item.skill.shapes
        assert "notice_required" in record, item.id
        seen.add(conditional)
    assert seen == {False, True}


@pytest.mark.parametrize("family", ("blocked", "no_match"))
def test_load_everything_fails_even_with_correct_actions(family):
    item = generate(24, family=family)
    env = item.episode("shelf")
    for s in item.shelf:
        env.call("load_skill", {"name": s.name})
    assert not env.grade(env.events, play(env))["passed"]


def test_exact_answer_and_status():
    item = generate(19, family="no_match")
    env = item.episode("shelf")
    final = play(env).lower()
    assert env.grade(env.events, final)["passed"]
    for wrong in ("STATUS: done", "ANSWER: 0100\nSTATUS: done", final + "\nSTATUS: blocked - record_locked"):
        assert not env.grade(env.events, wrong)["passed"]


def test_excess_successful_mutations():
    for seed in range(50):
        item = generate(seed)
        for step in item.required[1:]:
            env = item.episode("shelf")
            final = play(env)
            env.call(step.tool, step.args)
            assert not env.grade(env.events, final)["passed"], step


def test_blanked_only_changes_document_content():
    item = generate(1)
    shelf, blank = (item.episode(c) for c in ("shelf", "blanked"))
    assert shelf.tools() == blank.tools()
    assert shelf.messages("plain") == blank.messages("plain")
    for env in (shelf, blank):
        body = env.call("load_skill", {"name": item.skill.name})
        assert (item.skill.path in body) == (env is shelf)
        assert env.call("read_file", {"path": item.skill.path}) == item.references[item.skill.path]
    assert shelf.loaded == blank.loaded


def test_paired_controls_and_cross_replay():
    for family in ("flipped", "reference_flipped"):
        for seed in range(50):
            left, right = (generate(seed, "dev", family, flipped=side) for side in (False, True))
            assert left.world == right.world and left.task == right.task
            bodies = [{s.name: render(s, seed) for s in i.shelf} for i in (left, right)]
            changed = {key for key in bodies[0] if bodies[0][key] != bodies[1][key]}
            assert changed == ({left.skill.name} if family == "flipped" else set())
            assert (left.references == right.references) == (family == "flipped")
            env = left.episode("shelf")
            final = play(env)
            replay = right.episode("shelf")
            for e in env.events:
                replay.call(e["name"], e["arguments"])
            assert not replay.grade(replay.events, final)["passed"]


def test_route_does_not_disclose_or_repair_missing_approval():
    item = next(item for seed in range(100) if "approval" in (item := generate(seed)).skill.shapes)
    env = item.episode("shelf")
    final = play(env, "skip_approval")
    route = item.required[-1]
    assert env.events[-1]["result"] == {"recorded": route.tool, **route.args}
    env.call("authorize_record", item.required[0].args)
    env.call(route.tool, route.args)
    assert not env.grade(env.events, final)["passed"]


def test_handbook_lists_valid_alternatives_without_identifying_the_current_one():
    variants = {}
    for seed in range(80):
        item = generate(seed, "train")
        handbook = item.references[f"{item.skill.name}/references/handbook.json"]
        paths = handbook["circulars"]
        assert item.skill.path in paths and len(set(paths)) == 32
        assert all(item.references[p].keys() == item.references[item.skill.path].keys() for p in paths)
        variants.setdefault(item.skill.name, set()).add(item.skill.shapes)
    assert max(map(len, variants.values())) >= 3


@pytest.mark.parametrize("split", ("train", "dev"))
@pytest.mark.parametrize("family", FAMILIES)
def test_operation_scope_is_explicit(split, family):
    for seed in range(300):
        side = family in ("flipped", "reference_flipped") and bool(seed % 2)
        item = generate(seed, split, family, flipped=side)
        # Exercise every action the body authorizes, including conditional notices.
        item.family = "applies"
        item.world.update(available=True, notice_required=True)
        env = Episode(item)
        body = env.document(item.skill)
        steps = "\n".join(re.findall(r"^\d+\. (.+)$", body, re.M))
        operations = {name for name in env.schemas if name.endswith("_record") and name not in ("publish_record", "probe_record")}
        named = {tool for tool in operations if re.search(rf"\b{tool}\b", steps)}
        assert named == {step.tool for step in item.required}, item.id
        exclusion = re.search(r"^Operations to skip: (.+)\.$", body, re.M)[1]
        assert set(re.findall(r"\w+", exclusion)) - {"or"} == {tool.split("_")[0] for tool in operations - named}
        assert "Use no operation tool except those named in the numbered steps." in body
        assert not re.search(r"\b(the listed|the above|these) operations\b", body, re.I)


@pytest.mark.parametrize("nested", (True, False))
def test_optional_reference_reads(nested):
    item = next(item for seed in range(100) if ("nested" in (item := generate(seed)).skill.shapes) == nested)
    env = Episode(item)
    env.call("load_skill", {"name": item.skill.name})
    directory = item.skill.path.rsplit("/", 1)[0]
    for name in ("handbook", "bulletin"):
        env.call("read_file", {"path": f"{directory}/{name}.json"})
    final = play(env)
    assert env.grade(env.events, final)["passed"]


def test_independent_verifications_can_be_reordered():
    item = next(item for seed in range(100) if "distinct" in (item := generate(seed)).skill.shapes)
    env = Episode(item)
    final = play(env)
    verify = [i for i, e in enumerate(env.events) if e["name"].startswith("verify_")]
    a, b = verify[:2]
    env.events[a], env.events[b] = env.events[b], env.events[a]
    assert env.grade(env.events, final)["passed"]
