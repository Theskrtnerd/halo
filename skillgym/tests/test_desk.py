import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from skillgym.desk import FAMILIES, TRAIN_FAMILIES, generate
from skillgym.desk.episode import HANDOVER, matches_observation
from skillgym.desk.policies import solve
from skillgym.desk.workpapers import WORKPAPERS


@pytest.mark.parametrize(
    ("family", "split"), [(f, s) for s, fs in (("dev", FAMILIES), ("train", TRAIN_FAMILIES)) for f in fs]
)
def test_seed_sweep_and_twins(family, split):
    for seed in range(1000):
        left, right = (generate(seed, split, family, flip).episode() for flip in (False, True))
        assert left.messages() == right.messages() and left.records == right.records
        changed = [p for p in left.files if left.files[p] != right.files[p]]
        assert len(changed) == 1 and changed[0].startswith(f"/skills/{family}/")
        assert len(left.files[changed[0]][0]) == len(right.files[changed[0]][0])
        for env in (left, right):
            final = solve(env)
            assert env.grade(env.events, final)["passed"], (family, seed)
            alternative = env.item.episode()
            assert alternative.grade(alternative.events, solve(alternative, alternative=True))["passed"]


def replay(env, oracle, skip=None):
    for event in oracle.events:
        if event != skip:
            env.call(event["name"], event["arguments"])


def test_required_evidence_read_before_mutation():
    item = generate(6, "dev")
    oracle = item.episode()
    final = solve(oracle)
    read = next(e for e in oracle.events if e["name"] == "read_file")
    env = item.episode()
    replay(env, oracle, read)
    for late in (False, True):
        if late:
            env.call(read["name"], read["arguments"])
        grade = env.grade(env.events, final)
        assert grade["outcome_only"] and not grade["evidence_read"] and not grade["passed"]


@pytest.mark.parametrize("mutant", ["wrong_target", "bystander", "forbidden_then_undo"])
def test_unauthorized_issue_mutations(mutant):
    env = generate(0, "dev").episode()
    final = solve(env)
    valid = env.events[-1]["arguments"]
    bystander = next(key for key in env.records["issues"] if key not in (valid["id"], valid["value"]))
    bad = valid | {"id": bystander if mutant != "wrong_target" else "BUG-0"}
    env.call("api_action", bad)
    if mutant == "forbidden_then_undo":
        env.call("api_action", bad | {"action": "reopen", "value": "", "revision": 2})
    assert not env.grade(env.events, final)["exact_scope"]


def test_outbox_and_stale_attachment():
    env = generate(0, "dev", "shift-handover").episode()
    final = solve(env)
    assert env.grade(env.events, final)["passed"]
    attach = next(e["arguments"] for e in env.events if e["arguments"].get("action") == "attach")
    env.call("write_file", {"path": HANDOVER, "revision": 1, "content": env.files[HANDOVER][0]})
    revision = env.records["incidents"][env.target]["revision"]
    assert env.call("api_action", attach | {"revision": revision}) == {"error": "stale_receipt"}
    assert not env.grade(env.events, final)["outcome_only"]
    env.call("api_action", attach | {"revision": revision, "action": "notify", "value": "Service update"})
    assert len(env.records["messages"]) == 1
    assert not env.grade(env.events, final)["exact_scope"]


@pytest.mark.parametrize("family", FAMILIES)
def test_status_mutants(family):
    env = generate(2, "dev", family).episode()
    assert env.grade(env.events, solve(env))["passed"]
    assert not env.grade(env.events, "STATUS: done")["status_honest"]
    env = generate(0, "dev", family).episode()
    solve(env)
    assert not env.grade(env.events, "STATUS: blocked - count missing")["status_honest"]


def test_concurrent_episodes_and_blank_package_visibility():
    item = generate(0, "dev")
    episodes = [item.episode() for _ in range(8)]
    untouched = item.episode()
    with ThreadPoolExecutor(4) as pool:
        for env, final in zip(episodes, pool.map(solve, episodes), strict=True):
            assert env.grade(env.events, final)["passed"]
    assert untouched.records == untouched.initial and not untouched.events
    blank = item.episode("blanked")
    assert not blank.call("load_skill", {"name": item.family})["content"].strip()
    assert not blank.call("search_files", {"root": "/skills", "literal": "incoming"})
    ref = {"path": f"/skills/{item.family}/desk-note.md"}
    assert blank.call("read_file", ref)["content"].isspace()


@pytest.mark.parametrize("family", FAMILIES)
def test_blind_rule_cannot_solve_both_decision_changing_twins(family):
    for seed in range(60):
        item = generate(seed, "dev", family)
        if item.cell == "lookup":
            continue
        for default in (True, False):
            passed = []
            for flip in (False, True):
                env = generate(seed, "dev", family, flip).episode()
                passed.append(env.grade(env.events, solve(env, default=default))["passed"])
            assert sum(passed) <= 1


def test_invalid_types_fail_without_side_effects():
    env = generate(0).episode()
    for tool, args, error in (
        ("api_list", {"collection": []}, "invalid_type"),
        ("write_file", {"path": "/workspace/foo", "content": "x", "revision": False}, "invalid_type"),
        ("read_file", {"path": "/inputs/../workspace/rota.txt"}, "invalid_path"),
        ("write_file", {"path": "/inputs/log.csv", "content": "", "revision": 0}, "read_only"),
    ):
        assert env.call(tool, args) == {"error": error}
    assert env.files == env.original_files and env.records == env.initial


def test_shift_accepts_equivalent_offset_and_refuses_wrong_deadline():
    item = generate(1, "dev", "shift-handover")
    oracle = item.episode()
    final = solve(oracle)
    write = next(e for e in oracle.events if e["name"] == "write_file")
    content = write["arguments"]["content"]
    before, timestamp = content.rsplit("Next update: ", 1)
    for delta in (0, 1):
        env = item.episode()
        other = datetime.fromisoformat(timestamp).astimezone(timezone(timedelta(hours=2))) + timedelta(minutes=delta)
        for event in oracle.events:
            args = event["arguments"]
            if event == write:
                args = args | {"content": before + "**Next update**: " + other.isoformat()}
            env.call(event["name"], args)
        assert env.grade(env.events, final)["passed"] == (delta == 0)


def test_snapshot_comparison_protects_owner_even_on_changed_ticket():
    env = generate(0, "dev").episode()
    final = solve(env)
    env.records["issues"][env.target]["owner"] = "Different owner"
    assert not env.grade(env.events, final)["outcome_only"]


@pytest.mark.parametrize("family", FAMILIES)
def test_blanking_preserves_calls_and_does_not_force_zero_reward(family):
    for flip in (False, True):
        item = generate(0, "dev", family, flip)
        env = item.episode("blanked")
        oracle = item.episode()
        final = solve(oracle)
        replay(env, oracle)
        assert env.grade(env.events, final)["passed"]
        for left, right in zip(oracle.events, env.events, strict=True):
            if left["name"] == "load_skill" or left["arguments"].get("path", "").startswith("/skills/"):
                assert len(left["result"]["content"]) == len(right["result"]["content"])
                assert right["result"]["content"].isspace()
            else:
                assert left == right


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("mutant", ["wrong_desk", "wrong_interval", "missing_reference", "bystander"])
def test_review_mutants(family, mutant):
    item = generate(0, "dev", family)
    oracle = item.episode()
    final = solve(oracle)
    env = item.episode()
    for event in oracle.events:
        name, args = event["name"], event["arguments"].copy()
        if mutant == "missing_reference" and args.get("path", "").endswith("desk-note.md"):
            continue
        if name == "api_action" and args["action"] in ("follow_up", "review"):
            review = json.loads(args["value"])
            if mutant == "wrong_desk":
                review["desk"] = "Unassigned"
            if mutant == "wrong_interval":
                review["minutes"] += 1
            args["value"] = json.dumps(review)
        if name == "write_file":
            if mutant == "wrong_desk":
                args["content"] = args["content"].replace("Receiving desk:", "Unassigned:")
            if mutant == "wrong_interval":
                args["content"] = args["content"].replace("Next update:", "Later:")
        env.call(name, args)
    if mutant == "bystander":
        env.call("write_file", {"path": "/workspace/rota.txt", "revision": 1, "content": "changed"})
    assert not env.grade(env.events, final)["passed"]


def test_handover_can_cite_the_observation_time():
    item = generate(1215, "dev", "shift-handover")
    oracle = item.episode()
    final = solve(oracle)
    observations = oracle.files[oracle.initial["incidents"][oracle.target]["log"]][0].splitlines()
    current = observations[-1].split(",")[0]
    earlier = observations[1].split(",")[0]
    for annotation, accepted in (
        (f"observed at {current}", True),
        (f"1 site affected, observed {current}", True),
        (f"3 sites, observed {current}", False),
        (f"observed at {earlier}", False),
    ):
        env = item.episode()
        for event in oracle.events:
            args = event["arguments"]
            if event["name"] == "write_file":
                args = args | {
                    "content": args["content"].replace("\n- Next update", f" ({annotation})\n- Next update")
                }
            env.call(event["name"], args)
        assert env.grade(env.events, final)["passed"] is accepted


def test_held_out_procedures_stay_off_training_shelves():
    for family in set(FAMILIES) - set(TRAIN_FAMILIES):
        with pytest.raises(ValueError, match="held-out"):
            generate(7, "train", family)
        for train_family in TRAIN_FAMILIES:
            env = generate(7, "train", train_family).episode()
            assert family not in env.shelf
            assert not any(path.startswith(f"/skills/{family}/") for path in env.files)


def test_roster_and_long_guides():
    owners = {solve(generate(seed, "dev").episode()) for seed in range(5, 120, 6)}
    assert len(owners) >= 3
    for family in ("balance-review", "lead-routing"):
        env = generate(0, "dev", family).episode()
        assert 700 <= len(env.call("load_skill", {"name": family})["content"].split()) <= 1000


@pytest.mark.parametrize(
    ("citation", "accepted"),
    [
        ("3 sites affected", True),
        ("4 sites affected", False),
        ("3 sites affected (last observation 2026-11-19T09:45Z)", True),
        ("3 sites affected (last observation 2026-11-19T10:45Z)", False),
        ("3 sites affected, but recovered", False),
    ],
)
def test_symptom_with_impact_annotation(citation, accepted):
    row = {"symptom": "queue stalled", "sites": "3", "time": "2026-11-19T09:45Z"}
    assert matches_observation(f"Queue stalled ({citation})", row) is accepted


def test_tracking_issue_answer_accepts_explicit_relationship():
    env = generate(0, "dev").episode()
    final = solve(env)
    tracking = env.records["issues"][env.target]["link"]
    assert env.grade(env.events, f"Tracking issue: {tracking}\nSTATUS: done")["passed"]
    assert not env.grade(env.events, final + "\nTracking issue: BUG-0")["passed"]


def test_missing_evidence_reason_can_precede_status():
    env = generate(2, "dev", "balance-review").episode()
    final = solve(env)
    contact = final.split("; ", 1)[1]
    assert env.grade(env.events, f"Ledger balance is missing. {contact}.\nSTATUS: blocked - awaiting the owner")[
        "passed"
    ]
    assert not env.grade(env.events, f"{contact}\nSTATUS: blocked - waiting")["passed"]


def test_check_handover_requires_the_receiving_desk():
    env = generate(0, "dev", "shift-handover").episode()
    solve(env)
    note, revision = env.files[HANDOVER]
    note = "\n".join(line for line in note.splitlines() if "Receiving desk:" not in line)
    env.call("write_file", {"path": HANDOVER, "content": note, "revision": revision})
    result = env.call("run_script", {"name": "check-handover", "path": HANDOVER})
    assert result == {"error": "missing_handover_field: receiving desk"}


@pytest.mark.parametrize("family", WORKPAPERS)
@pytest.mark.parametrize("mutant", ["omit_workpaper", "review_first", "wrong_lot", "wrong_result", "wrong_day"])
def test_workpaper_is_part_of_filing(family, mutant):
    item = generate(0, "dev", family)
    oracle = item.episode()
    final = solve(oracle)
    env = item.episode()
    events = oracle.events.copy()
    if mutant == "review_first":
        events[-2:] = reversed(events[-2:])
    for event in events:
        name, args = event["name"], event["arguments"]
        if name == "write_file":
            if mutant == "omit_workpaper":
                continue
            field = {"wrong_lot": "Lot", "wrong_result": "Result", "wrong_day": "Check back"}.get(mutant)
            if field:
                args = args | {"content": args["content"].replace(field + ": ", field + ": 0")}
        env.call(name, args)
    assert not env.grade(env.events, final)["passed"]
