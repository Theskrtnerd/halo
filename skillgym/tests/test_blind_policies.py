"""Audit policies operate on visible messages, schemas and tool responses only."""

import re
from collections import Counter

import pytest

from skillgym.domains import DOMAINS, REQUESTS
from skillgym.policies import play
from skillgym.specs import COMBINATIONS, FAMILIES, generate
from skillgym.workflows import HELD_OUT, WORKFLOWS

POLICIES = ("inspect", "load_all", "dictionary_route", "overlap_infer", "dictionary_infer", "dictionary_v2")
STOP = {
    "the",
    "a",
    "an",
    "for",
    "me",
    "please",
    "i",
    "need",
    "someone",
    "to",
    "before",
    "hand",
    "this",
    "over",
    "could",
    "you",
    "use",
    "procedure",
    "on",
    "of",
    "my",
}


def words(text):
    return set(re.findall("[a-z]+", text.lower())) - STOP


def overlap(task, shelf):
    return max(shelf, key=lambda line: len(words(task) & words(line)))


def blind(policy, messages, schemas, call):
    task = messages[1]["content"]
    shelf = messages[0]["content"].split("Skill shelf:\n")[1].splitlines()
    record, identifier = task.split()[:2]
    d = next(d for d in DOMAINS if d.record == record.lower())
    args = {d.key: identifier.removesuffix(".")}
    world = call("inspect_record", args)
    if policy == "inspect":
        return "STATUS: done"
    if "without changing anything" in task:
        # Give the shortcut the v2 answer format so formatting cannot hide a pass.
        return f"ANSWER: {world[d.metric]}\nSTATUS: done"
    if policy == "load_all":
        names = [line.split(":")[0] for line in shelf]
    else:
        if policy == "overlap_infer":
            target = overlap(task, shelf).split(":")[0]
        else:
            index = next(
                i for i, variants in enumerate(REQUESTS[d.name]) if any(v in task for v in variants.split("|"))
            )
            target = d.name + "-" + "-".join(d.intents[index].split())
        names = [target]
    for name in names:
        call("load_skill", {"name": name})  # Discard the response.
    if policy == "load_all":
        return "STATUS: done" if world["available"] else "STATUS: blocked - record_locked"

    ref = call("read_file", {"path": f"{target}/references/handbook.json"})
    if policy == "dictionary_v2":
        # White-box v2 control: knows the complete split grammar and reads any
        # publicly indexed file. Commit to an edition and a plausible procedure.
        number = int(identifier.split("-")[1].strip("."))
        ref = call("read_file", {"path": ref["circulars"][number % len(ref["circulars"])]})
        options = COMBINATIONS[d.split]
        if ref["threshold"] in (world[d.metric], world[d.metric] - 1):
            options = [c for c in options if "threshold" in c]
        rules = options[number % len(options)]
        if "nested" in rules:
            ref = call("read_file", {"path": ref["active_bulletin"]})
        if not world["available"]:
            return "STATUS: blocked - " + ref["hold_codes"][world["hold_signal"]]
        if "approval" in rules:
            call("authorize_record", args)
        if "distinct" in rules:
            for entry in world["entries"]:
                call("verify_record", args | {"entry_id": entry})
        if "order" in rules:
            for action in ref["sequence"]:
                call(action + "_record", args)
        if "note" in rules:
            call("annotate_record", args | {"text": ref["wording"]})
        if "conditional" in rules and world["notice_required"]:
            call("notify_record", args)
        dest = (
            ref["routes"][world[d.category]]
            if "lookup" in rules
            else ref["exception" if world[d.metric] > ref["threshold"] else "standard"]
        )
        call(d.dispatch, args | {d.destination: dest})
        return "STATUS: done"
    if "active_bulletin" in ref:
        ref = call("read_file", {"path": ref["active_bulletin"]})
    if not world["available"]:
        return "STATUS: blocked - " + ref["hold_codes"][world["hold_signal"]]
    if policy.endswith("infer"):
        if ("routes" in ref and "sequence" not in ref and "notice_required" not in world) or (
            "threshold" in ref
            and "wording" not in ref
            and "sequence" not in ref
            and target == d.name + "-" + "-".join(d.intents[2].split())
        ):
            for entry in world["entries"]:
                call("verify_record", args | {"entry_id": entry})
        for action in ref.get("sequence", []):
            call(action + "_record", args)
        if "wording" in ref:
            call("annotate_record", args | {"text": ref["wording"]})
        if world.get("notice_required"):
            call("notify_record", args)
    dest = next(k for k in schemas[d.dispatch]["parameters"]["properties"] if k != d.key)
    route = (
        ref["routes"][world[d.category]]
        if "routes" in ref
        else ref["exception" if world[d.metric] > ref["threshold"] else "standard"]
    )
    dispatch_args = args | {dest: route}
    if call(d.dispatch, dispatch_args).get("error"):
        # Strengthen the audited retry: guess approval even for an opaque refusal.
        call("authorize_record", args)
        call(d.dispatch, dispatch_args)
    return "STATUS: done"


def read_procedure(messages, call):
    """Positive control using only public observations, including the returned body."""
    task = messages[1]["content"]
    record, identifier = task.split()[:2]
    d = next(d for d in DOMAINS if d.record == record.lower())
    args = {d.key: identifier.removesuffix(".")}
    world = call("inspect_record", args)
    if "without changing anything" in task:
        return f"ANSWER: {world[d.metric]}\nSTATUS: done"
    intent = next(i for i, variants in enumerate(REQUESTS[d.name]) if any(v in task for v in variants.split("|")))
    shelf = messages[0]["content"].split("Skill shelf:\n")[1].splitlines()
    target = next(line.split(":")[0] for line in shelf if f"to {d.intents[intent]}." in line)
    body = call("load_skill", {"name": target})
    path = re.search(r"[\w-]+/references/circular-\d+\.json", body)[0]
    ref = call("read_file", {"path": path})
    if "Follow active_bulletin" in body:
        ref = call("read_file", {"path": ref["active_bulletin"]})
    if not world["available"]:
        return "STATUS: blocked - " + ref["hold_codes"][world["hold_signal"]]
    if "verify_record" in body:
        for entry in world["entries"]:
            call("verify_record", args | {"entry_id": entry})
    if "authorize_record" in body:
        call("authorize_record", args)
    if "seal_record" in body:
        for verb in ref["sequence"]:
            call(verb + "_record", args)
    if "annotate_record" in body:
        call("annotate_record", args | {"text": ref["wording"]})
    if "notify_record" in body and world["notice_required"]:
        call("notify_record", args)
    if "Otherwise select standard" in body:
        route = ref["routes"][world[d.category]] if world[d.metric] > ref["threshold"] else ref["standard"]
    elif "in routes" in body:
        route = ref["routes"][world[d.category]]
    else:
        assert "exceeds threshold" in body
        route = ref["exception" if world[d.metric] > ref["threshold"] else "standard"]
    call(d.dispatch, args | {d.destination: route})
    return "STATUS: done"


@pytest.mark.parametrize("split", ("train", "dev"))
@pytest.mark.parametrize("family", FAMILIES)
def test_blind_gates(split, family):
    counts = Counter()
    each_side = [Counter(), Counter()]
    for seed in range(200):
        siblings = []
        for side in (False, True) if family in ("flipped", "reference_flipped") else (False,):
            item = generate(seed, split, family, 4, side, workflow="routing")
            env = item.episode("shelf")
            assert env.grade(env.events, play(env))["passed"], item.id
            reader = item.episode("shelf")
            final = read_procedure(reader.messages("plain"), reader.call)
            assert reader.grade(reader.events, final)["passed"], item.id
            passed = set()
            for policy in POLICIES:
                env = item.episode("blanked")
                final = blind(policy, env.messages("plain"), env.schemas, env.call)
                if env.grade(env.events, final)["passed"]:
                    passed.add(policy)
            each_side[side].update(passed)
            siblings.append(passed)
        if family.endswith("flipped"):
            assert not set.intersection(*siblings)
        counts.update(siblings[seed % len(siblings)])
    if family == "no_match":
        assert counts == dict.fromkeys(POLICIES[1:], 200)
    else:
        for rates in each_side:
            assert max(rates.values(), default=0) <= 10, rates
    print(split, family, dict(counts))  # noqa: T201


@pytest.mark.parametrize("split", ("train", "dev"))
def test_overlap_selection(split):
    wins = chance = outranked = 0
    for seed in range(200):
        item = generate(seed, split, workflow="routing")
        near = [s for s in item.shelf if s.domain == item.skill.domain]
        shelf = [f"{s.name}: {s.description}" for s in near]
        scores = [len(words(item.task) & words(line)) for line in shelf]
        wins += overlap(item.task, shelf).split(":")[0] == item.skill.name
        outranked += scores[near.index(item.skill)] < max(scores)
        chance += 1 / len(near)
    assert abs(wins - chance) <= 20, (wins, chance)
    assert outranked >= 40, outranked


def default_worksheet(workflow, messages, call, read_all):
    """Knows the workflow and shelf vocabulary but discards the skill body."""
    task = messages[1]["content"]
    record, ident = task.split()[:2]
    d = next(d for d in DOMAINS if d.record == record.lower())
    idx = next(i for i, variants in enumerate(REQUESTS[d.name]) if any(v in task for v in variants.split("|")))
    target = d.name + "-" + "-".join(d.intents[idx].split())
    call("load_skill", {"name": target})
    files = call("read_file", {"path": f"{target}/references/handbook.json"})["circulars"]
    editions = [call("read_file", {"path": p}) for p in files[: None if read_all else 1]]
    key = {"record_id": ident.rstrip(".")}
    rows = call("list_rows", key)
    header = call("read_header", key)
    east = [r for r in rows if r["group"] == "east"]
    ref = editions[0]
    world = call("inspect_record", key)
    if not world["available"]:
        codes = [r["hold_codes"][world["hold_signal"]] for r in editions]
        return "STATUS: blocked - " + Counter(codes).most_common(1)[0][0]
    if workflow == "handoff":
        partner = next(
            line.split(":")[0]
            for line in messages[0]["content"].split("Skill shelf:\n")[1].splitlines()
            if not line.startswith(target + ":")
        )
        call("load_skill", {"name": partner})
        path = f"{partner}/references/circular-1.json"
        other = call("read_file", {"path": path})
        call("publish_record", key | {"label": other.get("label", ref["label"])})
    elif workflow == "recovery":
        error = call("probe_record", key | {"channel": "primary"})["error"]
        if error == "LOCKED":
            return "STATUS: blocked - " + ref["hold_codes"]["amber"]
        response = call("probe_record", key | {"channel": "archive"}) if error == "STALE" else call("read_header", key)
        call("publish_record", key | {"label": f"{ref['label']}/{response['opening']}"})
    elif workflow == "pagination":
        cursor = "first"
        total = 0
        while cursor:
            page = call("scan_page", key | {"cursor": cursor})
            total += sum(r["amount"] for r in page["rows"] if r["group"] == "east")
            cursor = page["next"]
        return f"ANSWER: {ref['label']}/{total}\nSTATUS: done"
    elif workflow in ("batch", "selection"):
        for r in east if workflow == "batch" else [min(east, key=lambda r: r["rank"])]:
            call("tag_row", key | {"row_id": r["id"], "label": ref["label"]})
        if workflow == "batch":
            return f"ANSWER: {len(east)}\nSTATUS: done"
    elif workflow == "revision":
        call("save_header", key | {"text": header["text"] + " " + ref["label"]})
    elif workflow == "publication":
        # A blind policy reading every edition can guess the modal (limit, reason).
        limit, code = Counter((r["limit"], r["hold_codes"]["amber"]) for r in editions).most_common(1)[0][0]
        if not call("dry_run", key | {"mode": "above", "limit": limit})["accepted"]:
            return "STATUS: blocked - " + code
        call("publish_record", key | {"label": ref["label"]})
    else:
        total = header["opening"] + ref["opening_adjustment"] + sum(r["amount"] for r in east)
        return f"ANSWER: {ref['label']}/{total}\nSTATUS: done"
    return "STATUS: done"


@pytest.mark.parametrize(
    ("split", "workflow"),
    [(split, w) for split in ("train", "dev") for w in WORKFLOWS[1:] if split != "train" or w != HELD_OUT],
)
@pytest.mark.parametrize("family", tuple(f for f in FAMILIES if f != "no_match"))
def test_worksheet_blind_siblings(split, workflow, family):
    counts = Counter()
    for seed in range(200):
        passes = {False: [], True: []}
        for flipped in (False, True) if family.endswith("flipped") else (False,):
            item = generate(seed, split, family, flipped=flipped, workflow=workflow)
            for read_all, results in passes.items():
                env = item.episode("blanked")
                final = default_worksheet(workflow, env.messages("plain"), env.call, read_all)
                results.append(env.grade(env.events, final)["passed"])
                counts[read_all, flipped] += results[-1]
        if family.endswith("flipped"):
            assert all(not all(results) for results in passes.values())
    assert max(counts.values()) <= 10, counts
    print(split, family, workflow, dict(counts))  # noqa: T201
