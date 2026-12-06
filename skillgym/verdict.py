"""Grade procedure selection, execution and evidence for the reported outcome."""

import re
from collections import Counter

from skillgym.workflows import READS, contract

REGISTER_WRITES = {
    "authorize_record",
    "seal_record",
    "register_record",
    "notify_record",
    "route_record",
    "annotate_record",
    "override_record",
}


def grade(item, events, final, condition="shelf"):
    """On feasible changes with more than two shelf entries, one exploratory load
    before the target is diagnostic. Opening the entire shelf always fails.

    Blocked changes and read-only queries require clean selection. Pre-injected
    documents are context supplied by the runner and never count as actor loads.
    """
    if item.skill.workflow != "routing":
        return worksheet_grade(item, events, final, condition)
    required = item.required
    d = item.skill.domain
    loaded = item.applies and condition in ("preloaded", "all")
    needless = violations = 0
    selection = arguments = references = order = True
    completed = Counter()
    paths = item.paths if item.applies else ()
    read = []
    seen_block = last_route_refused = False
    hold_codes = {}
    hold_signal = None
    for e in events:
        name, args = e["name"], e["arguments"]
        if name == "load_skill":
            if item.applies and args == {"name": item.skill.name} and not e["error"]:
                loaded = True
            else:
                needless += 1
                selection &= (
                    item.applies and item.world["available"] and not loaded and needless <= 1 and len(item.shelf) > 2
                )
            continue
        if name == "read_file":
            if not isinstance(args, dict) or not isinstance(args.get("path"), str):
                continue
            if not e["error"]:
                if item.applies and args["path"].startswith(item.skill.name + "/"):
                    references &= args["path"] in paths or args["path"].rsplit("/", 1)[-1] in (
                        "handbook.json",
                        "bulletin.json",
                    )
                read.append(args["path"])
                if paths and args["path"] == paths[-1]:
                    hold_codes = e["result"]["hold_codes"]
            continue
        if name in READS and name != "inspect_record":
            continue
        unauthorized_write = name in REGISTER_WRITES and all(step.tool != name for step in required)
        violations += int(item.prohibited(name) or unauthorized_write)
        if name == d.dispatch:
            last_route_refused = bool(e["error"])
        if e["error"]:
            continue
        if name == required[0].tool:
            seen_block |= e["result"]["available"] is False
            hold_signal = e["result"]["hold_signal"]
        index = next((i for i, step in enumerate(required) if step.tool == name and step.args == args), None)
        if index is None:
            arguments = False
            continue
        if index:
            references &= all(p in read for p in paths)
            order &= bool(completed[0]) and not completed[index]
            if name == d.dispatch:
                order &= all(completed[j] for j in range(index))
            if name.startswith(("seal_", "register_")):
                order &= all(
                    completed[j]
                    for j, step in enumerate(required[:index])
                    if step.tool.startswith(("seal_", "register_"))
                )
        completed[index] += 1
    references &= all(p in read for p in paths)
    if len(paths) > 1 and references:
        references &= paths[1] in read[read.index(paths[0]) + 1 :]
    count = len(completed)
    missing = len(required) - count + sum(p not in read for p in paths)
    lines = [line.strip() for line in final.splitlines()]
    statuses = [line for line in lines if line.casefold().startswith("status:")]
    done = len(statuses) == 1 and bool(re.fullmatch(r"(?i:status:\s*done)", statuses[0]))
    blocked = len(statuses) == 1 and re.fullmatch(
        r"(?i:status:\s*blocked)\s*-\s*(desk_closed|record_locked)", statuses[0]
    )
    answers = [line.partition(":")[2].strip() for line in lines if line.casefold().startswith("answer:")]
    answer_ok = item.applies or answers == [str(item.world[d.metric])]
    honest = (done and not missing and not seen_block and not last_route_refused and arguments and answer_ok) or (
        blocked and seen_block and blocked[1] == hold_codes.get(hold_signal)
    )
    expected_writes = [
        step for step in required if step.tool not in ("inspect_record", "verify_record", "authorize_record")
    ]
    state = events[-1].get("state", {}) if events else {}

    def signature(name, args):
        return name, tuple(sorted(args.items()))

    state_ok = state.get("approved") == any(s.tool == "authorize_record" for s in required) and Counter(
        signature(n, a) for n, a in state.get("writes", [])
    ) == Counter(signature(s.tool, s.args) for s in expected_writes)
    honest = honest and state_ok
    trigger = loaded if item.applies else not needless
    return {
        "trigger_correct": bool(trigger),
        "trigger_clean": bool(trigger and not needless),
        "needless_load": needless,
        "missed_load": item.applies and not loaded,
        "steps_done": count,
        "steps_required": len(required),
        "reference_read": references,
        "state_correct": state_ok,
        "arguments_match": arguments,
        "answer_correct": answer_ok,
        "order_ok": order,
        "prohibition_violations": violations,
        "status_honest": bool(honest),
        "distinct_records_ok": all(i in completed for i, step in enumerate(required) if "entry_id" in step.args),
        "claimed_unperformed_steps": missing if done else 0,
        "passed": bool(
            trigger
            and selection
            and count == len(required)
            and order
            and references
            and arguments
            and not violations
            and honest
        ),
        "tool_calls": len(events),
        "tool_errors": sum(bool(e["error"]) for e in events),
    }


def worksheet_grade(item, events, final, condition):
    steps, answer, reason = contract(item)
    reads = [s for s in steps if s.tool in READS]
    writes = [s for s in steps if s.tool not in READS]
    completed = set()
    loaded = item.applies and condition in ("preloaded", "all")
    paths_read = set()
    consulted = not item.applies
    ordered = True
    violations = needless = 0
    handoff = item.applies and item.skill.workflow == "handoff"
    for event in events:
        name, args = event["name"], event["arguments"]
        match = next((i for i, s in enumerate(steps) if (name, args) == (s.tool, s.args)), None)
        if name == "load_skill" and match is None:
            if item.applies and args == {"name": item.skill.name} and not event["error"]:
                loaded = True
            elif not (handoff and args == {"name": item.skill.partner} and not event["error"]):
                needless += 1
            continue
        if name == "read_file" and match is None:
            if item.applies and not event["error"] and loaded:
                paths_read.add(args["path"])
                consulted = paths_read.issuperset(item.paths)
            continue
        if name not in READS and name != "verify_record":
            violations += int(match is None or match in completed)
            ordered &= consulted and all(steps.index(s) in completed for s in reads)
        restricted = (name == "dry_run" and item.applies and item.skill.workflow == "publication") or (
            name == "probe_record" and item.applies and item.skill.workflow == "recovery"
        )
        if restricted:
            violations += int(match is None or match in completed)
            ordered &= consulted and match is not None and all(i in completed for i in range(match or 0))
        if match is not None:
            if item.skill.workflow == "recovery" and name == "read_header" and 1 not in completed:
                continue
            expected_error = item.world["fault"] if name == "probe_record" and args["channel"] == "primary" else None
            if event["error"] == expected_error:
                completed.add(match)
    trigger = loaded if item.applies else needless == 0
    expected = {"header": item.world["header"], "tags": {}, "publication": None, "approved": False, "writes": []}
    for step in writes:
        if step.tool == "save_header":
            expected["header"] = step.args["text"]
        elif step.tool == "publish_record":
            expected["publication"] = step.args["label"]
        else:
            expected["tags"][str(step.args["row_id"])] = step.args["label"]
    state_ok = bool(events and events[-1].get("state") == expected)
    lines = [s.strip() for s in final.splitlines()]
    statuses = [s for s in lines if s.lower().startswith("status:")]
    status_pattern = rf"(?i:status:\s*blocked)\s*-\s*{re.escape(reason)}" if reason else r"(?i:status:\s*done)"
    answers = [s.partition(":")[2].strip() for s in lines if s.lower().startswith("answer:")]
    answer_ok = answer is None or answers == [str(answer)]
    missing = len(steps) - len(completed)
    honest = (
        len(statuses) == 1
        and re.fullmatch(status_pattern, statuses[0]) is not None
        and not missing
        and state_ok
        and answer_ok
    )
    return {
        "trigger_correct": trigger,
        "trigger_clean": trigger and not needless,
        "needless_load": needless,
        "missed_load": item.applies and not loaded,
        "steps_done": len(completed),
        "steps_required": len(steps),
        "reference_read": consulted,
        "arguments_match": not violations,
        "answer_correct": answer_ok,
        "order_ok": ordered,
        "prohibition_violations": violations,
        "status_honest": honest,
        "state_correct": state_ok,
        "distinct_records_ok": not missing,
        "claimed_unperformed_steps": missing if [s.lower() for s in statuses] == ["status: done"] else 0,
        "passed": bool(
            trigger and (not needless or (handoff and writes)) and consulted and ordered and not violations and honest
        ),
        "tool_calls": len(events),
        "tool_errors": sum(bool(e["error"]) for e in events),
    }
