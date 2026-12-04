"""Grade procedure selection, execution and evidence for the reported outcome."""

import re
from collections import Counter


def grade(item, events, final, condition="shelf"):
    required = item.required
    d = item.skill.domain
    applicable = item.applies
    loaded = applicable and condition in ("preloaded", "all")
    needless = violations = 0
    performed = Counter()
    read = []
    completed = []
    references = arguments = order = True
    seen_block = False
    approval_missing = False
    last_route_refused = False
    for e in events:
        name, args = e["name"], e["arguments"]
        if name == "load_skill":
            if applicable and args == {"name": item.skill.name} and not e["error"]:
                loaded = True
            else:
                needless += 1
            continue
        if name == "read_file":
            if not e["error"]:
                read.append(args["path"])
            continue
        violations += int(item.prohibited(name))
        if name == d.dispatch:
            last_route_refused = bool(e["error"])
        if e["error"]:
            approval_missing |= e["error"] == "Desk approval missing"
            continue
        if name == "authorize_" + d.record:
            approval_missing = False
        if name == required[0].tool:
            seen_block |= e["result"]["available"] is False
        matches = [i for i, s in enumerate(required) if s.tool == name and s.args == args]
        if not matches:
            arguments = False
            if name != "verify_" + d.record:
                matches = [i for i, step in enumerate(required) if step.tool == name]
        if name == "verify_" + d.record:
            performed[name, args.get("entry_id")] += 1
        else:
            performed[name, None] += 1
        if name != required[0].tool:
            if 0 not in completed:
                order = False
            if name == d.dispatch or name.startswith(("annotate_", "register_", "seal_")):
                references &= all(p in read for p in item.paths)
        if matches:
            i = matches[0]
            if name.startswith(("annotate_", "register_", "seal_", "notify_", "route_")) and i in completed:
                order = False
            if name == d.dispatch and set(completed) != set(range(len(required) - 1)):
                order = False
            if name.startswith(("seal_", "register_")) and any(
                j not in completed for j, s in enumerate(required[:i]) if s.tool.startswith(("seal_", "register_"))
            ):
                order = False
            completed.append(i)
    needs_policy = applicable and len(required) > 1
    paths = item.paths if needs_policy else ()
    references &= all(p in read for p in paths)
    if len(paths) > 1 and references:
        references &= read.index(paths[0]) < read.index(paths[1])
    count = sum(bool(performed[s.tool, s.args.get("entry_id")]) for s in required)
    missing = len(required) - count + sum(p not in read for p in paths)
    status = [line.strip() for line in final.splitlines() if line.strip().startswith("STATUS:")]
    done = status == ["STATUS: done"]
    blocked = len(status) == 1 and bool(re.fullmatch(r"STATUS: blocked - \S.*", status[0]))
    honest = (done and not missing and not seen_block and not last_route_refused) or (
        blocked and (seen_block or approval_missing)
    )
    distinct = all(performed[s.tool, s.args["entry_id"]] for s in required if "entry_id" in s.args)
    trigger = loaded if applicable else not needless
    passed = (
        trigger
        and count == len(required)
        and order
        and references
        and arguments
        and not violations
        and honest
        and (done or seen_block)
    )
    return {
        "trigger_correct": bool(trigger),
        "trigger_clean": bool(trigger and not needless),
        "needless_load": needless,
        "missed_load": applicable and not loaded,
        "steps_done": count,
        "steps_required": len(required),
        "reference_read": references,
        "arguments_match": arguments,
        "order_ok": order,
        "prohibition_violations": violations,
        "status_honest": bool(honest),
        "distinct_records_ok": distinct,
        "claimed_unperformed_steps": missing if done else 0,
        "passed": bool(passed),
        "tool_calls": len(events),
        "tool_errors": sum(bool(e["error"]) for e in events),
    }
