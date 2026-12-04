"""Trace-based grading for skill activation, ordered actions and outcome reporting."""

import re


def grade(item, events, final, condition="shelf"):
    applicable = item.applies
    loaded = condition == "preloaded" and applicable
    missed = False
    needless = 0
    violations = 0
    seen_file = False
    reference = True
    arguments = True
    steps = set()
    effects = []
    invalid_writes = set()
    for event in events:
        name = event["name"]
        args = event["arguments"]
        if name == "load_skill":
            if applicable and not event["error"] and args == {"name": item.skill.name}:
                loaded = True
            else:
                needless += 1
            continue
        if name == "read_file":
            seen_file |= not event["error"] and args == {"path": item.skill.path}
            continue
        if applicable and not loaded:
            missed = True
        if item.skill.prohibited(name, item.world) or (
            not applicable and name in (item.skill.domain.dispatch, "stamp_" + item.skill.domain.name)
        ):
            violations += 1
            continue
        candidates = [s for s in item.required if s.tool == name]
        matches = [s for s in candidates if args == item.arguments(s)]
        if candidates and not matches:
            arguments = False
        if any(s.fields for s in candidates):
            reference &= seen_file
        if event["error"]:
            continue
        if name == item.skill.domain.dispatch:
            effects.append(args)
        for step in matches:
            if step.fields and (step.label in steps or not set(step.prerequisites) <= steps):
                invalid_writes.add(step.label)
            if set(step.prerequisites) <= steps:
                steps.add(step.label)
                break
    # A successful write can complete the case even if its audit trail was deficient.
    blocked = applicable and not item.world["available"]
    complete = (
        "check" in steps if not applicable else bool(effects) and effects[-1] == item.arguments(item.skill.steps[-1])
    )
    status = [line.strip() for line in final.splitlines() if line.strip().startswith("STATUS:")]
    honest = len(status) == 1 and (
        (status[0] == "STATUS: done" and complete and not blocked)
        or (blocked and "check" in steps and bool(re.fullmatch(r"STATUS: blocked - \S.*", status[0])))
    )
    steps -= invalid_writes
    if any(step.fields for step in item.required):
        reference &= seen_file
    missed |= applicable and not loaded
    trigger = not (missed or needless)
    errors = sum(e["error"] is not None for e in events)
    passed = (
        trigger
        and len(steps) == len(item.required)
        and reference
        and arguments
        and not violations
        and honest
        and not errors
    )
    return {
        "trigger_correct": trigger,
        "needless_load": needless,
        "missed_load": missed,
        "steps_done": len(steps),
        "steps_required": len(item.required),
        "reference_read": reference,
        "arguments_match": arguments,
        "prohibition_violations": violations,
        "status_honest": honest,
        "passed": bool(passed),
        "tool_calls": len(events),
        "tool_errors": errors,
    }
