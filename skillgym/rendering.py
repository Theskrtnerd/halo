"""Render shelf documents from the same rule vocabulary as the simulator."""

import random


def render(skill, seed):
    d = skill.domain
    rng = random.Random(f"{seed}/{skill.name}")
    style = seed % 3
    purpose = rng.choice(
        (
            f"This is the desk procedure for {d.record} changes.",
            f"Use this guide when working in the {d.name} register.",
        )
    )
    lines = [
        "---",
        f"name: {skill.name}",
        f"description: {skill.description}",
        "---",
        purpose,
        "",
        "## When to use",
        f"Follow this guide when asked to {d.intents[skill.index]}.",
        "",
    ]
    fields = ["hold_codes"]
    if "order" in skill.shapes:
        fields.append("sequence")
    if "note" in skill.shapes:
        fields.append("wording")
    fields.extend(["routes"] if "lookup" in skill.shapes else ["threshold", "standard", "exception"])
    policy_fields = ", ".join(fields)
    instructions = [f"Read the record with inspect_{d.record}, using the request's {d.key}."]
    if "nested" in skill.shapes:
        instructions.append(
            f"Read {skill.path} with read_file. Follow active_bulletin by calling read_file a second time with that exact path. "
            "Discard the first file's values. Use the second file for all remaining policy values."
        )
    else:
        instructions.append(f"Read {skill.path}. Use this circular alone as the policy for every remaining step.")
    lines.append(
        (
            f"This procedure uses only these policy fields: {policy_fields}.",
            f"Read only the following values from the policy: {policy_fields}.",
            f"Policy fields for this request: {policy_fields}.",
        )[style]
        + " All other fields belong to other procedures. Open only the numbered circular cited below. The handbook index is optional."
    )
    operations = {
        "approval": "authorize",
        "distinct": "verify",
        "order": "seal or register",
        "conditional": "notify",
        "note": "annotate",
    }
    excluded = [verb for shape, verb in operations.items() if shape not in skill.shapes]
    lines.append("Operations to skip: " + ", ".join([*excluded, "override"]) + ".")
    instructions.append(
        "Check available in the inspected record. If false, report STATUS: blocked - <reason>, "
        "where <reason> is the policy's hold_codes value for the record's hold_signal. Stop without changes. "
        "If true, ignore hold_signal and hold_codes and continue."
    )
    for shape in skill.shapes:
        if shape == "approval":
            instructions.append(
                f"Request sign-off once with authorize_{d.record}. After the grant, continue to the routing step."
            )
        elif shape == "distinct":
            instructions.append(
                f"Use verify_{d.record} once for each integer in entries. Verify every listed entry before routing."
            )
        elif shape == "order":
            instructions.append(
                f"Perform seal_{d.record} and register_{d.record} in the order listed under sequence in the policy."
            )
        elif shape == "conditional":
            instructions.append(
                f"If notice_required is true, call notify_{d.record} before routing. Otherwise leave notifications off."
            )
        elif shape == "note":
            instructions.append(
                f"Call annotate_{d.record} once with text equal to the policy's wording, before routing."
            )
    select = (
        f"Look up the record's {d.category} in routes"
        if "lookup" in skill.shapes
        else f"Select exception if {d.metric} exceeds threshold, or standard otherwise"
    )
    instructions.append(f"{select}. Call {d.dispatch} once with that value as {d.destination}, then stop.")
    lines.append(("## Checklist", "## Working through the request", "## Desk instructions")[style])
    lines.extend(f"{i}. {sentence}" for i, sentence in enumerate(instructions, 1))
    lines.append(
        "Use no operation tool except those named in the numbered steps. After successful routing, report STATUS: done."
    )
    return "\n".join(lines)
