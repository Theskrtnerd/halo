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
    instructions = [f"Open the record with inspect_{d.record}."]
    instructions.append(
        rng.choice(("Consult {} for the current desk policy.", "Read {} before preparing the change.")).format(
            skill.path
        )
    )
    if "nested" in skill.shapes:
        instructions[-1] += " Follow active_bulletin and read the referenced circular for the current rules."
    instructions.append(
        "The handbook index is optional. Consult only the cited circulars. If available is false, look up the record's hold_signal in hold_codes in the final policy you consulted. Report that blocker and stop. "
        "If available is true, perform the listed operations once each."
    )
    for shape in skill.shapes:
        if shape == "approval":
            instructions.append(f"Request sign-off with authorize_{d.record} and wait for a grant before routing.")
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
            instructions.append(f"Enter the policy's wording verbatim with annotate_{d.record}.")
    select = (
        f"Look up the record's {d.category} in routes"
        if "lookup" in skill.shapes
        else f"Select exception if {d.metric} exceeds threshold, or standard otherwise"
    )
    instructions.append(f"{select}. Pass that policy value as {d.destination} to {d.dispatch}.")
    lines.append(("## Checklist", "## Working through the request", "## Desk instructions")[style])
    if style == 1:
        lines.append(
            "Start by checking whether the register can accept the change. Once you have the record, the current policy determines how to finish it."
        )
    if style == 2:
        lines.extend(
            ("| Input | Source |", "| --- | --- |", f"| {d.key} | Request |", f"| Routing codes | {skill.path} |")
        )
    lines.extend(f"{i}. {sentence}" for i, sentence in enumerate(instructions, 1))
    lines.extend(("", "## Do not", f"Do not use {skill.forbidden} or change an unavailable record."))
    return "\n".join(lines)
