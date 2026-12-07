"""Fixed exclusions for the paired procedure-transfer experiment."""

import json

FOLDS = {
    "a": ("stock-replenishment", "repeat-reports", "starter-access", "variance-brief"),
    "b": ("extract-validation", "shift-handover", "agreement-review", "lead-routing"),
    "c": ("vendor-renewal", "balance-review", "support-escalation"),
    "all": (),
}
FAMILY_RECIPES = {
    f"family11_{fold}_{arm}": (fold, epochs, lr)
    for fold in FOLDS
    for arm, epochs, lr in (("default", 2, 1e-4), ("short", 1, 1e-4), ("low", 1, 2e-5))
}
DISTILLED_RECIPES = {f"deliberation_{fold}_{arm}": (fold, 2, 1e-4) for fold in FOLDS for arm in ("self", "mix")}
FAMILY_RECIPES.update(DISTILLED_RECIPES)


def exposes_held_out_procedure(row, excluded):
    """Shelf card titles are visible, while held-out procedures and references stay closed."""
    if not excluded or row.get("suite") != "desk":
        return False
    if row["family"] in excluded:
        return True
    for message in row["prompt"]:
        for call in message.get("tool_calls", ()):
            function = call["function"]
            args = json.loads(function["arguments"])
            if function["name"] == "load_skill" and args.get("name") in excluded:
                return True
            if function["name"] == "read_file" and any(
                args.get("path", "").startswith(f"/skills/{family}/") for family in excluded
            ):
                return True
        if message["role"] == "tool" and any(
            f"/skills/{family}/desk-note.md" in str(message.get("content")) for family in excluded
        ):
            return True
    return False
