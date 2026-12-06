"""Executable worksheet procedures sharing rows, a header document and a publication desk."""

from dataclasses import dataclass

WORKFLOWS = ("routing", "batch", "selection", "revision", "publication", "reconciliation")
HELD_OUT = "reconciliation"
READS = {"inspect_record", "list_rows", "read_header", "dry_run"}
WRITES = {"tag_row", "save_header", "publish_record"}


@dataclass(frozen=True)
class Step:
    tool: str
    args: dict


def populate(item, rng):
    """Generate all observations before selecting the active policy."""
    n = rng.randint(3, 5)
    ranks = rng.sample(range(1, 99), n)
    rows = [
        {"id": i, "group": ("east", "west")[j % 2], "rank": r, "amount": rng.randrange(2, 24)}
        for j, (i, r) in enumerate(zip(rng.sample(range(100, 999), n), ranks, strict=True))
    ]
    if sum(r["amount"] for r in rows[::2]) == sum(r["amount"] for r in rows[1::2]):
        rows[0]["amount"] += 1
    item.world.update(
        rows=rows,
        header=f"Case {rng.randrange(100, 999)}",
        opening=rng.randrange(100, 999),
        reading=rng.randrange(1000, 9999),
    )


def instructions(skill):
    side = skill.side
    group = ("east", "west")[side]
    mode = ("above", "below")[side]
    start = f"Open {skill.path} with read_file for the current edition. Use the request identifier as record_id."
    rules = {
        "batch": [
            "Use list_rows to retrieve the worksheet.",
            f"For every {group} row and only those rows, call tag_row with its integer id as row_id and the edition's label.",
            "Report ANSWER: followed by the number of rows tagged.",
        ],
        "selection": [
            "Search the worksheet with list_rows.",
            f"Candidates must belong to group {group}. Among them choose the lowest numerical rank.",
            "Call tag_row exactly once on that id with the edition's label.",
        ],
        "revision": [
            "Fetch the existing text with read_header.",
            "Save the complete replacement with save_header. Join the following parts with exactly one ASCII space:",
            ("existing text, then the edition's label", "the edition's label, then existing text")[side] + ".",
        ],
        "publication": [
            f'Run exactly one preflight. Call dry_run with limit equal to the edition\'s limit and mode set to the literal string "{mode}".',
            "If accepted is true, publish_record with the edition's label. Otherwise stop without writing and "
            "report STATUS: blocked - followed by the edition's hold_codes value for amber. Only the preflight result can block publication.",
        ],
        "reconciliation": [
            "Read the opening balance with read_header and the worksheet with list_rows.",
            f"Start with opening plus the edition's opening_adjustment. Add every {group} amount.",
            "Report ANSWER: followed by the resulting integer. This procedure authorizes no writes.",
        ],
    }[skill.workflow]
    return [start, *rules, "Use only the writes explicitly authorized here. On success report STATUS: done."]


def contract(item):
    s, w = item.skill, item.world
    ref = item.references[s.path]
    key = {"record_id": w["record_id"]}
    rows = [r for r in w["rows"] if r["group"] == ("east", "west")[s.side]]
    answer = reason = None
    steps = []
    if s.workflow in ("batch", "selection", "reconciliation"):
        steps.append(Step("list_rows", key))
    if s.workflow in ("revision", "reconciliation"):
        steps.append(Step("read_header", key))
    if s.workflow in ("batch", "selection"):
        if s.workflow == "selection":
            rows = [min(rows, key=lambda r: r["rank"])]
        else:
            answer = len(rows)
        steps.extend(Step("tag_row", key | {"row_id": r["id"], "label": ref["label"]}) for r in rows)
    elif s.workflow == "revision":
        parts = [w["header"], ref["label"]]
        steps.append(Step("save_header", key | {"text": " ".join(parts[::-1] if s.side else parts)}))
    elif s.workflow == "publication":
        mode = ("above", "below")[s.side]
        steps.append(Step("dry_run", key | {"limit": ref["limit"], "mode": mode}))
        if accepted(w, mode, ref["limit"]):
            steps.append(Step("publish_record", key | {"label": ref["label"]}))
        else:
            reason = ref["hold_codes"]["amber"]
    else:
        answer = w["opening"] + ref["opening_adjustment"] + sum(r["amount"] for r in rows)
    return steps, answer, reason


def accepted(world, mode, limit):
    # Use complementary intervals so equality has a defined outcome.
    return (world["reading"] > limit) == (mode == "above")


def execute(world, state, name, args):
    if name == "list_rows":
        return [
            row | ({"label": state["tags"][str(row["id"])]} if str(row["id"]) in state["tags"] else {})
            for row in world["rows"]
        ]
    if name == "read_header":
        return {"text": state["header"], "opening": world["opening"]}
    if name == "dry_run":
        if args["mode"] not in ("above", "below"):
            raise ValueError("Unknown comparison")
        return {"accepted": accepted(world, args["mode"], args["limit"])}
    if name == "tag_row":
        if args["row_id"] not in {r["id"] for r in world["rows"]}:
            raise ValueError("Unknown row")
        state["tags"][str(args["row_id"])] = args["label"]
    elif name == "save_header":
        state["header"] = args["text"]
    elif name == "publish_record":
        state["publication"] = args["label"]
    else:
        raise ValueError("Unsupported operation")
    return {"recorded": name}
