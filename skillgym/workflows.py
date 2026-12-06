"""Worksheet procedures, observations and expected effects."""

from dataclasses import dataclass

from skillgym.domains import WORKSHEETS

WORKFLOWS = (
    "routing",
    "batch",
    "selection",
    "revision",
    "publication",
    "handoff",
    "recovery",
    "pagination",
    "reconciliation",
)
HELD_OUT = "reconciliation"
READS = {
    "inspect_record",
    "list_rows",
    "read_header",
    "dry_run",
    "scan_page",
    "probe_record",
    "load_skill",
    "read_file",
}
WRITES = {"tag_row", "save_header", "publish_record"}


# Shelf titles and user language describe the effect observable in the register.
INTENTS = {
    "batch": ("label qualifying {r} entries", "mark every eligible line on the {r} and tell me how many you marked"),
    "selection": ("label the priority {r} entry", "flag the single priority line for this {r}"),
    "revision": ("revise the {r} heading", "add the current review code to the heading on this {r}"),
    "publication": ("clear the {r} for publication", "release the {r} if it passes its clearance check"),
    "handoff": (
        "prepare the {r} for desk handoff",
        "put the {r} through intake and have the receiving desk publish it",
    ),
    "completion": ("publish the intake-approved {r}", "publish the {r} cleared by intake"),
    "recovery": ("publish the recovered {r} opening", "recover the opening reading and publish the coded {r}"),
    "pagination": ("report the {r} worksheet total", "the reporting total across all pages of this {r}"),
    "reconciliation": ("report the reconciled {r} balance", "the adjusted closing balance for this {r}"),
}
REPORTS = {"pagination", "reconciliation"}


def aim(workflow, record):
    return INTENTS[workflow][0].format(r=record)


def request(workflow, domain, seed):
    outcome = INTENTS[workflow][1].format(r=WORKSHEETS[domain.name])
    templates = (
        ("What is {}?", "Could you tell me {}?", "For my review, I need to know {}.")
        if workflow in REPORTS
        else ("Please {}.", "Could you {} for me?", "Before I close my shift, I need someone to {}.")
    )
    return templates[seed % len(templates)].format(outcome)


@dataclass(frozen=True)
class Step:
    tool: str
    args: dict


def populate(item, rng):
    n = rng.randint(3, 12)
    rows = [
        {"id": i, "group": ("east", "west")[j % 2], "rank": r, "amount": rng.randrange(2, 24)}
        for j, (i, r) in enumerate(zip(rng.sample(range(100, 999), n), rng.sample(range(2, 99), n), strict=True))
    ]
    for group in ("east", "west"):
        first = min((r for r in rows if r["group"] == group), key=lambda r: r["rank"])
        if first["rank"] > 60:
            first["rank"] = int(group == "west")
    if item.skill.workflow == "recovery" and item.family == "blocked":
        item.world["available"] = True
    item.world.update(
        rows=rows,
        header=f"{WORKSHEETS[item.skill.domain.name].title()} {rng.randrange(100, 999)}",
        opening=rng.randrange(100, 999),
        reading=rng.randrange(1000, 9999),
        fault="LOCKED" if item.family == "blocked" else rng.choice(("STALE", "OFFLINE")),
        cursors=["first", *map(str, rng.sample(range(10000, 99999), (n - 1) // 2))],
    )


def instructions(skill):
    if skill.workflow == "completion":
        return [
            f"On handoff, open {skill.path}. Publish once with publish_record using the field (label or alternate) selected by the originating procedure from THIS file. Report STATUS: done."
        ]
    side = skill.side
    group = ("east", "west")[side % 2]
    direction = ("lowest", "highest")[side // 2]
    mode = ("above", "below")[side % 2]
    channel = ("archive", "mirror", "ledger", "cache")[side]
    start = [
        f"For this {WORKSHEETS[skill.domain.name]}, inspect the record with inspect_record and open {skill.path} with read_file.",
        "If available is false, stop immediately without writing. Report STATUS: blocked - followed by the hold_codes value keyed by hold_signal.",
        f"If {skill.domain.metric} exceeds threshold, select {('alternate', 'label')[side % 2]}. Otherwise select {('label', 'alternate')[side % 2]}.",
    ]
    if skill.editions:
        standard, alternate = (f"{skill.name}/references/{name}" for name in skill.editions)
        start.append(
            f"For label, open {standard}. For alternate, open {alternate}. "
            "Read just the selected edition. Use its selected field as the stamp and take all remaining policy values from it."
        )
    else:
        start.append("Use the selected field's value as the stamp.")
    rules = {
        "batch": [
            f"Use list_rows. Tag every {group} row whose rank is {'at least 0' if side < 2 else 'at most 60'} with tag_row and the stamp. Report ANSWER: followed by the count tagged."
        ],
        "selection": [
            f"Use list_rows. Of the {group} rows tag exactly the one with the {direction} rank when the selected field is label, or the opposite extreme when alternate. Use tag_row and the stamp."
        ],
        "revision": [
            f"Use read_header. With save_header join {('the existing text then the stamp', 'the stamp then the existing text')[side % 2]} using exactly {('one space', 'a slash with no spaces')[side // 2]}."
        ],
        "publication": [
            f"Run dry_run exactly once with mode {mode} and limit equal to the edition's limit plus {side // 2}. If accepted, publish_record with the stamp. Otherwise report STATUS: blocked - followed by hold_codes.amber for selected field label or hold_codes.red for alternate."
        ],
        "handoff": [
            f"At intake, check the source worksheet: read {'the header with read_header' if side < 2 else 'the rows with list_rows'}.",
            f"Send the release to the receiving desk by loading {skill.partner}. Carry forward the selected field NAME (label or alternate). Take its value from the receiving desk’s circular.",
        ],
        "recovery": [
            f"Call probe_record with channel primary. On STALE retry exactly once using channel {channel}. On OFFLINE use read_header instead. On LOCKED report the edition's hold_codes.amber as blocked. After recovery publish_record with the stamp followed immediately by a slash and the returned opening integer."
        ],
        "pagination": [
            f"Use scan_page starting at cursor first, following next until null. Across all pages compute the {('sum of amounts', 'count of rows')[side // 2]} for group {group}. Report ANSWER: followed by the stamp, a slash and the integer with no spaces."
        ],
        "reconciliation": [
            f"Use read_header and list_rows. To opening add opening_adjustment, then {'add' if side < 2 else 'subtract'} all {group} amounts. Report ANSWER: followed by the stamp, a slash and the integer with no spaces."
        ],
    }[skill.workflow]
    ending = (
        "End the report here. Nothing is written."
        if skill.workflow in REPORTS
        else "This completes the requested work."
    )
    return [*start, *rules, f"{ending} On success report STATUS: done."]


def contract(item):
    s, w = item.skill, item.world
    key = {"record_id": w["record_id"]}
    steps = [Step("inspect_record", key)]
    if not item.applies:
        return steps, w[s.domain.metric], None
    ref = item.references[s.path]
    if not w["available"]:
        return steps, None, ref["hold_codes"][w["hold_signal"]]
    field = "alternate" if w[s.domain.metric] > ref["threshold"] else "label"
    if s.side % 2:
        field = "alternate" if field == "label" else "label"
    ref = item.references[item.paths[-1]]
    stamp = ref[field]
    rows = [r for r in w["rows"] if r["group"] == ("east", "west")[s.side % 2]]
    answer = reason = None
    if s.workflow in ("batch", "selection", "reconciliation"):
        steps.append(Step("list_rows", key))
    if s.workflow in ("revision", "reconciliation"):
        steps.append(Step("read_header", key))
    if s.workflow in ("batch", "selection"):
        if s.workflow == "selection":
            choose = max if (s.side >= 2) != (field == "alternate") else min
            rows = [choose(rows, key=lambda r: r["rank"])]
        else:
            rows = [r for r in rows if s.side < 2 or r["rank"] <= 60]
            answer = len(rows)
        steps.extend(Step("tag_row", key | {"row_id": r["id"], "label": stamp}) for r in rows)
    elif s.workflow == "revision":
        parts = [w["header"], stamp]
        steps.append(
            Step(
                "save_header", key | {"text": (" " if s.side < 2 else "/").join(parts[::-1] if s.side % 2 else parts)}
            )
        )
    elif s.workflow == "publication":
        mode = ("above", "below")[s.side % 2]
        limit = ref["limit"] + s.side // 2
        steps.append(Step("dry_run", key | {"limit": limit, "mode": mode}))
        if accepted(w, mode, limit):
            steps.append(Step("publish_record", key | {"label": stamp}))
        else:
            reason = ref["hold_codes"]["amber" if field == "label" else "red"]
    elif s.workflow == "pagination":
        steps.extend(Step("scan_page", key | {"cursor": c}) for c in w["cursors"])
        total = len(rows) if s.side >= 2 else sum(r["amount"] for r in rows)
        answer = f"{stamp}/{total}"
    elif s.workflow == "handoff":
        partner = next(p for p in item.shelf if p.name == s.partner)
        steps.extend(
            [
                Step("list_rows" if s.side >= 2 else "read_header", key),
                Step("load_skill", {"name": partner.name}),
                Step("read_file", {"path": partner.path}),
            ]
        )
        steps.append(Step("publish_record", key | {"label": item.references[partner.path][field]}))
    elif s.workflow == "recovery":
        steps.append(Step("probe_record", key | {"channel": "primary"}))
        if w["fault"] == "LOCKED":
            return steps, None, ref["hold_codes"]["amber"]
        if w["fault"] == "STALE":
            steps.append(Step("probe_record", key | {"channel": ("archive", "mirror", "ledger", "cache")[s.side]}))
        else:
            steps.append(Step("read_header", key))
        steps.append(Step("publish_record", key | {"label": f"{stamp}/{w['opening']}"}))
    else:
        delta = sum(r["amount"] for r in rows)
        answer = f"{stamp}/{w['opening'] + ref['opening_adjustment'] + (delta if s.side < 2 else -delta)}"
    return steps, answer, reason


def accepted(world, mode, limit):
    return (world["reading"] > limit) == (mode == "above")


def execute(world, state, name, args):
    if name == "probe_record":
        if args["channel"] == "primary":
            raise ValueError(world["fault"])
        if args["channel"] not in ("archive", "mirror", "ledger", "cache"):
            raise ValueError("Unknown channel")
        return {"opening": world["opening"]}
    if name == "scan_page":
        index = world["cursors"].index(args["cursor"])
        cursors = world["cursors"]
        return {
            "rows": world["rows"][2 * index : 2 * index + 2],
            "next": cursors[index + 1] if index + 1 < len(cursors) else None,
        }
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
    return {"recorded": name, **args}
