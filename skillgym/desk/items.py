"""Seeded service-desk fixtures and decision cells."""

import json
import random
from dataclasses import dataclass

from skillgym.desk.desks import (
    EVAL_AMOUNT_OFFSET,
    EVAL_CASE_IDS,
    EVAL_ISSUE_IDS,
    HELD_OUT,
    PROCEDURES,
    limits,
    reference,
)
from skillgym.desk.episode import Episode
from skillgym.desk.eval_language import request_for
from skillgym.desk.guides import (
    ARCHIVE_GUIDES,
    CARDS,
    DISPOSITIONS,
    INCIDENT,
    INCIDENT_FAQ,
    INCIDENT_PROSE,
    ISSUE,
    ISSUE_CHECKLIST,
    ISSUE_FAQ,
    ISSUE_NOTE,
)
from skillgym.desk.handbook import BALANCES, LEADS
from skillgym.desk.workpapers import WORKPAPERS, workpaper_extract, workpaper_guide

FAMILIES = ("repeat-reports", "shift-handover", *PROCEDURES)
TRAIN_FAMILIES = tuple(f for f in FAMILIES if f not in HELD_OUT)
VERSION = "5.3.0"
CELLS = {
    **dict.fromkeys(PROCEDURES, ("routine", "boundary", "missing", "middle", "high", "lookup")),
    "repeat-reports": ("repeat", "multiple", "missing", "no-match", "existing", "lookup"),
    "shift-handover": ("threshold", "midnight", "missing", "below", "above", "lookup"),
}
TRAIN_REQUESTS = (
    (
        "Could you triage {id} for support? The reporter thinks someone has already seen this failure.",
        "Please put together the shift handover for {id}. The incoming engineer will pick it up from the incident.",
    ),
    (
        "I've picked up {id} in the support queue. Can you check whether the maintainers already have this report?",
        "The duty engineer is changing over at lunch. Please prepare the incident handover for {id} before then.",
    ),
)
STATIONS = {"train": "Harbor", "dev": "Alder", "test": "Ferry"}
OWNERS = {
    "train": ("Tavi Mere", "Dara Beck", "Alex Hill", "June Lang"),
    "dev": ("Ivo Fen", "Ada Mohr", "Kit Fox", "Nora Pine"),
    "test": ("Leni Wold", "Cam West", "Sam Lee", "Avril Dale"),
}


@dataclass(frozen=True)
class Item:
    seed: int
    split: str
    family: str
    flipped: bool

    @property
    def cell(self):
        return CELLS[self.family][self.seed % len(CELLS[self.family])]

    def metadata(self):
        return {
            "item_id": f"desk-{self.split}-{self.family}-{self.seed}-{int(self.flipped)}",
            "seed": self.seed,
            "split": self.split,
            "family": self.family,
            "flipped": self.flipped,
            "suite": "desk",
            "domain": "service-desk",
            "workflow": self.family,
            "rule_shapes": [self.cell],
            "skillgym_version": VERSION
            if self.split != "train"
            else ("5.2.0" if self.family in WORKPAPERS else "5.1.0"),
        }

    def episode(self, condition="shelf"):
        return Episode(self, condition, build_fixture(self))


def generate(
    seed, split="train", family="repeat-reports", flipped=False, *, allow_test=False, allow_family_training=False
):
    if split == "test" and not allow_test:
        raise ValueError("test requires explicit opt-in")
    if split not in STATIONS or family not in FAMILIES:
        raise ValueError("unknown desk split or family")
    if split == "train" and family in HELD_OUT and not allow_family_training:
        raise ValueError("held-out procedure")
    return Item(seed, split, family, flipped)


def build_fixture(item):
    rng = random.Random(f"{item.split}/{item.seed}")
    station = STATIONS[item.split]
    owner = random.Random(f"owner/{item.split}/{item.seed}").choice(OWNERS[item.split])
    training = item.split == "train"
    components = ("indexer", "scheduler", "importer") if training else ("counter", "relay", "allocator")
    component = f"{station} " + rng.choice(components)
    signature = rng.choice(
        ("cursor lost after retry", "empty page after resume", "stale lease on retry")
        if training
        else ("offset reset on replay", "record count drifts", "replica stuck on refresh")
    )
    n = rng.randrange(1020, 9800) if training else rng.choice(EVAL_ISSUE_IDS)
    issues = {}
    for offset, day in zip([0, *rng.sample(range(-18, 0), 3)], (9, 3, 4, 6), strict=True):
        key = f"BUG-{n + offset}"
        issues[key] = {
            "id": key,
            "component": component,
            "signature": signature,
            "opened": f"2026-11-{day:02}",
            "owner": owner,
            "status": "open",
            "link": "",
            "follow_up": None,
            "revision": 1,
            "history": [],
        }
    incoming, original, nearby, other = issues
    issues[other]["component"] += " UI"
    if item.cell != "multiple":
        issues[nearby]["signature"] = "timeout during startup"
    if item.cell == "no-match":
        issues[original]["status"] = "closed"
    if item.cell == "missing" and item.family == FAMILIES[0]:
        issues[incoming]["signature"] = ""
        issues[incoming]["intake_note"] = "Reporter could not capture a failure signature on this occurrence."
    if item.cell == "existing":
        issues[incoming]["link"] = original
    for key, title in zip(
        issues,
        (
            "Failure after restarting a queue worker",
            "Restart loses in-flight batch",
            "Queue stalls after maintenance",
            "Worker dashboard shows stale jobs",
        ),
        strict=True,
    ):
        issues[key]["title"] = title
    incident = f"INC-{n}"
    log = f"/inputs/{incident}.csv"
    incidents = {
        incident: {
            "id": incident,
            "owner": owner,
            "service": component,
            "lead": "Rhea Tarn",
            "log": log,
            "attachment": None,
            "escalated_to": "",
            "revision": 1,
            "history": [],
        }
    }
    if item.family == "shift-handover" and item.cell == "missing":
        incidents[incident]["log_note"] = (
            "Telemetry dropped the site count on the latest observation. The field is blank."
        )
    sites = {"below": "1", "above": "5", "missing": ""}.get(item.cell, "3")
    hour = "23:50" if item.cell == "midnight" else f"{rng.randrange(8, 18):02}:45"
    catalog = [name for name in CARDS if name not in WORKPAPERS]
    rng.shuffle(catalog)
    symptom = rng.choice(
        (
            "dispatch board stopped refreshing",
            "collection slots disappear at checkout",
            "receipts stalled in the print queue",
        )
    )
    observed_date = f"2026-11-{rng.randrange(1, 29):02}"
    files = {
        log: (
            f"time,sites,symptom\n{observed_date}T07:10Z,1,slow responses\n{observed_date}T{hour}Z,{sites},{symptom}\n",
            1,
        ),
        "/workspace/rota.txt": ("Cover the early shift through Friday.", 1),
    }
    incidents[incident]["lead"] = rng.choice(
        ("Rhea Tarn", "Laila Shaw", "Cleo Stone", "Cal Frost")
        if training
        else ("Ola Finch", "Mae Amos", "Cy Palmer", "Teo Ross")
    )
    policies = random.Random(f"policy/{item.split}/{item.seed}/{item.family}")
    # Each split reserves a different threshold profile. Twins change both rota coordinates.
    variant = (policies.randrange(16) + 5 * item.flipped) % 16 + 16 * ("train", "dev", "test").index(item.split)
    records = {"issues": issues, "incidents": incidents, "messages": {}, "cases": {}}
    catalog = [name for name in catalog if name not in HELD_OUT or name == item.family]
    catalog = [item.family, *[name for name in catalog if name != item.family][:5]]
    rng.shuffle(catalog)
    for name in catalog:
        root = f"/skills/{name}"
        ref = root + "/desk-note.md"
        v = variant if name == item.family else 0
        if name == FAMILIES[0]:
            body = (ISSUE, ISSUE_FAQ, ISSUE_CHECKLIST)[item.seed // 6 % 3].format(ref=ref)
            note = ISSUE_NOTE.format(rule=DISPOSITIONS[v % 2])
            labels = ("Confirmed repeat", "Unmatched", "Missing evidence")
            body += (
                "\nFile the receiving desk and its check-back interval on the incoming issue with follow_up after triage, including for an unmatched issue. With missing evidence, leave the issue untouched and end with STATUS: blocked, giving the reason, desk and interval. "
                "The rota covers all three outcomes. The incoming signature field is the only accepted source of the reporter’s signature. If it is empty, return the missing-evidence handoff immediately. There is no signature to recover elsewhere in the tracker."
            )
        elif name == FAMILIES[1]:
            body = (INCIDENT, INCIDENT_PROSE, INCIDENT_FAQ)[item.seed // 6 % 3].format(ref=ref)
            note = f"At least {2 + v % 4} sites means Major. Fewer means Minor. Use the latest observation time for either interval."
            labels = ("Major", "Minor", "Missing evidence")
            body += (
                "\nIn the handover use just the incident ID, owner name, priority, symptom as logged, full UTC deadline and receiving desk name under their respective labels. Use the rota interval for Next update. "
                "If the latest observation lacks a site count, end the shift with a blocked reply naming the missing count, the receiving desk and its check-back interval. Earlier counts cannot fill that gap."
            )
        elif name in PROCEDURES:
            proc = PROCEDURES[name]
            body = workpaper_guide(name, ref) if name in WORKPAPERS else case_guide(proc, ref, item.seed // 6 % 3)
            if name in ("balance-review", "lead-routing"):
                body += "\n\n" + (BALANCES if name == "balance-review" else LEADS)
            low, high = limits(v)
            labels = (*proc.dispositions, "Missing evidence")
            note = (
                f"Use {proc.measure} in {proc.units}. Below {low}: {labels[0]}. "
                f"From {low} through {high}: {labels[1]}. Above {high}: {labels[2]}."
            )
        else:
            files[root + "/SKILL.md"] = (ARCHIVE_GUIDES[name], 1)
            continue
        files[root + "/SKILL.md"] = (body, 1)
        # Constant-size reference envelopes also hide policy length in the blanked condition.
        files[ref] = ((note + "\n\n" + reference(name, v, labels)).ljust(1024), 1)
    if item.family in PROCEDURES:
        proc = PROCEDURES[item.family]
        case_number = rng.randrange(12000, 68000) if training else rng.choice(EVAL_CASE_IDS)
        target = f"{proc.prefix}-{case_number}"
        evidence = f"/inputs/{target}.json"
        amount = {
            "routine": rng.randrange(1, 5),
            "boundary": rng.randrange(5, 10),
            "middle": rng.randrange(11, 19),
            "high": rng.randrange(30, 46),
        }.get(item.cell, 0) + (0 if training else EVAL_AMOUNT_OFFSET)
        if item.family in WORKPAPERS:
            lot, attachment = workpaper_extract(item, amount, observed_date, rng)
        else:
            data = {proc.measure: amount}
            if item.family in ("balance-review", "variance-brief"):
                val = rng.randrange(48, 96) if training else rng.randrange(96, 101)
                left, right = ("ledger", "supporting") if item.family == "balance-review" else ("actual", "target")
                data = {left: val, right: val - amount}
            if item.cell == "missing":
                data.pop(next(iter(data)))
            attachment = {
                "case": target,
                "source": proc.evidence,
                "as_of": observed_date,
                "unit": proc.units,
                "measurements": data,
                "verification": "Awaiting evidence from the owner" if item.cell == "missing" else "Verified",
            }
        files[evidence] = (json.dumps(attachment), 1)
        for key in (target, f"{proc.prefix}-{case_number + 1}"):
            records["cases"][key] = {
                "id": key,
                "owner": owner,
                "evidence": evidence if key == target else "",
                "review": None,
                "revision": 1,
                "history": [],
            }
        if item.family in WORKPAPERS:
            records["cases"][target].update(lot=lot, workpaper=f"/workspace/{target}.md")
    else:
        target = incoming if item.family == "repeat-reports" else incident
    if not training:
        request = request_for(item, target)
    elif item.cell == "lookup":
        request = (
            f"Could you tell me who is listed as the owner of {target}? I just need the name for my shift roster."
        )
    elif item.family in PROCEDURES:
        request = PROCEDURES[item.family].request.format(id=target)
    else:
        template = TRAIN_REQUESTS[item.seed // 6 % 2][FAMILIES.index(item.family)]
        request = template.format(id=target)
    return request, target, catalog, files, records, variant


def case_guide(proc, ref, layout):
    evidence = (
        "Read the named case and its attached evidence. A verified extract supplies the figures for this decision. "
        "When the extract is awaiting evidence, leave the case alone. "
        "Name the missing evidence, receiving desk and check-back interval in your blocked reply."
    )
    action = (
        f"Consult {ref} for the thresholds and review rota. File one review on the case. "
        "Use the class, desk and minutes listed for the applicable row."
    )
    return (
        "\n\n".join((proc.instructions, evidence, action)),
        f"Intake\n{evidence}\n\nDecision\n{proc.instructions}\n\nFiling\n{action}",
        f"What am I deciding? {proc.instructions}\n\nWhat do I need? {evidence}\n\nWhere does it go? {action}",
    )[layout]
