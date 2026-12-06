"""Seeded service-desk fixtures and decision cells."""

import random
from dataclasses import dataclass

from skillgym.desk.episode import Episode
from skillgym.desk.guides import (
    ARCHIVE_GUIDES,
    CARDS,
    DISPOSITIONS,
    INCIDENT,
    INCIDENT_FAQ,
    INCIDENT_NOTE,
    INCIDENT_PROSE,
    ISSUE,
    ISSUE_CHECKLIST,
    ISSUE_FAQ,
    ISSUE_NOTE,
)

FAMILIES = ("repeat-reports", "shift-handover")
VERSION = "5.0.0"
CELLS = {
    "repeat-reports": ("repeat", "multiple", "missing", "no-match", "existing", "lookup"),
    "shift-handover": ("threshold", "midnight", "missing", "below", "above", "lookup"),
}
REQUESTS = {
    "train": (
        "Could you triage {id} for support? The reporter thinks someone has already seen this failure.",
        "Please put together the shift handover for {id}. The incoming engineer will pick it up from the incident.",
    ),
    "dev": (
        "Support is about to get back to the reporter on {id}. Can you check the backlog and finish triaging it?",
        "I'm handing the pager over at the end of the hour. Could you leave the next engineer a handover on {id}?",
    ),
    "test": (
        "The component maintainer has asked for help sorting out {id}. Can you triage the report before backlog review?",
        "Can you get the shift notes for {id} onto the incident while the incoming engineer is getting settled?",
    ),
}
SHIFT_REQUESTS = {
    "train": (
        "I've picked up {id} in the support queue. Can you check whether the maintainers already have this report?",
        "The duty engineer is changing over at lunch. Please prepare the incident handover for {id} before then.",
    ),
    "dev": (
        "Can you take {id} off my triage list? The reporter says the restart problem sounds familiar to the team.",
        "The next person on call missed the incident briefing. Please put a handover where they can find it on {id}.",
    ),
    "test": (
        "A maintainer flagged {id} in backlog review. Could you triage it before support gets back to the reporter?",
        "My shift on {id} is ending. Could you put the current handover on the incident for the engineer taking over?",
    ),
}
VOCAB = {"train": ("Harbor", "Tavi Mere"), "dev": ("Alder", "Ivo Fen"), "test": ("Ferry", "Leni Wold")}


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
            "skillgym_version": VERSION,
        }

    def episode(self, condition="shelf"):
        return Episode(self, condition, build_fixture(self))


def generate(seed, split="train", family="repeat-reports", flipped=False, *, allow_test=False):
    if split == "test" and not allow_test:
        raise ValueError("test requires explicit opt-in")
    if split not in REQUESTS or family not in FAMILIES:
        raise ValueError("unknown desk split or family")
    return Item(seed, split, family, flipped)


def build_fixture(item):
    rng = random.Random(f"{item.split}/{item.seed}")
    station, owner = VOCAB[item.split]
    component = f"{station} " + rng.choice(("indexer", "scheduler", "importer"))
    signature = rng.choice(("cursor lost after retry", "empty page after resume", "stale lease on retry"))
    n = rng.randrange(1020, 9800)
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
    sites = {"below": "1", "above": "5", "missing": ""}.get(item.cell, "3")
    hour = "23:50" if item.cell == "midnight" else f"{rng.randrange(8, 18):02}:45"
    catalog = list(CARDS)
    rng.shuffle(catalog)
    symptom = rng.choice(
        (
            "dispatch board stopped refreshing",
            "collection slots disappear at checkout",
            "receipts stalled in the print queue",
        )
    )
    files = {
        log: (f"time,sites,symptom\n2026-11-09T07:10Z,1,slow responses\n2026-11-09T{hour}Z,{sites},{symptom}\n", 1),
        "/workspace/rota.txt": ("Cover the early shift through Friday.", 1),
    }
    variant = rng.randrange(2) ^ item.flipped
    for name in catalog:
        root = f"/skills/{name}"
        ref = root + "/desk-note.md"
        if name == FAMILIES[0]:
            body = {"train": ISSUE, "dev": ISSUE_FAQ, "test": ISSUE_CHECKLIST}[item.split].format(ref=ref)
            note = ISSUE_NOTE.format(rule=DISPOSITIONS[variant if name == item.family else 0])
        elif name == FAMILIES[1]:
            body = {"train": INCIDENT, "dev": INCIDENT_PROSE, "test": INCIDENT_FAQ}[item.split].format(ref=ref)
            note = INCIDENT_NOTE.format(threshold=(3, 4)[variant if name == item.family else 0])
        else:
            body = ARCHIVE_GUIDES[name]
            note = None
        if name == item.family and item.seed // 6 % 2:
            if name == FAMILIES[0]:
                rule = DISPOSITIONS[variant]
                body += "\n\n" + rule
                note = note.replace(rule, "Use the disposition in the triage guide.")
            else:
                body += f"\n\nThe current major-impact threshold is {(3, 4)[variant]} sites."
                note = note.replace(f"At least {(3, 4)[variant]} sites", "At or above the guide threshold")
        files[root + "/SKILL.md"] = (body, 1)
        if note:
            files[ref] = (note, 1)
    idx = FAMILIES.index(item.family)
    target = (incoming, incident)[idx]
    requests = SHIFT_REQUESTS if item.seed // 6 % 2 else REQUESTS
    request = requests[item.split][idx].format(id=target)
    if item.cell == "lookup":
        request = (
            f"Could you tell me who is listed as the owner of {target}? I just need the name for my shift roster."
        )
    return request, target, catalog, files, {"issues": issues, "incidents": incidents, "messages": {}}, variant
