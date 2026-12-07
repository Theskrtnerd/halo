"""Generate travel-office dockets and compute worksheet entries from the governing section."""

import json
import math
from datetime import date, timedelta
from pathlib import Path

SECTIONS = json.loads(Path(__file__).with_name("provenance.json").read_text())


def deadline(name, rng, rule):
    start = date(2025, 3, 3) + timedelta(days=rng.randrange(19))
    while start.weekday() >= 5:
        start += timedelta(days=1)
    label, question = {
        "claim-filing": ("trip completed", "When is the voucher due? No shorter agency deadline or holidays apply."),
        "claim-payment": ("proper claim received during office hours", "When is reimbursement due for ordinary TDY?"),
        "expense-renewal": ("protective expenses last authorized", "When is the next mandatory reevaluation?"),
    }[name]
    due = start
    days = 0
    while days < rule:
        due += timedelta(days=1)
        days += int(name != "claim-filing" or due.weekday() < 5)
    return question, {label: start.isoformat()}, due.isoformat()


def allowance(name, rng, rule):
    unit = rng.randint(19, 37)
    if name == "shared-room":
        rate = 6 * unit
        return (
            "Enter the lodging reimbursement limit in whole dollars.",
            {"other occupant": "Government employee on official travel", "double rate": rate, "single rate": 4 * unit},
            round(rate * rule),
        )
    if name == "expense-ceiling":
        rate = 2 * unit + 1
        return (
            "Enter the maximum whole-dollar actual expense authorization.",
            {"locality maximum per diem": rate, "agency policy": "full regulatory ceiling"},
            math.ceil(rate * rule),
        )
    occupied, rented = rng.choice([(5, 7), (6, 9), (7, 10)])
    total = occupied * rented * unit
    return (
        "Enter the computed daily lodging cost in whole dollars.",
        {
            "occupied days entitled to per diem": occupied,
            "rental days": rented,
            "total cost": total,
            "conventional daily rate": rented * unit + 45,
            "locality cap": 1000,
        },
        total // (occupied if rule == "occupied" else rented),
    )


def eligibility(name, rng, rule):
    cases = []
    for i in range(4):
        if name == "laundry":
            nights = rng.choice([4, 5]) if i == 0 else rng.randint(2, 8)
            domestic = i != 1
            case = {"consecutive official lodging nights": nights, "location": "CONUS" if domestic else "foreign"}
            ok = domestic and nights >= rule
        elif name == "rest-stop":
            hours = rng.randint(15, 18) if i == 0 else rng.randint(10, 23)
            coach = i != 1
            case = {
                "scheduled hours including stopovers": hours,
                "route": "direct to OCONUS",
                "class": "coach" if coach else "business",
            }
            ok = coach and hours > rule
        else:
            hours = rng.randint(13, 16) if i == 0 else rng.randint(8, 22)
            expense = i != 1
            case = {"official travel away from station": True, "hours": hours, "per diem expenses incurred": expense}
            ok = expense and hours > rule
        cases.append((case, ok))
    purpose = {
        "laundry": "separate laundry reimbursement",
        "rest-stop": "a 12-hour rest stop",
        "travel-status": "a per diem allowance",
    }[name]
    return selection(rng, cases, f"List the itinerary IDs eligible for {purpose}.")


def selection(rng, cases, question):
    rows = []
    selected = []
    for key, (facts, ok) in zip(rng.sample(range(100, 999), len(cases)), cases, strict=True):
        ref = f"L-{key}"
        rows.append({"id": ref, **facts})
        if ok:
            selected.append(ref)
    rng.shuffle(rows)
    return question, {"lines": rows}, sorted(selected)


def documentation(name, rng, rule):
    if name == "appeal":
        cases = [
            ({"item": "new claim form"}, True),
            ({"item": "full itemization"}, True),
            ({"item": "copy of disallowance notice"}, True),
            ({"item": "required receipt already held by agency"}, rule),
            ({"item": "statement challenging statutory interpretation"}, False),
        ]
        return selection(
            rng,
            cases,
            "Assemble the document IDs required to reopen the claim. All receipts are "
            "already on file. The dispute concerns facts only and local procedures add no documents.",
        )
    receipt = name == "receipt-packet"
    cases = []
    for i, cost in enumerate([rng.randint(76, 94), rng.randint(25, 65), rng.randint(110, 140), rng.randint(10, 65)]):
        kind = (
            ("lodging" if i == 3 else "airport shuttle") if receipt else rng.choice(["parking meter", "transit fare"])
        )
        cases.append(({"expense": kind, "authorized USD": cost}, kind == "lodging" or cost > rule))
    question = (
        "Identify all line IDs requiring receipts. All receipts are obtainable."
        if receipt
        else "The traveler plans to aggregate authorized local costs. Which line IDs must still appear separately?"
    )
    return selection(rng, cases, question)


def authority(name, rng, rule):
    roles = {
        "conference": ["senior agency official", "conference program director", "general travel authorizer"],
        "aircraft": ["agency head", "agency aviation director", "aircraft dispatcher"],
        "actual-expense": ["agency head", "director of finance", "personnel officer"],
    }[name]
    people = rng.sample(["R. Novak", "T. Flores", "J. Lim", "P. Wilson", "A. Amin", "M. Rossi", "B. Chen"], 3)
    field = "designated by" if name == "actual-expense" else "office"
    directory = [{field: role, "person": person} for role, person in zip(roles, people, strict=True)]
    rng.shuffle(directory)
    request = {
        "conference": "Route the conference attendance authorization to the appropriate signatory.",
        "aircraft": "Route the written passenger carriage approval. No deputies have been designated.",
        "actual-expense": "Locate the official authorized to approve this actual expense request.",
    }[name]
    return request + " Enter the person's directory name.", {"directory": directory}, people[roles.index(rule)]


SHAPES = {f.__name__: f for f in (deadline, allowance, eligibility, documentation, authority)}
