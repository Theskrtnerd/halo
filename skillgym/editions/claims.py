"""Compile office editions of federal records procedures and construct paired case files."""

import hashlib
import json
import math
import operator
import random
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).parent
DOCUMENTS = json.loads((ROOT / "provenance.json").read_text())
SECTIONS = json.loads((ROOT / "procedures.json").read_text())
COMPARISONS = {">": operator.gt, ">=": operator.ge, "<=": operator.le}
NOTICE = "Local edition. The following provisions, as amended by this office, govern its internal records."
ROLES = [
    f"{unit} {title}"
    for unit in ("operations", "compliance", "program", "administrative", "regional", "division")
    for title in ("director", "coordinator", "manager", "supervisor")
]
NAMES = ["Nguyen", "Johnson", "Martinez", "Zhang", "Patel", "Wong", "Bennett", "Reid", "Clark", "Silva"]


def partition(source_id):
    return ("adapt", "holdout")[hashlib.sha256(source_id.encode()).digest()[0] % 2]


def editions(name, seed):
    spec = SECTIONS[name]
    rng = random.Random(f"office editions/v2/{name}/{seed}")
    public = spec["published"]
    if spec["shape"] == "directory":
        values = rng.sample(ROLES, 2)
    elif spec.get("unit") == "multiple":
        values = rng.sample([n / 10 for n in range(16, 36)], 2)
    else:
        # Leave space between cutoffs for genuinely different decisions on the same records.
        if name == "leave-certification":
            pool = range(4, 28)
        elif name == "medical-extension":
            pool = range(20, 50)
        elif spec["shape"] == "retention" or name == "absence-evidence":
            pool = range(1, 16)
        else:
            pool = range(max(1, public // 2), public * 2 + 12)
        values = rng.sample([n for n in pool if n != public], 2)
    caps = rng.sample([1, 2, 4, 5, 6, 7], 2)
    body = DOCUMENTS[spec["document"]]["body"]
    result = []
    for value, cap in zip(values, caps, strict=True):
        local = body
        for literal, template in spec["edits"]:
            local = local.replace(literal, template.format(value, cap=cap))
        result.append((value, NOTICE + "\n\n" + local))
    return result


def deadline(spec, value, facts):
    start = datetime.fromisoformat(facts[spec["field"]])
    if spec["unit"] == "hours":
        return (start + timedelta(hours=value)).isoformat(timespec="minutes")
    days = 0
    while days < value:
        start += timedelta(days=1)
        days += int(spec["unit"] != "workdays" or start.weekday() < 5)
    return start.date().isoformat()


def retention(spec, value, facts):
    origin = facts[spec["field"]]
    if spec["unit"] == "year":
        return origin + value
    start = date.fromisoformat(origin)
    return start.replace(year=start.year + value).isoformat()


def amount(spec, value, facts):
    principal = facts[spec["field"]]
    if spec["unit"] == "multiple":
        return round(principal * value * facts["overtime hours"], 2)
    return math.ceil(principal * value / 100)


def selection(spec, value, facts):
    compare = COMPARISONS[spec["comparison"]]
    return sorted(row["id"] for row in facts["entries"] if compare(row[spec["field"]], value))


def directory(spec, value, facts):
    return next(row["person"] for row in facts["directory"] if row["office"] == value)


SHAPES = {f.__name__: f for f in (deadline, retention, amount, selection, directory)}


def records(spec, rules, rng):
    shape, field = spec["shape"], spec["field"]
    public = spec["published"]
    day = date(rng.randint(2018, 2025), rng.randint(1, 12), rng.randint(1, 28))
    if shape == "directory":
        roles = [public, *rules, *rng.sample(sorted(set(ROLES) - set(rules)), 3)]
        names = rng.sample(NAMES, len(roles))
        rows = [
            {"office": role, "person": f"{rng.choice('JMRAKT')}. {name}"}
            for role, name in zip(roles, names, strict=True)
        ]
        rng.shuffle(rows)
        return {"directory": rows}
    if shape == "selection":
        # Include a record on each side of every relevant boundary. Shuffle away position cues.
        cutoffs = sorted([public, *rules])
        observations = [max(0, cutoffs[0] - 2), cutoffs[-1] + 2]
        for low, high in zip(cutoffs, cutoffs[1:], strict=False):
            offset = int(spec["comparison"] in (">", "<="))
            observations.append(rng.randrange(low + offset, high + offset))
        observations.extend(rng.randint(1, cutoffs[-1] + 4) for _ in range(3))
        rows = [
            {"id": f"R-{ref}", field: v}
            for ref, v in zip(rng.sample(range(100, 999), len(observations)), observations, strict=True)
        ]
        rng.shuffle(rows)
        return {"entries": rows}
    if spec.get("unit") == "multiple":
        return {field: rng.randrange(20, 51, 5), "overtime hours": rng.randint(2, 10)}
    if shape == "amount":
        return {field: rng.randint(20, 160) * (100 if "bid" in field else 5)}
    if spec["unit"] == "year":
        return {field: day.year}
    if spec["unit"] == "hours":
        return {field: f"{day.isoformat()}T{rng.randrange(24):02}:{rng.randrange(60):02}"}
    return {field: day.isoformat()}
