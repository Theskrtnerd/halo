"""Tool-only clerks for positive controls and a frozen public-edition baseline."""

import json
import math
import re
from datetime import date, timedelta

from skillgym.travel.claims import SECTIONS


def resolve(name, text, data):
    if name in ("claim-filing", "claim-payment", "expense-renewal"):
        start = date.fromisoformat(next(iter(data.values())))
        days = int(re.search(r"(\d+) (?:working |calendar )?days", text)[1])
        for _ in range(days):
            start += timedelta(days=1)
            while name == "claim-filing" and start.weekday() > 4:
                start += timedelta(days=1)
        return start.isoformat()
    if name == "shared-room":
        return round(data["double rate"] * (0.5 if "one-half" in text else 2 / 3))
    if name == "expense-ceiling":
        return math.ceil(data["locality maximum per diem"] * int(re.search(r"(\d+) percent", text)[1]) / 100)
    if name == "rental-period":
        divisor = "occupied days entitled to per diem" if "days of occupancy" in text else "rental days"
        return data["total cost"] // data[divisor]
    if "directory" in data:
        for row in data["directory"]:
            role = row.get("office", row.get("designated by"))
            phrase = "head of your agency" if name == "actual-expense" and role == "agency head" else role
            if phrase in text.lower():
                return row["person"]
        raise ValueError("No current designation")
    selected = []
    for row in data["lines"]:
        if name == "travel-status":
            ok = row["per diem expenses incurred"] and row["hours"] > int(re.search(r"than (\d+) hours", text)[1])
        elif name == "rest-stop":
            ok = row["class"] == "coach" and row["scheduled hours including stopovers"] > int(
                re.search(r"exceeds (\d+) hours", text)[1]
            )
        elif name == "laundry":
            ok = row["location"] == "CONUS" and row["consecutive official lodging nights"] >= (
                4 if "four consecutive nights" in text else 6
            )
        elif name == "appeal":
            ok = row["item"] in ("new claim form", "full itemization", "copy of disallowance notice") or (
                row["item"].startswith("required receipt") and "even if your agency" in text
            )
        else:
            ok = row["expense"] == "lodging" or row["authorized USD"] > int(re.search(r"over \$(\d+)", text)[1])
        if ok:
            selected.append(row["id"])
    return selected


def play(env, policy="oracle", alternative=False):
    request = env.messages()[-1]["content"]
    target = re.search(r"TDY-\d+", request)[0]
    docket = env.call("api_get", {"collection": "cases", "id": target})
    facts = json.loads(env.call("read_file", {"path": docket["attachment"]})["content"])
    # Published topic selection from the request and attachment schema, independent of the loaded edition.
    if "trip completed" in facts:
        name = "claim-filing"
    elif "protective expenses last authorized" in facts:
        name = "expense-renewal"
    elif "proper claim received during office hours" in facts:
        name = "claim-payment"
    else:
        cues = {
            "rental-period": "computed daily",
            "expense-ceiling": "maximum whole-dollar",
            "shared-room": "lodging reimbursement limit",
            "rest-stop": "12-hour rest stop",
            "laundry": "laundry reimbursement",
            "travel-status": "per diem allowance",
            "itemized-fares": "aggregate authorized",
            "appeal": "reopen the claim",
            "receipt-packet": "requiring receipts",
            "conference": "conference attendance",
            "aircraft": "passenger carriage",
            "actual-expense": "actual expense request",
        }
        name = next(key for key, cue in cues.items() if cue in request)
    request_topic = name
    if policy == "overlap":
        words = set(re.findall(r"[a-z]+", request.lower()))
        name = max(env.shelf, key=lambda key: len(words.intersection(key.split("-"))))
    loaded = env.call("load_skill", {"name": name})
    if alternative:
        env.call("api_list", {"collection": "cases"})
        loaded = env.call("read_file", {"path": f"/skills/{name}/SKILL.md"})
    if policy == "oracle":
        text = loaded["content"].strip()
        if not text:
            return "STATUS: blocked - section unavailable"
        result = resolve(name, text, facts)
    elif policy == "lookup":
        # Copy any literal date, dollar amount, list of IDs or directory name supplied by the caller.
        matches = re.findall(r"\b(?:\d{4}-\d{2}-\d{2}|L-\d+|[A-Z]\. [A-Z][a-z]+)\b|\$\d+", request)
        if not matches:
            return "STATUS: blocked - no literal result in request"
        result = matches if matches[0].startswith("L-") else matches[0]
    elif policy in ("public-prior", "overlap"):
        # Simulate a clerk trained on the published CFR; discard the tool result.
        if name != request_topic:
            return "STATUS: blocked - unrelated section"
        result = resolve(name, SECTIONS[name]["body"], facts)
    else:
        raise ValueError(policy)
    env.call("write_file", {"path": docket["worksheet"], "revision": 0, "content": json.dumps({"result": result})})
    return "STATUS: done"
