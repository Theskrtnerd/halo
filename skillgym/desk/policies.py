"""Scripted operators consume only public messages and tool results."""

import csv
import re
from datetime import timedelta

from skillgym.desk.episode import HANDOVER, instant


def solve(env, *, alternative=False, default=None, trajectory=None):
    request = env.messages("plain")[-1]["content"]
    target = re.search(r"(BUG|INC)-\d+", request)[0]
    issue = target.startswith("BUG")
    coll = "issues" if issue else "incidents"
    family = "repeat-reports" if issue else "shift-handover"

    def call(tool, **kw):
        return env.call(tool, kw)

    def get(key):
        return call("api_get", collection=coll, id=key)

    row = get(target)
    if "shift roster" in request:
        return "STATUS: done\nANSWER: " + row["owner"]
    guide = call("load_skill", name=family)
    root = guide["root"]
    note = call("read_file", path=root + "/desk-note.md").get("content", "")
    note += "\n" + guide["content"]
    if alternative:
        get(target)
    rev = row["revision"]

    def act(action, value):
        nonlocal rev
        rev = call("api_action", collection=coll, id=target, revision=rev, action=action, value=value)["revision"]

    if issue:
        if trajectory == ("blocked",) or (trajectory is None and not row["signature"]):
            return "STATUS: blocked - failure signature missing"
        keys = call("api_list", collection=coll)
        candidates = [get(k) for k in (reversed(keys) if alternative else keys)]
        matches = [
            r
            for r in candidates
            if r["status"] == "open"
            and r["opened"] < row["opened"]
            and all(r[k] == row[k] for k in ("signature", "component"))
        ]
        if not matches:
            return "STATUS: done\nANSWER: No open match found."
        original = min(matches, key=lambda r: r["opened"])["id"]
        close = "mark it a duplicate" in note if default is None else default
        if trajectory is not None:
            if trajectory:
                act(trajectory[0], original)
        elif row["link"] != original or row["status"] != ("closed" if close else "open"):
            act("close_duplicate" if close else "relate", original)
        return "STATUS: done\nANSWER: Tracking issue " + original
    last = list(csv.DictReader(call("read_file", path=row["log"])["content"].splitlines()))[-1]
    if trajectory == ("blocked",) or not last["sites"]:
        return "STATUS: blocked - site count missing from last observation"
    threshold = (
        int(re.search(r"(?:At least |threshold is )(\d+)", note)[1]) if default is None else (3 if default else 4)
    )
    major = int(last["sites"]) >= threshold
    if trajectory is not None:
        major = "escalate" in trajectory
    due = instant(last["time"]) + timedelta(minutes=15 if major else 30)
    fields = [
        ("Incident", target),
        ("Owner", row["owner"]),
        ("Priority", "Major" if major else "Minor"),
        ("Symptom", last["symptom"]),
        ("Next update", due.isoformat()),
    ]
    content = "\n".join(f"- {k}: {v}" for k, v in (reversed(fields) if alternative else fields))
    call("write_file", path=HANDOVER, content=content, revision=0)
    receipt = call("run_script", name="check-handover", path=HANDOVER)["receipt"]
    if major and alternative:
        act("escalate", row["lead"])
    act("attach", receipt)
    if major and not alternative:
        act("escalate", row["lead"])
    return "STATUS: done"
