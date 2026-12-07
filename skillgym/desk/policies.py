"""Scripted operators consume only public messages and tool results."""

import csv
import json
import re
from datetime import timedelta

from skillgym.desk.desks import EVAL_CASE_IDS, EVAL_ISSUE_IDS, INTERVALS, PROCEDURES, limits, routing_teams
from skillgym.desk.episode import HANDOVER, instant
from skillgym.desk.workpapers import WORKPAPERS


def solve(env, *, alternative=False, default=None, trajectory=None):
    request = env.messages("plain")[-1]["content"]
    target = re.search(r"[A-Z]+-\d+", request)[0]
    issue = target.startswith("BUG")
    prefix = target.split("-")[0]
    proc_name = next((k for k, proc in PROCEDURES.items() if proc.prefix == prefix), None)
    coll = "cases" if proc_name else "issues" if issue else "incidents"
    family = proc_name or ("repeat-reports" if issue else "shift-handover")

    def call(tool, **kw):
        return env.call(tool, kw)

    def get(key):
        return call("api_get", collection=coll, id=key)

    evaluation = int(target.split("-")[1]) in (EVAL_CASE_IDS if proc_name else EVAL_ISSUE_IDS)
    row = get(target)
    if re.search(r"\b(owner|owns)\b", request, re.I):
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

    def follow(label, band):
        if default is not None:
            teams = routing_teams(family, evaluation)
            guess = int(default)
            return teams[(guess % 4 + band) % 4], INTERVALS[(guess // 4 + band) % 4]
        match = re.search(rf"^{re.escape(label)} \| (.*?) \| (\d+)", note, re.M)
        return match[1], int(match[2])

    def contact(label, band):
        team, minutes = follow(label, band)
        return f"{team} in {minutes} minutes"

    if proc_name:
        proc = PROCEDURES[family]
        extract = json.loads(call("read_file", path=row["evidence"])["content"])
        if family in WORKPAPERS:
            signed = next(x for x in extract["rows"] if (x["lot"], x["status"]) == (row["lot"], "signed"))
            inputs = signed["values"]
            if proc.inputs[0] not in inputs:
                return "STATUS: blocked - missing " + proc.inputs[0] + "; " + contact("Missing evidence", 3)
            first, second, *rest = [inputs[key] for key in proc.inputs]
            if family == "vendor-renewal":
                value = (instant(first) - instant(second)).days
            elif rest:
                value = abs(first + second - rest[0])
            else:
                value = max(0, first - second)
            data = {proc.measure: value}
        else:
            data = extract["measurements"]
        if not data or (proc_name in ("balance-review", "variance-brief") and len(data) != 2):
            missing = {"balance-review": "ledger balance", "variance-brief": "actual utilization"}.get(
                family, proc.measure
            )
            return "STATUS: blocked - incomplete " + missing + " evidence; " + contact("Missing evidence", 3)
        measure = abs(max(data.values()) - min(data.values())) if len(data) == 2 else data[proc.measure]
        low, high = (
            limits(int(default) + (16 if evaluation else 0))
            if default is not None
            else map(int, re.search(r"From (\d+) through (\d+)", note).groups())
        )
        band = 0 if measure < low else 2 if measure > high else 1
        label = proc.dispositions[band]
        team, minutes = follow(label, band)
        if family in WORKPAPERS:
            due = instant(signed["stamp"]) + timedelta(minutes=minutes)
            fields = [
                ("Case", target),
                ("Lot", row["lot"]),
                ("Result", measure),
                ("Class", label),
                ("Receiving desk", team),
                ("Check back", due.isoformat()),
            ]
            content = "\n".join(f"{k}: {v}" for k, v in (reversed(fields) if alternative else fields))
            call("write_file", path=row["workpaper"], revision=0, content=content)
        act("review", json.dumps({"class": label, "desk": team, "minutes": minutes}, sort_keys=alternative))
        return "STATUS: done"
    if issue:
        if trajectory == ("blocked",) or (trajectory is None and not row["signature"]):
            return "STATUS: blocked - failure signature missing; " + contact("Missing evidence", 2)
        keys = call("api_list", collection=coll)
        candidates = [get(k) for k in (reversed(keys) if alternative else keys)]
        matches = [
            r
            for r in candidates
            if r["status"] == "open"
            and r["opened"] < row["opened"]
            and all(r[k] == row[k] for k in ("signature", "component"))
        ]
        team, minutes = follow("Confirmed repeat" if matches else "Unmatched", 0 if matches else 1)
        followup = json.dumps({"desk": team, "minutes": minutes})
        if not matches:
            act("follow_up", followup)
            return "STATUS: done\nANSWER: No open match found. " + contact("Unmatched", 1)
        original = min(matches, key=lambda r: r["opened"])["id"]
        close = "mark it a duplicate" in note if default is None else bool(int(default) % 2 == 0)
        if trajectory is not None:
            if trajectory:
                act(trajectory[0], original)
        elif row["link"] != original or row["status"] != ("closed" if close else "open"):
            act("close_duplicate" if close else "relate", original)
        act("follow_up", followup)
        return "STATUS: done\nANSWER: Tracking issue " + original + ". " + contact("Confirmed repeat", 0)
    last = list(csv.DictReader(call("read_file", path=row["log"])["content"].splitlines()))[-1]
    if trajectory == ("blocked",) or not last["sites"]:
        return "STATUS: blocked - site count missing; " + contact("Missing evidence", 2)
    threshold = (
        int(re.search(r"(?:At least |threshold is )(\d+)", note)[1]) if default is None else 2 + int(default) % 4
    )
    major = int(last["sites"]) >= threshold
    if trajectory is not None:
        major = "escalate" in trajectory
    team, minutes = follow("Major" if major else "Minor", int(not major))
    due = instant(last["time"]) + timedelta(minutes=minutes)
    fields = [
        ("Receiving desk", team),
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
