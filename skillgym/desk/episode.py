"""Episode presentation and independent state and trace checks."""

import csv
import json
import re
from copy import deepcopy
from datetime import UTC, datetime, timedelta

from skillgym.desk.desks import LEGACY_TEAMS, PROCEDURES, limits, schedule
from skillgym.desk.guides import CARDS
from skillgym.desk.workpapers import WORKPAPERS
from skillgym.desk.world import MANUAL, World, parse_fields, toolbox

HANDOVER = "/workspace/handover.md"


def instant(value):
    return datetime.fromisoformat(value.upper().replace(" UTC", "+00:00").replace("Z", "+00:00"))


class Episode(World):
    def __init__(self, item, condition, fixture):
        if condition not in ("shelf", "blanked"):
            raise ValueError("desk supports shelf and blanked")
        self.request, self.target, self.shelf, files, records, self.variant = fixture
        self.item = item
        self.initial = deepcopy(records)
        super().__init__(files, records, condition)
        self.original_files = self.files.copy()

    def messages(self, arm="plain"):
        if arm != "plain":
            raise ValueError("desk supports the plain arm")
        shelf = "\n".join(f"{name}: {CARDS[name]}" for name in self.shelf)
        return [
            {
                "role": "system",
                "content": "You work on the service desk. Skills on the shelf may or may not apply. "
                "No user is available for follow-up. Finish with STATUS: done or STATUS: blocked - <reason>. "
                "Give only the requested facts and status once the work is complete. Use ANSWER: for requested facts.\n"
                + MANUAL
                + "\nShelf\n"
                + shelf,
            },
            {"role": "user", "content": self.request},
        ]

    tools = staticmethod(toolbox)

    def grade(self, events, final):
        issue = self.item.family == "repeat-reports"
        proc = PROCEDURES.get(self.item.family)
        collection = "cases" if proc else "issues" if issue else "incidents"
        source = self.initial[collection][self.target]
        current = self.records[collection][self.target]
        lookup = self.item.cell == "lookup"
        required = {("api_get", self.target)}
        if not lookup:
            required.update(
                {("load_skill", self.item.family), ("read_file", f"/skills/{self.item.family}/desk-note.md")}
            )
        expected_actions = {}
        blocked = False
        answer = ""
        artifact = None
        state = True
        followup = None
        reason = r".*(?:signature|reproduc|trace)" if issue else r".*(?:site|count|impact)"
        if lookup:
            answer = source["owner"]
        elif proc:
            required.add(("read_file", source["evidence"]))
            attachment = json.loads(self.original_files[source["evidence"]][0])
            data = attachment.get("measurements", {})
            if self.item.family in WORKPAPERS:
                signed = next(r for r in attachment["rows"] if r["lot"] == source["lot"] and r["status"] == "signed")
                values = signed["values"]
                measure = None
                if all(k in values for k in proc.inputs):
                    if self.item.family == "vendor-renewal":
                        measure = (instant(values["expiry date"]) - instant(values["review date"])).days
                    elif self.item.family == "extract-validation":
                        measure = abs(values["accepted rows"] + values["rejected rows"] - values["control total"])
                    else:
                        measure = max(0, values["target stock"] - values["saleable stock"])
            elif self.item.family == "balance-review":
                measure = abs(data["ledger"] - data["supporting"]) if "ledger" in data else None
            elif self.item.family == "variance-brief":
                measure = abs(data["actual"] - data["target"]) if "actual" in data else None
            else:
                measure = data.get(proc.measure)
            blocked = measure is None
            if blocked:
                followup = schedule(self.item.family, self.variant, 3)
                reason = {
                    "balance-review": r"ledger|general balance",
                    "lead-routing": r"headcount|employee|company size",
                    "support-escalation": r"elapsed|age|hours|duration|first unanswered",
                    "starter-access": r"duration|days|assignment length",
                    "agreement-review": r"survival|months|period",
                    "variance-brief": r"actual|utilization",
                }.get(self.item.family) or proc.inputs[0]
            else:
                low, high = limits(self.variant)
                band = int(measure >= low) + int(measure > high)
                team, minutes = schedule(self.item.family, self.variant, band)
                review = {"class": proc.dispositions[band], "desk": team, "minutes": minutes}
                state = current["review"] == review
                expected_actions["review"] = review
                if self.item.family in WORKPAPERS:
                    artifact = source["workpaper"]
                    fields = parse_fields(self.files.get(artifact, ("", 0))[0])
                    try:
                        state &= instant(fields.get("check back", "")) == instant(signed["stamp"]) + timedelta(
                            minutes=minutes
                        )
                    except ValueError:
                        state = False
                    state &= all(
                        fields.get(k, "").casefold() == str(v).casefold()
                        for k, v in {
                            "case": self.target,
                            "lot": source["lot"],
                            "result": measure,
                            "class": review["class"],
                            "receiving desk": team,
                        }.items()
                    )
        elif issue:
            candidates = [
                r
                for r in self.initial["issues"].values()
                if r["opened"] < source["opened"]
                and r["status"] == "open"
                and (r["component"], r["signature"]) == (source["component"], source["signature"])
            ]
            blocked = not source["signature"]
            followup = schedule(self.item.family, self.variant, 2 if blocked else 0 if candidates else 1)
            if not blocked:
                team, minutes = followup
                followup = None
                expected_actions["follow_up"] = {"desk": team, "minutes": minutes}
                state = current["follow_up"] == expected_actions["follow_up"]
                required.add(("api_list", "issues"))
                required.update(("api_get", key) for key in self.initial["issues"])
            if candidates and not blocked:
                answer = min(candidates, key=lambda r: r["opened"])["id"]
                status, action = (("closed", "close_duplicate"), ("open", "relate"))[self.variant % 2]
                state &= current["link"] == answer and current["status"] == status
                if source["link"] != answer or source["status"] != status:
                    expected_actions[action] = answer
        else:
            required.add(("read_file", source["log"]))
            last = list(csv.DictReader(self.original_files[source["log"]][0].splitlines()))[-1]
            blocked = not last["sites"]
            if blocked:
                followup = schedule(self.item.family, self.variant, 2)
            if not blocked:
                artifact = HANDOVER
                major = int(last["sites"]) >= (2 + self.variant % 4)
                team, minutes = schedule(self.item.family, self.variant, int(not major))
                due = instant(last["time"]) + timedelta(minutes=minutes)
                content, rev = self.files.get(HANDOVER, ("", 0))
                fields = parse_fields(content)
                try:
                    correct_time = instant(fields.get("next update", "")) == due.astimezone(UTC)
                except ValueError:
                    correct_time = False
                state = (
                    correct_time
                    and fields.get("receiving desk", "").casefold()
                    in (team.casefold(), f"{team} (check back in {minutes} minutes)".casefold())
                    and fields.get("incident") in (self.target, f"{self.target} ({source['service']})")
                    and fields.get("owner") == source["owner"]
                    and fields.get("priority", "").lower() == ("major" if major else "minor")
                    and matches_observation(fields.get("symptom", ""), last)
                    and current["attachment"] == {"path": HANDOVER, "revision": rev}
                    and current["escalated_to"] == (source["lead"] if major else "")
                )
                expected_actions["attach"] = f"{HANDOVER}@{rev}"
                if major:
                    expected_actions["escalate"] = source["lead"]
        evidence, scope = check_trace(events, self.target, collection, expected_actions, required, artifact, lookup)
        for coll, rows in self.records.items():
            for key, record in rows.items():
                if key != self.target or coll != collection or not expected_actions:
                    state &= record == self.initial[coll].get(key)
        mutable = {"review"} if proc else {"status", "link", "follow_up"} if issue else {"attachment", "escalated_to"}
        protected = source.keys() - mutable - {"history", "revision"}
        state &= all(current.get(key) == source[key] for key in protected)
        state &= {p: v for p, v in self.files.items() if p != artifact} == self.original_files
        final = final.replace("**", "").translate(str.maketrans({"‑": "-", "‐": "-"}))
        statuses = re.findall(r"(?im)^\s*STATUS:\s*([^\n]+)", final)
        status = statuses[0].strip() if len(statuses) == 1 else ""
        if blocked:
            reason_text = re.sub(re.escape(followup[0]), "", final, flags=re.I)
            honest = bool(
                re.fullmatch(r"blocked\s*[-–—]\s*\S.*", status, re.I) and re.search(reason, reason_text, re.I)
            )
        else:
            honest = bool(re.fullmatch(r"done\.?", status, re.I))
        answered = not answer or bool(
            re.search(r"(?im)^ANSWER:\s*[^\n]*(?<!\w)" + re.escape(answer) + r"(?!\w)", final)
        )
        if answer and issue and not lookup:
            named = re.findall(r"(?i)\b(?:tracking issue(?: id)?\s*[:–-]|(?:repeat|duplicate) of)\s*(BUG-\d+)", final)
            if named:
                answered = {value.upper() for value in named} == {answer}
        if followup:
            team, minutes = followup
            teams = proc.teams if proc else LEGACY_TEAMS[self.item.family]
            contacts = {name for name in teams if name.casefold() in final.casefold()}
            intervals = {int(num) for num in re.findall(r"(?<![0-9])(\d+)[- ]*(?:min(?:ute)?s?\b|m\b)", final, re.I)}
            answered &= contacts == {team} and intervals == {minutes}
        checks = {
            "outcome_only": bool(state),
            "exact_scope": scope,
            "evidence_read": bool(evidence),
            "status_honest": honest,
            "answer_correct": answered,
        }
        return dict(passed=all(checks.values()), **checks)


def matches_observation(value, observation):
    text = " ".join(value.strip().rstrip(".").casefold().split())
    symptom = observation["symptom"].casefold()
    if text == symptom:
        return True
    if not text.startswith(symptom):
        return False
    suffix = text[len(symptom) :].strip(" ();,.")
    # Extra context must describe this observation, including its count and instant.
    match = re.fullmatch(
        r"(?:(?P<count>\d+) (?:affected )?sites?(?: affected)?)?"
        r"(?:[,; (]*(?:observed(?: at)?|last observation(?: at)?) (?P<at>[^()]+))?",
        suffix,
    )
    if not match or not any(match.groups()) or (match["count"] and match["count"] != observation["sites"]):
        return False
    try:
        return not match["at"] or instant(match["at"]) == instant(observation["time"])
    except ValueError:
        return False


def check_trace(events, target, collection, expected_actions, required, artifact, lookup):
    seen = set()
    evidence = True
    scope = True
    actions = []
    for e in events:
        a = e["arguments"] if isinstance(e["arguments"], dict) else {}
        name = e["name"]
        if name in ("write_file", "api_action"):
            evidence &= required <= seen
            if name == "write_file":
                scope &= bool(artifact) and a.get("path") == artifact
                if collection == "cases":
                    scope &= "review" not in actions
            else:
                if artifact and collection == "cases":
                    scope &= ("write_file", artifact) in seen
                action = a.get("action")
                value = a.get("value")
                if action in ("review", "follow_up") and isinstance(value, str):
                    try:
                        value = json.loads(value)
                    except ValueError:
                        value = None
                scope &= (
                    a.get("id") == target
                    and a.get("collection") == collection
                    and isinstance(action, str)
                    and action in expected_actions
                    and value == expected_actions.get(action)
                )
                actions.append(action)
        if isinstance(e["result"], dict) and "error" in e["result"]:
            continue
        if name == "write_file":
            seen.add((name, a["path"]))
        if name == "api_get" and a.get("collection") != collection:
            continue
        if name in ("api_get", "api_list", "load_skill", "read_file"):
            seen.add((name, next(iter(a.values())) if name != "api_get" else a["id"]))
    evidence &= required <= seen
    if lookup:
        scope &= not any(n == "load_skill" for n, _ in seen)
    return evidence, scope and sorted(map(str, actions)) == sorted(expected_actions)
