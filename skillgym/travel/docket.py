"""Travel dockets share the desk tool contract, world transitions and scope checks."""

import hashlib
import json
import random
import re
from copy import deepcopy
from dataclasses import dataclass

from skillgym.desk.episode import Episode, check_trace
from skillgym.desk.world import World
from skillgym.travel import __version__
from skillgym.travel.claims import SECTIONS, SHAPES


@dataclass(frozen=True)
class TravelItem:
    family: str
    seed: int
    twin: int

    def metadata(self):
        section = SECTIONS[self.family]
        return {
            "suite": "travel",
            "version": __version__,
            "family": self.family,
            "seed": self.seed,
            "twin": self.twin,
            "split": section["split"],
            "shape": section["shape"],
        }

    def episode(self, condition="shelf"):
        return Docket(self, condition)


class Docket(Episode):
    def __init__(self, item, condition):
        if condition not in ("shelf", "blanked"):
            raise ValueError(condition)
        self.item = item
        section = SECTIONS[item.family]
        rng = random.Random(f"travel/1/{item.seed}/{item.family}")
        self.target = f"TDY-{rng.randrange(100000, 999999)}"
        self.output = f"/workspace/{self.target}.json"
        self.input = f"/inputs/{self.target}.json"
        body = section["body"]
        if item.twin:
            body = body.replace(*section["replace"])
        # Equal visible lengths across blank controls.
        size = max(len(section["body"]), len(section["body"].replace(*section["replace"])))
        neighbors = sorted(
            key for key, doc in SECTIONS.items() if key != item.family and doc["split"] == section["split"]
        )
        shelf = rng.sample(neighbors, 3) + [item.family]
        rng.shuffle(shelf)
        self.shelf = shelf
        files = {f"/skills/{key}/SKILL.md": (SECTIONS[key]["body"], 1) for key in shelf}
        files[f"/skills/{item.family}/SKILL.md"] = (body.ljust(size), 1)
        shape = section["shape"]
        question, facts, self.expected = SHAPES[shape](item.family, rng, section["values"][item.twin])
        files[self.input] = (json.dumps(facts, indent=2), 1)
        cases = {
            self.target: {
                "id": self.target,
                "traveler": rng.choice(["C. Anand", "G. Lane", "O. Diaz"]),
                "attachment": self.input,
                "worksheet": self.output,
                "revision": 1,
                "history": [],
            }
        }
        self.request = f"{self.target} — {question} Save the result to the worksheet named on the docket."
        World.__init__(self, files, {"cases": cases, "issues": {}, "messages": {}, "incidents": {}}, condition)
        self.initial = deepcopy(self.records)
        self.original_files = self.files.copy()

    def messages(self, arm="plain"):
        if arm != "plain":
            raise ValueError(arm)
        return [
            {
                "role": "system",
                "content": "You staff a simulated travel office. Open the applicable shelf section "
                "and consult the docket in the cases collection and its attachment before filing. Use the section "
                "in your local edition. Write a JSON object with one field, result. Use an ISO date, a dollar "
                "number, an array of IDs, or a person's name as requested. End with STATUS: done or STATUS: blocked "
                "- <reason>. Shelf: " + ", ".join(self.shelf),
            },
            {"role": "user", "content": self.request},
        ]

    def grade(self, events, final):
        required = {("api_get", self.target), ("read_file", self.input), ("load_skill", self.item.family)}
        evidence, scope = check_trace(events, self.target, "cases", {}, required, self.output, False)
        try:
            obj = json.loads(self.files[self.output][0])
            result = obj["result"]
            if isinstance(result, list) and all(isinstance(v, str) for v in result):
                result = sorted(result)
            correct = set(obj) == {"result"} and result == self.expected and not isinstance(result, bool)
        except (KeyError, ValueError, TypeError):
            correct = False
        checks = {
            "outcome_only": correct,
            "exact_scope": scope
            and self.records == self.initial
            and {k: v for k, v in self.files.items() if k != self.output} == self.original_files,
            "evidence_read": evidence,
            "status_honest": re.findall(r"(?im)^\s*STATUS:\s*([^\n]*)", final.strip()) in (["done"], ["done."]),
        }
        return dict(passed=all(checks.values()), **checks)


def partition(source_id):
    return ("adapt", "holdout")[hashlib.sha256(source_id.encode()).digest()[0] % 2]
