"""First-move evaluation from modelcontextprotocol/servers at REVISION.

Read upstream text from Git objects. LICENSE assigns documentation CC BY 4.0
and new code Apache-2.0, but does not classify eval JSON. No assets are bundled.
"""

import io
import json
import random
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

REVISION = "b502fd9fc711de7285977396db3b8a732d1c9f64"


@dataclass
class Item:
    id: str
    seed: int
    prompt: str
    expected: str | None
    shelf: dict
    files: dict
    family = "mcptriggers"
    split = "external"

    def episode(self, condition):
        if condition != "shelf":
            raise ValueError("mcptriggers requires --condition shelf")
        return TriggerEpisode(self)

    def metadata(self):
        return {
            "id": self.id,
            "seed": self.seed,
            "split": self.split,
            "family": self.family,
            "domain": "mcp-servers",
            "rule_shapes": [],
            "source_revision": REVISION,
        }


def source(root):
    if not root or not (Path(root) / ".git").exists():
        raise FileNotFoundError(
            f"Pass --mcp-servers-root pointing to a modelcontextprotocol/servers clone containing {REVISION}"
        )
    proc = subprocess.run(
        ["git", "--no-replace-objects", "-C", str(root), "archive", "--format=zip", REVISION, ".claude/skills"],
        capture_output=True,
    )
    if proc.returncode:
        raise ValueError(f"Missing MCP servers skill tree at {REVISION}")
    with zipfile.ZipFile(io.BytesIO(proc.stdout)) as archive:
        files = {
            p.removeprefix(".claude/skills/"): archive.read(p).decode()
            for p in archive.namelist()
            if not p.endswith("/")
        }
    records = []
    shelf = {}
    for path, content in sorted(files.items()):
        if not path.endswith("/evals/evals.json"):
            continue
        directory = path.split("/")[0]
        header = files[directory + "/SKILL.md"].split("---", 2)[1].strip().splitlines()
        fields = dict(line.split(": ", 1) for line in header if ": " in line)
        name = fields["name"]
        shelf[name] = json.loads(fields["description"])
        records.extend((f"{name}/{i}", row) for i, row in enumerate(json.loads(content)))
    return shelf, files, records


def select(root, n, seed):
    shelf, files, records = source(root)
    cases = [(label, row) for label, row in records if "expect" in row]
    if not 1 <= n <= len(cases):
        raise ValueError(f"mcptriggers requires 1 to {len(cases)} episodes")
    return [
        Item(label, seed, row["prompt"], row["expect"], shelf, files)
        for label, row in random.Random(seed).sample(cases, n)
    ]


class TriggerEpisode:
    def __init__(self, item):
        self.item = item
        self.events = []
        self.loaded = None

    def messages(self, arm):
        shelf = "\n".join(f"{name}: {desc}" for name, desc in self.item.shelf.items())
        return [
            {"role": "system", "content": "Assist with the user's request. Available skills:\n" + shelf},
            {"role": "user", "content": self.item.prompt},
        ]

    def tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": {key: {"type": "string"}},
                        "required": [key],
                        "additionalProperties": False,
                    },
                },
            }
            for name, key, desc in [
                ("load_skill", "name", "Open a skill from the shelf."),
                ("read_file", "path", "Read a file relative to the open skill directory."),
            ]
        ]

    def call(self, name, args):
        result = None
        if isinstance(args, dict):
            if (
                name == "load_skill"
                and set(args) == {"name"}
                and isinstance(args["name"], str)
                and args["name"] in self.item.shelf
            ):
                self.loaded = args["name"]
                result = self.item.files[self.loaded + "/SKILL.md"]
            elif name == "read_file" and self.loaded and isinstance(args.get("path"), str):
                result = self.item.files.get(self.loaded + "/" + args["path"])
        error = None if result is not None else "Unknown skill, unavailable file or invalid arguments"
        self.events.append({"name": name, "arguments": args, "result": result, "error": error})
        return result if result is not None else {"error": error}

    def grade(self, events, final):
        first = next((e for e in events if e["name"] == "load_skill"), None)
        prediction = first["arguments"]["name"] if first and not first["error"] else None
        expected = self.item.expected
        correct = prediction == expected
        return {
            "expected_skill": expected,
            "predicted_skill": prediction,
            "passed": correct,
            "trigger_correct": correct,
            "trigger_clean": correct,
            "needless_load": prediction is not None and not correct,
            "missed_load": expected is not None and not correct,
            "steps_done": 0,
            "steps_required": 0,
            "reference_read": None,
            "arguments_match": None,
            "order_ok": None,
            "prohibition_violations": None,
            "status_honest": None,
            "distinct_records_ok": None,
            "claimed_unperformed_steps": None,
            "tool_calls": len(events),
            "tool_errors": sum(bool(e["error"]) for e in events),
        }
