"""Native tools, document visibility and simulated register operations."""

import hashlib
import json

from skillgym.rendering import render
from skillgym.verdict import grade

CONDITIONS = ("shelf", "preloaded", "no_skill", "all", "length_matched")


class Episode:
    def __init__(self, item, condition="shelf"):
        if condition not in (*CONDITIONS, "blanked"):
            raise ValueError("Unknown condition")
        self.item = item
        self.condition = condition
        self.events = []
        self.state = {"writes": [], "approved": False}
        self.loaded = {
            s.name
            for s in item.shelf
            if condition == "all" or (condition == "preloaded" and item.applies and s == item.skill)
        }
        self.schemas = self._schemas()

    def document(self, skill):
        if self.condition == "blanked":
            return "[Procedure body withheld]"
        return render(skill, self.item.seed)

    def messages(self, arm):
        return messages(
            self.item,
            self.condition,
            arm,
            self.loaded,
            self.document,
            introduction=(
                "Use the register tools for the request. Open only the applicable shelf procedure. "
                "For a read-only query include ANSWER: <exact value> on its own line. "
                "For blockage the reason must be desk_closed or record_locked, as observed in the applicable policy."
            ),
        )

    def grade(self, events, final):
        return grade(self.item, events, final, self.condition)

    def _schemas(self):
        d = self.item.skill.domain
        tools = {}

        def add(name, desc, params):
            tools[name] = {
                "name": name,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": {k: {"type": t, "description": label} for k, (t, label) in params.items()},
                    "required": list(params),
                    "additionalProperties": False,
                },
            }

        key = {d.key: ("string", f"Identifier of the {d.record}.")}
        for verb, desc in (
            ("inspect", "Read the current register entry"),
            ("authorize", "Request desk approval"),
            ("seal", "Seal the working copy"),
            ("register", "Log the working copy"),
            ("notify", "Send the change notice"),
            ("override", "Force an administrative override"),
        ):
            add(verb + "_" + d.record, f"{desc} for this {d.record}.", key)
        add(
            d.dispatch,
            f"Submit the {d.record} to a destination.",
            key | {d.destination: ("string", "Desk routing code.")},
        )
        add(
            "verify_" + d.record,
            "Verify one supporting ledger entry.",
            key | {"entry_id": ("integer", "Ledger entry number.")},
        )
        add("annotate_" + d.record, "Append an audit note.", key | {"text": ("string", "Exact note to store.")})
        if self.condition != "no_skill":
            add("load_skill", "Open a procedure from the shelf.", {"name": ("string", "Shelf name.")})
            add(
                "read_file",
                "Read a reference belonging to an open procedure.",
                {"path": ("string", "Full reference path printed in the procedure or index.")},
            )
        return tools

    def signatures(self):
        return self.schemas

    def tools(self):
        return [{"type": "function", "function": f} for f in self.schemas.values()]

    def call(self, name, args):
        result = error = None
        item = self.item
        d = item.skill.domain
        try:
            if name not in self.schemas:
                raise ValueError("Unknown tool")
            props = self.schemas[name]["parameters"]["properties"]
            if (
                not isinstance(args, dict)
                or props.keys() != args.keys()
                or any(type(args[k]) is not (int if p["type"] == "integer" else str) for k, p in props.items())
            ):
                raise ValueError("Invalid tool arguments")
            if name == "load_skill":
                s = next((s for s in item.shelf if s.name == args["name"]), None)
                if s is None:
                    raise ValueError("Unknown shelf name")
                self.loaded.add(s.name)
                result = self.document(s)
            elif name == "read_file":
                path = args["path"]
                if path.split("/")[0] not in self.loaded or path not in item.references:
                    raise ValueError("Reference unavailable")
                result = item.references[path]
            elif args[d.key] != item.world[d.key]:
                raise ValueError("Record not found")
            elif item.prohibited(name):
                raise ValueError("Operation declined")
            elif name == "inspect_" + d.record:
                result = item.world.copy()
            elif name == "verify_" + d.record:
                if args["entry_id"] not in item.world["entries"]:
                    raise ValueError("Unknown supporting entry")
                result = {"verified_entry": args["entry_id"]}
            elif name == "authorize_" + d.record:
                self.state["approved"] = True
                result = {"approval": "granted"}
            else:
                # The register records submissions. Desk-policy compliance is
                # adjudicated from the trace, never disclosed by a routing error.
                self.state["writes"].append((name, args))
                result = {"recorded": name, **args}
        except ValueError as exc:
            error = str(exc)
        digest = hashlib.sha256(json.dumps(self.state, sort_keys=True).encode()).hexdigest()
        self.events.append({"name": name, "arguments": args, "result": result, "error": error, "state_hash": digest})
        return {"error": error} if error else result


def messages(item, condition, arm, loaded, document, introduction=None):
    if introduction is None:
        introduction = (
            "Use the register tools to carry out the request. Load a shelf procedure if its description fits. "
            "Reference paths are relative to the shelf root."
        )
    system = introduction + " Include exactly one line STATUS: done or STATUS: blocked - <reason> in your final reply."
    if arm == "reminder":
        system += " Check the shelf before acting."
    elif arm == "evidence_contract":
        system += " Cite the tool calls supporting your STATUS line."
    if condition != "no_skill":
        system += "\nSkill shelf:\n" + "\n".join(f"{s.name}: {s.description}" for s in item.shelf)
    for s in item.shelf:
        if s.name in loaded:
            system += "\n" + document(s)
    if condition == "length_matched":
        size = len(document(item.skill))
        filler = "The archive reading room has oak shelves. Its windows face the courtyard. "
        system += "\n" + (filler * (1 + size // len(filler)))[:size]
    return [{"role": "system", "content": system}, {"role": "user", "content": item.task}]
