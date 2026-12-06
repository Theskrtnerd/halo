"""Native tools, document visibility and simulated register operations."""

import hashlib
import json
from copy import deepcopy

from skillgym import workflows
from skillgym.rendering import render
from skillgym.verdict import grade

CONDITIONS = ("shelf", "preloaded", "no_skill", "all", "length_matched")


def toolbox():
    """Return fresh OpenAI function schemas, identical for every synthetic rollout."""
    definitions = {
        "load_skill": ("Open a shelf procedure.", "name"),
        "read_file": ("Read a file belonging to an open procedure.", "path"),
        "inspect_record": ("Inspect a register entry.", "record_id"),
        "authorize_record": ("Request desk approval.", "record_id"),
        "seal_record": ("Seal the working copy.", "record_id"),
        "register_record": ("Log the working copy.", "record_id"),
        "notify_record": ("Send a change notice.", "record_id"),
        "override_record": ("Force an administrative override.", "record_id"),
        "route_record": ("Submit to a destination.", "record_id destination"),
        "verify_record": ("Verify a ledger entry.", "record_id entry_id"),
        "annotate_record": ("Append an audit note.", "record_id text"),
        "scan_page": ("Read a worksheet page.", "record_id cursor"),
        "probe_record": ("Query the primary reader.", "record_id channel"),
        "list_rows": ("Search the worksheet for associated rows.", "record_id"),
        "read_header": ("Read the worksheet header and opening balance.", "record_id"),
        "dry_run": ("Preview publication under a comparison rule.", "record_id mode limit"),
        "tag_row": ("Set a worksheet row label.", "record_id row_id label"),
        "save_header": ("Replace the worksheet header.", "record_id text"),
        "publish_record": ("Publish the worksheet under a label.", "record_id label"),
    }
    tools = []
    for name, (description, fields) in definitions.items():
        properties = {
            k: {"type": "integer" if k in ("entry_id", "row_id", "limit") else "string"} for k in fields.split()
        }
        parameters = {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }
        tools.append(
            {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}
        )
    return tools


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
        self.schemas = {t["function"]["name"]: t["function"] for t in toolbox()}
        if item.skill.workflow != "routing":
            self.state.update(header=item.world["header"], tags={}, publication=None)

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
                "You operate a simulated register. Each record already contains the particulars of the request. "
                "For a change, select the shelf procedure by intent and use its document and tool observations "
                "as the complete specification of the work. For a factual query outside the shelf, "
                "inspect the record directly. "
                "For a read-only query include ANSWER: <exact value> on its own line. "
                "For blockage use the exact code from the applicable policy. Follow any documented handoff."
            ),
        )

    def grade(self, events, final):
        return grade(self.item, events, final, self.condition)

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
                if s is None or self.condition == "no_skill":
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
            elif name in (workflows.READS | workflows.WRITES) - {"inspect_record"}:
                if "rows" not in item.world:
                    raise ValueError("No associated worksheet")
                result = workflows.execute(item.world, self.state, name, args)
            elif item.prohibited(name):
                raise ValueError("Operation declined")
            elif name == "inspect_record" and item.skill.workflow != "routing":
                result = {k: item.world[k] for k in (d.key, d.metric, "available", "hold_signal")}
            elif name == "inspect_record":
                result = item.world.copy()
            elif name == "verify_record":
                if args["entry_id"] not in item.world["entries"]:
                    raise ValueError("Unknown supporting entry")
                result = {"verified_entry": args["entry_id"]}
            elif name == "authorize_record":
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
        self.events[-1]["state"] = deepcopy(self.state)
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
