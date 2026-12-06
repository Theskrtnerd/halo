"""Bounded file store and revisioned tracker transitions."""

import json
from copy import deepcopy
from pathlib import PurePosixPath

SIGNATURES = {
    "load_skill": ("Open a shelf package and return its guide.", "name"),
    "list_dir": ("List visible children of a directory.", "path"),
    "read_file": ("Read a visible file and its revision.", "path"),
    "search_files": ("Find visible files containing literal text.", "root literal"),
    "write_file": ("Write a workspace file; revision zero creates it.", "path content revision"),
    "run_script": ("Run check-handover on a workspace file.", "name path"),
    "api_list": ("List record IDs in a collection.", "collection"),
    "api_get": ("Read a complete tracker record.", "collection id"),
    "api_action": ("Apply one record transition using its current revision.", "collection id action value revision"),
}
MANUAL = """Collections: cases, issues, incidents, messages (outbox). All action values are strings. On issues, follow_up takes a JSON object encoded as a string with desk and minutes. On cases, review takes a JSON object encoded as a string with keys class, desk and minutes (integer). On an issue,
close_duplicate or relate takes an open issue ID; reopen clears the link (value empty).
On an incident, attach takes a check-handover receipt, escalate takes a person's name, and notify delivers
the value as a public message. Each action needs the current integer revision. Files live under /inputs,
/workspace and /skills. Loading a package makes its files visible."""


def toolbox():
    result = []
    for name, (desc, fields) in SIGNATURES.items():
        props = {k: {"type": "integer" if k == "revision" else "string"} for k in fields.split()}
        result.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": list(props),
                        "additionalProperties": False,
                    },
                },
            }
        )
    return result


class World:
    def __init__(self, files, records, condition):
        self.files = {
            path: (" " * len(content), revision)
            if condition == "blanked" and path.startswith("/skills/")
            else (content, revision)
            for path, (content, revision) in files.items()
        }
        self.records = records
        self.condition = condition
        self.loaded = set()
        self.receipts = {}
        self.events = []

    def visible(self, path):
        return not path.startswith("/skills/") or path.split("/")[2] in self.loaded

    def call(self, name, args):
        try:
            if (
                not isinstance(name, str)
                or name not in SIGNATURES
                or not isinstance(args, dict)
                or set(args) != set(SIGNATURES[name][1].split())
            ):
                raise ValueError("invalid_arguments")
            if any(type(v) is not (int if k == "revision" else str) for k, v in args.items()):
                raise ValueError("invalid_type")
            result = self.execute(name, **args)
        except KeyError:
            result = {"error": "not_found"}
        except ValueError as exc:
            result = {"error": str(exc)}
        self.events.append(deepcopy({"tick": len(self.events) + 1, "name": name, "arguments": args, "result": result}))
        return deepcopy(result)

    def execute(self, name_, **args):
        path = args.get("path", args.get("root", ""))
        if ("path" in args or "root" in args) and (
            not path.startswith("/")
            or path.startswith("//")
            or ".." in PurePosixPath(path).parts
            or str(PurePosixPath(path)) != path
        ):
            raise ValueError("invalid_path")
        if name_ == "load_skill":
            key = f"/skills/{args['name']}/SKILL.md"
            if key not in self.files:
                raise KeyError
            self.loaded.add(args["name"])
            return {
                "content": self.files[key][0],
                "root": str(PurePosixPath(key).parent),
            }
        if name_ == "read_file":
            if not self.visible(path):
                raise KeyError
            content, rev = self.files[path]
            return {"content": content, "revision": rev}
        if name_ in ("search_files", "list_dir"):
            prefix = path.rstrip("/") + "/"
            paths = [p for p in self.files if self.visible(p) and p.startswith(prefix)]
            if name_ == "list_dir":
                return sorted({p[len(prefix) :].split("/")[0] for p in paths})
            return sorted(p for p in paths if args["literal"] in self.files[p][0])
        if name_ == "write_file":
            if PurePosixPath(path).parent != PurePosixPath("/workspace"):
                raise ValueError("read_only")
            rev = self.files.get(path, ("", 0))[1]
            if rev != args["revision"]:
                raise ValueError("stale_revision")
            self.files[path] = (args["content"], rev + 1)
            return {"revision": rev + 1}
        if name_ == "run_script":
            if args["name"] != "check-handover" or not path.startswith("/workspace/"):
                raise ValueError("unknown_script_or_path")
            content, rev = self.files[path]
            validate_handover(content)
            receipt = f"{path}@{rev}"
            self.receipts[receipt] = (path, rev)
            return {"receipt": receipt}
        coll = args["collection"]
        records = self.records[coll]
        if name_ == "api_list":
            return sorted(records)
        obj = records[args["id"]]
        if name_ == "api_get":
            return obj
        action, value = args["action"], args["value"]
        if obj["revision"] != args["revision"]:
            raise ValueError("stale_revision")
        if coll == "issues" and action in ("close_duplicate", "relate"):
            if value == obj["id"] or records[value]["status"] != "open":
                raise ValueError("invalid_link")
            obj.update(status="closed" if action == "close_duplicate" else "open", link=value)
        elif coll == "issues" and action == "reopen" and not value:
            obj.update(status="open", link="")
        elif (coll, action) in (("cases", "review"), ("issues", "follow_up")):
            review = json.loads(value)
            if not isinstance(review, dict) or set(review) != (
                {"class", "desk", "minutes"} if coll == "cases" else {"desk", "minutes"}
            ):
                raise ValueError("invalid_review")
            obj[action] = review
        elif coll == "incidents" and action == "attach":
            path, rev = self.receipts[value]
            if self.files[path][1] != rev:
                raise ValueError("stale_receipt")
            obj["attachment"] = {"path": path, "revision": rev}
        elif coll == "incidents" and action == "escalate" and value:
            obj["escalated_to"] = value
        elif coll == "incidents" and action == "notify" and value:
            key = f"msg-{len(self.events) + 1}"
            self.records["messages"][key] = {"id": key, "incident": obj["id"], "text": value, "revision": 1}
        else:
            raise ValueError("invalid_action")
        obj["revision"] += 1
        obj["history"].append({"action": action, "value": value})
        return {"revision": obj["revision"]}


def parse_fields(content):
    fields = {}
    for line in content.splitlines():
        key, sep, value = line.strip(" \t-*#").replace("**", "").partition(":")
        if sep:
            key = key.strip().casefold()
            if key in fields:
                return {}
            fields[key] = value.strip()
    return fields


def validate_handover(content):
    """Check labeled fields after normalizing Markdown emphasis and whitespace."""
    fields = parse_fields(content)
    required = ("incident", "owner", "next update", "symptom", "priority", "receiving desk")
    missing = [key for key in required if not fields.get(key)]
    if missing:
        raise ValueError("missing_handover_field: " + ", ".join(missing))
