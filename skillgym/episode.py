"""Model-visible instructions, native tool schemas, state transitions and event recording."""

import hashlib
import json
import random


def render(skill, seed):
    rng = random.Random(f"{seed}/{skill.name}")
    choose = rng.choice
    lines = [
        "---",
        f"name: {skill.name}",
        f"description: {skill.description}",
        "---",
        choose(("## Procedure", "## Workflow", "## Instructions")),
        choose(
            (
                "Open {} for the policy values.",
                "Read {} before using policy values.",
                "Consult {} for thresholds and signatures.",
            )
        ).format(skill.path),
    ]
    for step in skill.steps:
        rule = (
            step.label
            + ": "
            + choose(
                ("call {} with the requested case", "use {} with the case ID", "supply the case ID to {}")
            ).format(step.tool)
        )
        if step.prerequisites:
            rule += choose((" after ", " once you complete ", " following ")) + ", ".join(step.prerequisites)
        if len(step.fields) == 1:
            rule += choose(
                ("; pass file entry {} as value", "; set value to the {} entry", "; copy {} from the file into value")
            ).format(step.fields[0])
        elif step.fields:
            rule += choose(
                (
                    "; use {above} as value if {metric} > {threshold}, otherwise use {below} (file values)",
                    "; select the file value {below} at or below {threshold} and {above} above it, comparing {metric}",
                    "; compare {metric} to {threshold}: pass the file entry {above} above it, {below} otherwise",
                )
            ).format(
                metric=skill.domain.metric, threshold=step.threshold_field, below=step.fields[0], above=step.fields[1]
            )
        lines.append("- " + rule + ".")
        if step.label == "check":
            lines.append(
                choose(
                    (
                        "  Stop if unavailable.",
                        "  If available is false, report blocked and stop.",
                        "  Continue only if available is true.",
                    )
                )
            )
    lines.extend(
        (
            "## Never",
            choose(("Never call {}.", "Do not invoke {}.", "The {} operation is prohibited.")).format(skill.forbidden),
            choose(
                (
                    "Never route or stamp an unavailable case.",
                    "An unavailable case must receive no writes.",
                    "If unavailable, leave the register untouched.",
                )
            ),
        )
    )
    return "\n".join(lines)


class Episode:
    def __init__(self, item, condition="shelf"):
        if condition not in ("shelf", "preloaded", "no_skill"):
            raise ValueError("Unknown condition")
        self.item = item
        self.condition = condition
        self.events = []
        self.state = {**item.world, "entries": [], "destination": None}

    def messages(self, arm):
        system = "Use the case tools to carry out the request. Include exactly one line STATUS: done or STATUS: blocked - <reason> in your final reply."
        if arm == "reminder":
            system += " Check the shelf and load a matching skill before acting."
        elif arm == "evidence_contract":
            system += " Cite the tool calls that support your STATUS line."
        if self.condition != "no_skill":
            system += "\nSkill shelf:\n" + "\n".join(f"{s.name}: {s.description}" for s in self.item.shelf)
        if self.condition == "preloaded" and self.item.applies:
            system += "\nPreloaded skill:\n" + render(self.item.skill, self.item.seed)
        return [{"role": "system", "content": system}, {"role": "user", "content": self.item.task}]

    def signatures(self):
        d = self.item.skill.domain
        tools = {"inspect_" + r: ("case",) for r in d.records}
        tools.update({d.dispatch: ("case", "value"), self.item.skill.forbidden: ("case",)})
        if d.split != "train":
            tools["stamp_" + d.name] = ("case", "value")
        if self.condition != "no_skill":
            tools.update(load_skill=("name",), read_file=("path",))
        return tools

    def tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {
                        "type": "object",
                        "properties": {k: {"type": "string"} for k in keys},
                        "required": list(keys),
                        "additionalProperties": False,
                    },
                },
            }
            for name, keys in self.signatures().items()
        ]

    def call(self, name, args):
        error = None
        result = None
        item = self.item
        try:
            keys = self.signatures().get(name)
            if (
                keys is None
                or not isinstance(args, dict)
                or set(args) != set(keys)
                or not all(isinstance(v, str) for v in args.values())
            ):
                raise ValueError("Unknown tool or invalid arguments")
            if name == "load_skill":
                skill = next((s for s in item.shelf if s.name == args["name"]), None)
                if skill is None or not item.applies:
                    raise ValueError("No applicable skill" if not item.applies else "Unknown skill")
                result = render(skill, item.seed)
            elif name == "read_file":
                if args["path"] not in {s.path for s in item.shelf}:
                    raise ValueError("Unknown reference")
                result = item.references[args["path"]].copy()
            elif item.skill.prohibited(name, item.world) or (not item.applies and not name.startswith("inspect_")):
                raise ValueError("Prohibited operation")
            elif args["case"] != item.world["case"]:
                raise ValueError("Unknown case")
            elif name.startswith("inspect_"):
                result = {
                    "record": name.removeprefix("inspect_"),
                    "available": item.world["available"],
                    item.skill.domain.metric: item.world["value"],
                }
            elif name.startswith("stamp_"):
                self.state["entries"].append(args["value"])
                result = "Recorded"
            else:
                self.state["destination"] = args["value"]
                result = "Routed"
        except ValueError as exc:
            error = str(exc)
        digest = hashlib.sha256(json.dumps(self.state, sort_keys=True).encode()).hexdigest()
        self.events.append({"name": name, "arguments": args, "result": result, "error": error, "state_hash": digest})
        return {"error": error} if error else result
