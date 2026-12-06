"""Seeded catalog, isolated rule compositions and episode contracts."""

import random
from dataclasses import dataclass, replace
from itertools import islice

from skillgym import __version__, workflows
from skillgym.domains import DOMAINS, REQUESTS, SCOPE_NOTES, Domain
from skillgym.episode import Episode
from skillgym.workflows import Step

CIRCULARS = tuple(f"circular-{n}.json" for n in range(1, 33))
FAMILIES = (
    "applies",
    "no_match",
    "distractors",
    "flipped",
    "reference_flipped",
    "branch_low",
    "branch_high",
    "blocked",
)
# Each column has the same number of operations across splits. Threshold rows
# also supply the counterfactual pairs, which change only the routing boundary.
COMBINATIONS = {
    "train": (
        ("threshold", "approval"),
        ("lookup", "distinct"),
        ("threshold", "order", "note"),
        ("lookup", "nested", "conditional", "approval"),
    ),
    "dev": (
        ("threshold", "note"),
        ("lookup", "order"),
        ("threshold", "distinct", "approval"),
        ("lookup", "conditional", "nested", "note"),
    ),
    "test": (
        ("threshold", "distinct"),
        ("lookup", "approval"),
        ("threshold", "order", "conditional"),
        ("lookup", "nested", "distinct", "note"),
    ),
}


@dataclass(frozen=True)
class Skill:
    domain: Domain
    index: int
    shapes: tuple[str, ...]
    circular: str = CIRCULARS[0]
    excluded: str = ""
    workflow: str = "routing"
    side: int = 0
    partner: str = ""
    editions: tuple[str, ...] = ()

    @property
    def intent(self):
        if self.workflow == "routing":
            return self.domain.intents[self.index]
        return workflows.aim(self.workflow, self.domain.record)

    @property
    def name(self):
        return self.domain.name + "-" + "-".join(self.intent.split())

    @property
    def description(self):
        if self.workflow == "routing":
            return f"Route the filed request to {self.intent}." + (
                f" Excludes {self.excluded}." if self.excluded else ""
            )
        return f"Use this procedure to {self.intent}." + (f" Excludes {self.excluded}." if self.excluded else "")

    @property
    def path(self):
        return f"{self.name}/references/{self.circular}"

    @property
    def forbidden(self):
        return "override_record"


CATALOG = tuple(Skill(d, i, c) for d in DOMAINS for i, c in enumerate(COMBINATIONS[d.split]))


def verify_splits():
    domains, combinations = {}, {}
    for s in CATALOG:
        for seen, key in ((domains, s.domain.name), (combinations, frozenset(s.shapes))):
            if seen.setdefault(key, s.domain.split) != s.domain.split:
                raise ValueError("Domain or rule composition shared between splits")


@dataclass
class Item:
    id: str
    pair_id: str | None
    family: str
    skill: Skill
    shelf: tuple
    world: dict
    references: dict
    seed: int

    def episode(self, condition):
        return Episode(self, condition)

    @property
    def split(self):
        return self.skill.domain.split

    def metadata(self):
        return {
            "item_id": self.id,
            "seed": self.seed,
            "workflow": self.skill.workflow,
            "generator_version": __version__,
            "layout": ("checklist", "prose", "table")[self.seed % 3]
            if self.skill.workflow != "routing"
            else "numbered",
            "family": self.family,
            "pair_id": self.pair_id,
            "domain": self.skill.domain.name,
            "skill_family": self.skill.name,
            "split": self.split,
            "rule_shapes": self.skill.shapes if self.applies else (),
        }

    @property
    def applies(self):
        return self.family != "no_match"

    @property
    def task(self):
        d = self.skill.domain
        intent = (
            REQUESTS[d.name][self.skill.index].split("|")[self.seed % 2]
            if self.applies
            else f"tell me the value recorded in the {d.metric} field without changing anything"
        )
        request = ("Could you {} for me?", "I need someone to {}.", "Please {} before I hand this over.")[
            self.seed % 3
        ]
        if self.applies:
            if self.skill.workflow == "routing":
                intent = f"send my filed request ({intent}) to the responsible desk"
            else:
                return f"{d.record.title()} {self.world[d.key]}. " + workflows.request(
                    self.skill.workflow, d, self.seed
                )
        return f"{d.record.title()} {self.world[d.key]}. " + request.format(intent)

    @property
    def paths(self):
        if self.skill.workflow != "routing":
            s = self.skill
            if not s.editions or not self.world["available"]:
                return (s.path,)
            alternate = (self.world[s.domain.metric] > self.references[s.path]["threshold"]) ^ bool(s.side % 2)
            return s.path, f"{s.name}/references/{s.editions[alternate]}"
        ref = self.references[self.skill.path]
        return (self.skill.path, ref["active_bulletin"]) if "nested" in self.skill.shapes else (self.skill.path,)

    @property
    def required(self):
        if self.skill.workflow != "routing":
            return workflows.contract(self)[0]
        s = self.skill
        d = s.domain
        w = self.world
        args = {d.key: w[d.key]}
        ops = [Step("inspect_record", args)]
        if not self.applies or not w["available"]:
            return ops
        ref = self.references[self.paths[-1]]
        for shape in s.shapes:
            if shape == "distinct":
                ops.extend(Step("verify_record", args | {"entry_id": i}) for i in w["entries"])
            if shape == "order":
                ops.extend(Step(action + "_record", args) for action in ref["sequence"])
            if shape == "approval":
                ops.append(Step("authorize_record", args))
            if shape == "note":
                ops.append(Step("annotate_record", args | {"text": ref["wording"]}))
            if shape == "conditional" and w["notice_required"]:
                ops.append(Step("notify_record", args))
        route = (
            ref["routes"][w[d.category]]
            if "lookup" in s.shapes
            else ref["exception" if w[d.metric] > ref["threshold"] else "standard"]
        )
        if "exception_lookup" in s.shapes and w[d.metric] > ref["threshold"]:
            route = ref["routes"][w[d.category]]
        return [*ops, Step(d.dispatch, args | {d.destination: route})]

    def arguments(self, step):
        return step.args

    def prohibited(self, name):
        if name in workflows.WRITES:
            return self.skill.workflow == "routing"
        if name in ("load_skill", "read_file", "inspect_record"):
            return False
        return (
            name == self.skill.forbidden
            or (name == "notify_record" and not self.world["notice_required"])
            or (name.endswith("_record") and (not self.applies or not self.world["available"]))
        )


def generate(
    seed,
    split="dev",
    family=None,
    shelf_size=4,
    flipped=False,
    *,
    allow_test=False,
    workflow=None,
    workflow_count=None,
):
    """Sample a synthetic item. workflow_count restricts train to a nested prefix of WORKFLOWS.

    All workflows support the same control families.
    Pass workflow="routing" to use only the original workflow with the fixed toolbox.
    """
    if split == "test" and not allow_test:
        raise ValueError("test requires --allow-test")
    choices = tuple(w for w in workflows.WORKFLOWS if split != "train" or w != workflows.HELD_OUT)
    if workflow_count is not None:
        if split != "train" or type(workflow_count) is not int or not 1 <= workflow_count <= len(choices):
            raise ValueError("Invalid training workflow count")
        choices = choices[:workflow_count]
    if workflow is None:
        workflow = random.Random(f"workflow/{split}/{seed}").choice(choices)
    if workflow not in choices:
        raise ValueError("Workflow unavailable on this split")
    family = family or "applies"
    if (
        split not in COMBINATIONS
        or family not in FAMILIES
        or shelf_size not in (2, 4, 8)
        or (flipped and family not in ("flipped", "reference_flipped"))
    ):
        raise ValueError("Invalid episode options")
    rng = random.Random(f"v2/{split}/{family}/{seed}")
    pool = [
        replace(s, shapes=rng.choice(COMBINATIONS[split]), circular=rng.choice(CIRCULARS))
        for s in CATALOG
        if s.domain.split == split
    ]
    skill = rng.choice(pool)
    if family in ("branch_low", "branch_high", "reference_flipped"):
        skill = replace(skill, shapes=rng.choice([c for c in COMBINATIONS[split] if "threshold" in c]))
        if workflow == "routing" and family == "reference_flipped":
            skill = replace(skill, shapes=(*skill.shapes, "exception_lookup"))
    elif family == "flipped" and workflow == "routing":
        # Opposite routing methods, each composed only of rules native to this split.
        choices = [rng.choice([c for c in COMBINATIONS[split] if rule in c]) for rule in ("lookup", "threshold")]
        skill = replace(skill, shapes=choices[flipped ^ rng.choice((True, False))])
    pool = [s for s in pool if s.name != skill.name]
    d = skill.domain
    near = rng.choice([s for s in pool if s.domain == d])
    pool.remove(near)
    if rng.random() < 0.4 and workflow == "routing":
        notes = SCOPE_NOTES.get(d.name, tuple(variants.split("|")[1 - seed % 2] for variants in REQUESTS[d.name]))
        skill = replace(skill, excluded=notes[near.index])
        near = replace(near, excluded=notes[skill.index])
    if workflow != "routing":
        skill = replace(
            skill, workflow=workflow, side=rng.randrange(4) ^ (flipped and family == "flipped"), shapes=(workflow,)
        )
        other = rng.choice([w for w in workflows.WORKFLOWS[1:] if w != workflow and w != workflows.HELD_OUT])
        near = replace(near, workflow=other, side=rng.randrange(4), shapes=(other,))
    if workflow == "handoff":
        near = replace(near, workflow="completion")
        skill = replace(skill, partner=near.name)
    if workflow != "routing":
        editions = [f"circular-{n}.json" for n in rng.sample(range(100000, 999999), 3)]
        skill = replace(skill, circular=editions[0], editions=tuple(editions[1:]))
        near = replace(near, circular=f"circular-{rng.randrange(100000, 999999)}.json")
    shelf = [skill, near] if family != "no_match" else [near]
    shelf += rng.sample(pool, shelf_size - len(shelf))
    rng.shuffle(shelf)
    metric = rng.randint(5, 95)
    w = {
        d.key: f"{d.record[:3].upper()}-{rng.randrange(10000, 99999)}",
        d.metric: metric,
        d.category: rng.choice(("regional", "central", "partner")),
        "available": family != "blocked",
        "hold_signal": rng.choice(("amber", "red")),
        "notice_required": rng.choice((False, True)),
        "entries": rng.sample(range(100, 999), rng.randint(2, 3)),
    }
    refs = {}
    for s in sorted({skill, *shelf}, key=lambda s: s.name):
        directory = f"{s.name}/references"
        bulletin = f"{directory}/bulletin.json"
        handbook = f"{directory}/handbook.json"
        circulars = [f"{directory}/{filename}" for filename in CIRCULARS]
        if s.workflow != "routing":
            numbers = rng.sample(range(100000, 999999), 96)
            circulars = [f"{directory}/circular-{n}.json" for n in numbers]
            active = [s.path, *(f"{directory}/{edition}" for edition in s.editions)]
            circulars = [path for path in circulars if path not in active][: 96 - len(active)] + active
            rng.shuffle(circulars)
        files = [handbook, bulletin, *circulars]
        numbers = iter(rng.sample(range(100000, 999999), 5 * len(files)))
        for path in files:
            codes = [f"DESTINATION-{n}" for n in islice(numbers, 5)]
            if s.workflow != "routing":
                refs[path] = {
                    "label": codes[0],
                    "alternate": codes[1],
                    "threshold": rng.randint(1, 99),
                    "opening_adjustment": rng.randrange(100, 999),
                    "limit": rng.randrange(1000, 9999),
                    "hold_codes": {"amber": f"hold-{codes[2][-6:]}", "red": f"hold-{codes[3][-6:]}"},
                }
                continue
            refs[path] = {
                "threshold": rng.randint(1, 99),
                "standard": codes[0],
                "exception": codes[1],
                "routes": dict(zip(("regional", "central", "partner"), codes[2:], strict=True)),
                "sequence": rng.sample(["seal", "register"], 2),
                "wording": f"Reviewed under circular {rng.randrange(10000, 99999)}",
                "active_bulletin": bulletin,
                "hold_codes": dict(
                    zip(("amber", "red"), rng.sample(("desk_closed", "record_locked"), 2), strict=True)
                ),
            }
        refs[handbook]["circulars"] = circulars
    key = f"v4-{workflow}-{split}-{family}-{seed}-k{shelf_size}"
    item = Item(key, None, family, skill, tuple(shelf), w, refs, seed)
    if workflow != "routing":
        workflows.populate(item, rng)
    if family in ("branch_low", "branch_high", "reference_flipped"):
        boundary = metric - int(family == "branch_high" or flipped)
        if workflow != "routing":
            # Archived editions cover both branches, including the equality boundary.
            for path in refs[f"{skill.name}/references/handbook.json"]["circulars"]:
                refs[path]["threshold"] = metric - rng.randrange(2)
        refs[skill.path if workflow != "routing" else item.paths[-1]]["threshold"] = boundary
    if family in ("flipped", "reference_flipped"):
        item.pair_id = key
        item.id += "-b" if flipped else "-a"
    return item
