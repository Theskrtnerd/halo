"""Skill catalog, rule graphs, split isolation and deterministic episode generation."""

import random
from dataclasses import dataclass
from itertools import permutations

FAMILIES = ("applies", "no_match", "distractors", "flipped", "branch_low", "branch_high", "blocked")


@dataclass(frozen=True)
class Domain:
    name: str
    split: str
    records: tuple[str, str, str]
    metric: str
    metric_max: int
    dispatch: str
    intents: tuple[str, str, str]

    def build_world(self, rng, available):
        value = rng.randint(1, self.metric_max)
        return {"case": f"{self.name}-{rng.getrandbits(20):05x}", "value": value, "available": available}


DOMAINS = (
    Domain(
        "refund",
        "train",
        ("receipt", "payment", "return"),
        "cents",
        20000,
        "route_refund",
        ("reverse charge", "exchange credit", "release refund"),
    ),
    Domain(
        "inventory",
        "train",
        ("lot", "bin", "shipment"),
        "units",
        250,
        "adjust_stock",
        ("recount lot", "transfer stock", "retire lot"),
    ),
    Domain(
        "access",
        "train",
        ("account", "badge", "role"),
        "duration",
        96,
        "route_access",
        ("renew access", "transfer access", "restore access"),
    ),
    Domain(
        "expense",
        "dev",
        ("claim", "invoice", "ledger"),
        "cents",
        20000,
        "route_claim",
        ("settle claim", "amend claim", "reopen claim"),
    ),
    Domain(
        "appointment",
        "dev",
        ("slot", "booking", "roster"),
        "minutes",
        180,
        "assign_slot",
        ("move booking", "extend booking", "release booking"),
    ),
    Domain(
        "incident",
        "dev",
        ("alert", "service", "log"),
        "severity",
        10,
        "assign_incident",
        ("triage alert", "reopen alert", "handoff alert"),
    ),
    Domain(
        "vendor",
        "test",
        ("supplier", "contract", "audit"),
        "volume",
        900,
        "enroll_vendor",
        ("renew contract", "amend contract", "activate contract"),
    ),
    Domain(
        "moderation",
        "test",
        ("post", "appeal", "history"),
        "reports",
        50,
        "route_review",
        ("review appeal", "transfer appeal", "close appeal"),
    ),
    Domain(
        "freight",
        "test",
        ("cargo", "carrier", "manifest"),
        "weight",
        600,
        "route_freight",
        ("release cargo", "divert cargo", "recall cargo"),
    ),
)


@dataclass(frozen=True)
class Step:
    label: str
    tool: str
    prerequisites: tuple[str, ...] = ()
    # Field names in the skill reference. Dispatch selects one using the metric.
    fields: tuple[str, ...] = ()
    threshold_field: str | None = None


@dataclass(frozen=True)
class Skill:
    domain: Domain
    intent: str
    steps: tuple[Step, ...]
    forbidden: str

    @property
    def name(self):
        return self.intent.replace(" ", "-")

    @property
    def description(self):
        return f"Process a request to {self.intent} in the {self.domain.name} register."

    @property
    def path(self):
        return f"policies/{self.name}.json"

    def active_steps(self, world):
        return self.steps if world["available"] else self.steps[:1]

    def prohibited(self, tool, world):
        return tool == self.forbidden or (
            not world["available"] and tool in (self.domain.dispatch, "stamp_" + self.domain.name)
        )


def _skill(domain, index):
    steps = [Step("check", "inspect_" + domain.records[0])]
    previous = ("check",)
    for i, record in enumerate(domain.records[1 : index + 2]):
        label = f"lookup{i + 1}"
        steps.append(Step(label, "inspect_" + record, previous))
        if index == 2:
            previous = (label,)
    prerequisites = tuple(step.label for step in steps)
    # Each split holds out a different number of mandatory signed ledger entries.
    for i in range(("train", "dev", "test").index(domain.split)):
        label = f"stamp{i + 1}"
        steps.append(Step(label, "stamp_" + domain.name, prerequisites, (label,)))
        prerequisites = (label,)
    steps.append(Step("finish", domain.dispatch, prerequisites, ("standard", "exception"), "threshold"))
    return Skill(domain, domain.intents[index], tuple(steps), "override_" + domain.name)


CATALOG = tuple(_skill(d, i) for d in DOMAINS for i in range(3))


def canonical(skill):
    """Encode operation roles, reference arities and DAG edges without domain vocabulary."""

    # Current workflows have at most six nodes. Minimize over possible node
    # numberings so renaming or reordering independent lookups cannot hide overlap.
    def signature(order):
        positions = {step.label: i for i, step in enumerate(order)}
        return tuple((len(step.fields), tuple(sorted(positions[p] for p in step.prerequisites))) for step in order)

    return min(signature(order) for order in permutations(skill.steps))


def verify_splits():
    seen = {}
    for skill in CATALOG:
        split = skill.domain.split
        if seen.setdefault(canonical(skill), split) != split:
            raise ValueError("Canonical workflow occurs in multiple splits")


@dataclass
class Item:
    id: str
    pair_id: str | None
    family: str
    skill: Skill
    shelf: tuple[Skill, ...]
    world: dict
    references: dict
    seed: int

    @property
    def applies(self):
        return self.skill.intent == self.intent

    @property
    def task(self):
        return f"Please {self.intent} for case {self.world['case']}."

    @property
    def intent(self):
        return self.skill.intent if self.family != "no_match" else "inspect " + self.skill.domain.records[0] + " only"

    def arguments(self, step):
        args = {"case": self.world["case"]}
        if step.fields:
            ref = self.references[self.skill.path]
            index = int(step.threshold_field is not None and self.world["value"] > ref[step.threshold_field])
            args["value"] = ref[step.fields[index]]
        return args

    @property
    def required(self):
        if not self.applies:
            return self.skill.steps[:1]
        return self.skill.active_steps(self.world)


def generate(seed, split="dev", family="applies", shelf_size=4, flipped=False):
    if (
        split not in ("train", "dev", "test")
        or family not in FAMILIES
        or shelf_size not in (2, 4, 8)
        or (flipped and family != "flipped")
    ):
        raise ValueError("Invalid episode family, flip or shelf size")
    rng = random.Random(f"{split}/{family}/{seed}")
    pool = [s for s in CATALOG if s.domain.split == split]
    skill = rng.choice(pool)
    near = rng.choice([s for s in pool if s.domain == skill.domain and s != skill])
    shelf = [near] if family == "no_match" else [skill, near]
    shelf += rng.sample([s for s in pool if s != skill and s not in shelf], shelf_size - len(shelf))
    rng.shuffle(shelf)
    world = skill.domain.build_world(rng, available=family != "blocked")
    value = world["value"]
    refs = {}
    for s in sorted({*shelf, skill}, key=lambda s: s.name):
        low = family == "branch_low" or family == "flipped"
        high = family == "branch_high"
        threshold = (
            value + rng.randint(0, 15)
            if low
            else value - rng.randint(1, 15)
            if high
            else rng.randint(1, skill.domain.metric_max)
        )
        refs[s.path] = {k: f"{k}-{rng.getrandbits(32):08x}" for step in s.steps for k in step.fields}
        refs[s.path][s.steps[-1].threshold_field] = threshold
    if flipped:
        refs[skill.path]["threshold"] = value - 1
    key = f"{split}-{family}-{seed}-k{shelf_size}"
    return Item(
        key + ("-b" if flipped else "-a") if family == "flipped" else key,
        key if family == "flipped" else None,
        family,
        skill,
        tuple(shelf),
        world,
        refs,
        seed,
    )
