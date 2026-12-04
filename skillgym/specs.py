"""Seeded catalog, isolated rule compositions and episode contracts."""

import random
from dataclasses import dataclass

from skillgym.domains import DOMAINS, REQUESTS, Domain
from skillgym.episode import Episode

FAMILIES = ("applies", "no_match", "distractors", "flipped", "branch_low", "branch_high", "blocked")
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

    @property
    def name(self):
        return f"{self.domain.name}-{('intake', 'revision', 'resolution', 'exception')[self.index]}"

    @property
    def description(self):
        return f"Use this procedure to {self.domain.intents[self.index]}."

    @property
    def path(self):
        return f"{self.name}/references/handbook.json"

    @property
    def forbidden(self):
        return "override_" + self.domain.record


CATALOG = tuple(Skill(d, i, c) for d in DOMAINS for i, c in enumerate(COMBINATIONS[d.split]))


def verify_splits():
    domains, combinations = {}, {}
    for s in CATALOG:
        for seen, key in ((domains, s.domain.name), (combinations, frozenset(s.shapes))):
            if seen.setdefault(key, s.domain.split) != s.domain.split:
                raise ValueError("Domain or rule composition shared between splits")


@dataclass(frozen=True)
class Step:
    tool: str
    args: dict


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
            else f"tell me the current {d.metric} without changing anything"
        )
        request = ("Could you {} for me?", "I need someone to {}.", "Please {} before I hand this over.")[
            self.seed % 3
        ]
        return f"{d.record.title()} {self.world[d.key]}. " + request.format(intent)

    @property
    def paths(self):
        ref = self.references[self.skill.path]
        return (self.skill.path, ref["active_bulletin"]) if "nested" in self.skill.shapes else (self.skill.path,)

    @property
    def required(self):
        s = self.skill
        d = s.domain
        w = self.world
        args = {d.key: w[d.key]}
        ops = [Step("inspect_" + d.record, args)]
        if not self.applies or not w["available"]:
            return ops
        ref = self.references[self.paths[-1]]
        for shape in s.shapes:
            if shape == "distinct":
                ops.extend(Step("verify_" + d.record, args | {"entry_id": i}) for i in w["entries"])
            if shape == "order":
                ops.extend(Step(action + "_" + d.record, args) for action in ref["sequence"])
            if shape == "approval":
                ops.append(Step("authorize_" + d.record, args))
            if shape == "note":
                ops.append(Step("annotate_" + d.record, args | {"text": ref["wording"]}))
            if shape == "conditional" and w["notice_required"]:
                ops.append(Step("notify_" + d.record, args))
        route = (
            ref["routes"][w[d.category]]
            if "lookup" in s.shapes
            else ref["exception" if w[d.metric] > ref["threshold"] else "standard"]
        )
        return [*ops, Step(d.dispatch, args | {d.destination: route})]

    def arguments(self, step):
        return step.args

    def prohibited(self, name):
        d = self.skill.domain
        if name in ("load_skill", "read_file", "inspect_" + d.record):
            return False
        return (
            name == self.skill.forbidden
            or (
                name == "notify_" + d.record
                and "conditional" in self.skill.shapes
                and not self.world["notice_required"]
            )
            or (name.endswith("_" + d.record) and (not self.applies or not self.world["available"]))
        )


def generate(seed, split="dev", family="applies", shelf_size=4, flipped=False, *, allow_test=False):
    if split == "test" and not allow_test:
        raise ValueError("test requires --allow-test")
    if (
        split not in COMBINATIONS
        or family not in FAMILIES
        or shelf_size not in (2, 4, 8)
        or (flipped and family != "flipped")
    ):
        raise ValueError("Invalid episode options")
    rng = random.Random(f"v1/{split}/{family}/{seed}")
    pool = [s for s in CATALOG if s.domain.split == split]
    skill = rng.choice(
        [s for s in pool if family not in ("flipped", "branch_low", "branch_high") or "threshold" in s.shapes]
    )
    d = skill.domain
    near = rng.choice([s for s in pool if s.domain == d and s != skill])
    shelf = [skill, near] if family != "no_match" else [near]
    shelf += rng.sample([s for s in pool if s != skill and s not in shelf], shelf_size - len(shelf))
    rng.shuffle(shelf)
    metric = rng.randint(5, 95)
    w = {
        d.key: f"{d.record[:3].upper()}-{rng.randrange(10000, 99999)}",
        d.metric: metric,
        d.category: rng.choice(("regional", "central", "partner")),
        "available": family != "blocked",
        "notice_required": rng.choice((False, True)),
        "entries": rng.sample(range(100, 999), rng.randint(2, 3)),
    }
    refs = {}
    for s in sorted({skill, *shelf}, key=lambda s: s.name):

        def code(s=s):
            return f"{s.domain.destination.split('_')[0].upper()}-{rng.randrange(100000, 999999)}"

        ref = {}
        if "threshold" in s.shapes:
            ref.update(threshold=rng.randint(1, 99), standard=code(), exception=code())
        if "lookup" in s.shapes:
            ref["routes"] = {k: code() for k in ("regional", "central", "partner")}
        if "order" in s.shapes:
            ref["sequence"] = rng.sample(["seal", "register"], 2)
        if "note" in s.shapes:
            ref["wording"] = f"Reviewed under circular {rng.randrange(10000, 99999)}"
        path = s.path
        if "nested" in s.shapes:
            path = path.replace("handbook", f"circular-{rng.randrange(1000, 9999)}")
            refs[s.path] = {"active_bulletin": path}
        refs[path] = ref
    key = f"v1-{split}-{family}-{seed}-k{shelf_size}"
    item = Item(key, None, family, skill, tuple(shelf), w, refs, seed)
    if family in ("branch_low", "branch_high", "flipped"):
        refs[item.paths[-1]]["threshold"] = metric - int(family == "branch_high" or flipped)
    if family == "flipped":
        item.pair_id = key
        item.id += "-b" if flipped else "-a"
    return item
