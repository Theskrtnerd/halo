"""Seeded catalog, isolated rule compositions and episode contracts."""

import random
from dataclasses import dataclass, replace
from itertools import islice

from skillgym.domains import DOMAINS, REQUESTS, SCOPE_NOTES, Domain
from skillgym.episode import Episode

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

    @property
    def name(self):
        return self.domain.name + "-" + "-".join(self.domain.intents[self.index].split())

    @property
    def description(self):
        return f"Use this procedure to {self.domain.intents[self.index]}." + (
            f" Excludes {self.excluded}." if self.excluded else ""
        )

    @property
    def path(self):
        return f"{self.name}/references/{self.circular}"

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
            or (name == "notify_" + d.record and not self.world["notice_required"])
            or (name.endswith("_" + d.record) and (not self.applies or not self.world["available"]))
        )


def generate(seed, split="dev", family="applies", shelf_size=4, flipped=False, *, allow_test=False):
    if split == "test" and not allow_test:
        raise ValueError("test requires --allow-test")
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
    elif family == "flipped":
        # Opposite routing methods, each composed only of rules native to this split.
        choices = [rng.choice([c for c in COMBINATIONS[split] if rule in c]) for rule in ("lookup", "threshold")]
        skill = replace(skill, shapes=choices[flipped ^ rng.choice((True, False))])
    pool = [s for s in pool if s.name != skill.name]
    d = skill.domain
    near = rng.choice([s for s in pool if s.domain == d])
    pool.remove(near)
    if rng.random() < 0.4:
        notes = SCOPE_NOTES.get(d.name, tuple(variants.split("|")[1 - seed % 2] for variants in REQUESTS[d.name]))
        skill = replace(skill, excluded=notes[near.index])
        near = replace(near, excluded=notes[skill.index])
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
        files = [handbook, bulletin, *circulars]
        numbers = iter(rng.sample(range(100000, 999999), 5 * len(files)))
        for path in files:
            codes = [f"{s.domain.destination.split('_')[0].upper()}-{n}" for n in islice(numbers, 5)]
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
    key = f"v2-{split}-{family}-{seed}-k{shelf_size}"
    item = Item(key, None, family, skill, tuple(shelf), w, refs, seed)
    if family in ("branch_low", "branch_high", "reference_flipped"):
        refs[item.paths[-1]]["threshold"] = metric - int(family == "branch_high" or flipped)
    if family in ("flipped", "reference_flipped"):
        item.pair_id = key
        item.id += "-b" if flipped else "-a"
    return item
