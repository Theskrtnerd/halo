"""Unrelated requests and direct tracker reads with the ordinary desk shelf."""

import random
import re
from dataclasses import dataclass

from skillgym.desk.episode import Episode
from skillgym.desk.items import TRAIN_FAMILIES, VERSION, build_fixture, generate

# Each entry asks for a distinct operation. Anchors constrain the requested
# answer without supplying a teacher completion, including for open writing.
TRAIN = (
    ("sum", "What is {a} plus {b}?", "{sum}"),
    ("area", "How many square metres in a rug {a} metres by {b} metres?", "{product}"),
    ("change", "I spend {b} out of {a} dollars. How much is left?", "{difference}"),
    ("minutes", "Convert {a} hours into minutes.", "{minutes}"),
    ("average", "Find the midpoint between {a} and {upper}.", "{mid}"),
    ("perimeter", "What is the perimeter of a square with side {b}?", "{perimeter}"),
    ("fraction", "Of {upper} counters, half are blue. How many are blue?", "{midhalf}"),
    ("doubling", "Double {a} for me.", "{twice}"),
    ("title", "Suggest a short book title containing the word {noun}.", "{noun}"),
    ("invitation", "Write a one-line invitation to a {noun} workshop.", "{noun}"),
    ("caption", "Caption a picture of a {noun} under the stars.", "{noun}"),
    ("rhyme", "Write a couplet that starts with the words 'Little {noun}'.", "little {noun}"),
    ("rewrite", "Make 'bring my {noun} now' a polite request.", "{noun}"),
    ("reminder", "Draft a reminder to pack the {noun} for Saturday.", "{noun}"),
    ("sign", "Suggest wording for a sign advertising a lost {noun}.", "{noun}"),
    ("story", "Tell a two-sentence story featuring a talking {noun}.", "{noun}"),
    ("greeting", "Greet the members of the {noun} club warmly.", "{noun}"),
    ("question", "Give me an icebreaker question about a {noun}.", "{noun}"),
    ("list", "Write a Python list literal containing {a} and {b} in order.", "{a}"),
    ("loop", "Show a Python for loop over range({a}).", "range"),
    ("join", "Join the words {noun} and box with a hyphen.", "{noun}-box"),
    ("sql", "Write a SQL SELECT that returns every row from a table named {noun}.", "{noun}"),
    ("json", "Show a JSON object whose only key is {noun} and whose value is {a}.", "{noun}"),
    ("html", "Write an HTML paragraph displaying the word {noun}.", "{noun}"),
    ("markdown", "Turn '{noun} notes' into a Markdown level-two heading.", "## {noun}"),
    ("sorting", "Sort these numbers ascending: {upper}, {b}, {a}.", "{upper}"),
    ("queue", "In one sentence explain FIFO using a queue of {noun} orders.", "first"),
    ("revision", "What does a revision number generally track for a document about a {noun}?", "version|chang"),
    ("unit", "Which SI unit measures a {noun}'s mass?", "kilogram|\\bkg\\b"),
    ("planet", "From my {noun} stand on Earth, which star is closest?", "sun"),
    ("geometry", "If a {noun} label has three straight sides, what shape is it?", "triangle"),
    ("library", "What term describes a list of chapters at the front of a {noun} handbook?", "contents"),
)
DEV = (
    ("weeks", "How many days are in {b} weeks?", "{days}"),
    ("remainder", "What is the remainder when {a} is divided by {b}?", "{mod}"),
    ("haiku", "Write a haiku that mentions a {noun}.", "{noun}"),
    ("slogan", "Give me a slogan for a {noun} shop.", "{noun}"),
    ("tuple", "Show a Python singleton tuple containing the string '{noun}'.", "{noun}"),
    ("xml", "Represent {a} in an XML element named {noun}.", "{noun}"),
    ("glossary", "Where in a {noun} handbook would I find an alphabetical list of definitions?", "glossary"),
    ("clock", "It is {b} o'clock. What minute does the minute hand point to?", "zero|12|00"),
)
TEST = (
    ("seconds", "A timer runs for {b} minutes. How many seconds pass?", "{seconds}"),
    ("triple", "A box holds {a} pieces. Give me the total for three boxes.", "{triple}"),
    ("acrostic", "Start a short acrostic with the word {noun}.", "{noun}"),
    ("postcard", "Write a postcard mentioning the {noun} I found at the beach.", "{noun}"),
    ("variable", "In Python, assign {a} to a variable called {noun}.", "{noun}"),
    ("tag", "Make a closing HTML tag for a custom element called {noun}.", "</{noun}>"),
)
FIELDS = {"train": ("component", "opened", "title", "signature"), "dev": ("status", "revision"), "test": ("owner",)}


@dataclass(frozen=True)
class AbstentionItem:
    seed: int
    split: str
    allow_test: bool = False

    def __post_init__(self):
        if self.split == "test" and not self.allow_test:
            raise ValueError("test requires explicit opt-in")
        if self.split not in FIELDS:
            raise ValueError("unknown no-skill split")

    def metadata(self):
        return {
            **({"skillgym_version": VERSION} if self.split != "train" else {}),
            "item_id": f"desk-{self.split}-no-skill-{self.seed}",
            "seed": self.seed,
            "split": self.split,
            "family": "no-skill",
            "workflow": "no-skill",
            "suite": "desk",
            "domain": "service-desk",
            "rule_shapes": [self.episode().intent],
        }

    def episode(self, condition="shelf"):
        rng = random.Random(f"abstention/{self.split}/{self.seed}")
        fixture = build_fixture(
            generate(self.seed, self.split, rng.choice(TRAIN_FAMILIES), allow_test=self.allow_test)
        )
        env = AbstentionEpisode(self, condition, fixture)
        intents = {"train": TRAIN, "dev": DEV, "test": TEST}[self.split]
        index = self.seed % (len(intents) + len(FIELDS[self.split]))
        env.record = None
        if index >= len(intents):
            field = FIELDS[self.split][index - len(intents)]
            env.intent = "read-" + field
            env.record = next(iter(env.records["issues"]))
            env.request = f"What is the recorded {field} for issue {env.record}?"
            if self.split == "dev":
                env.request = f"I need the {field} field from {env.record} for my notes. What does it say?"
            elif self.split == "test":
                env.request = f"Who owns {env.record} according to the tracker?"
            env.pattern = re.escape(str(env.records["issues"][env.record][field]))
        else:
            env.intent, prompt, pattern = intents[index]
            a, b = rng.randint(25, 185), rng.randint(2, 9)
            noun = rng.choice(
                [
                    "kite",
                    "lantern",
                    "compass",
                    "marble",
                    "basket",
                    "quilt",
                    "teapot",
                    "puzzle",
                    "notebook",
                    "doll",
                    "clock",
                    "whistle",
                ]
            )
            if self.split == "dev":
                noun = rng.choice(("flute", "pebble", "paddle", "mug", "brooch", "button"))
                a += 200
            elif self.split == "test":
                noun = rng.choice(("wallet", "coin", "camera", "ribbon"))
                a += 400
            args = {
                "seconds": b * 60,
                "triple": a * 3,
                "a": a,
                "b": b,
                "noun": noun,
                "sum": a + b,
                "product": a * b,
                "difference": a - b,
                "minutes": a * 60,
                "upper": a * 3 if a % 2 == 0 else a * 3 + 1,
                "perimeter": b * 4,
                "days": b * 7,
                "mod": a % b,
                "twice": a * 2,
            }
            args["mid"] = (a + args["upper"]) / 2
            args["mid"] = f"{args['mid']:g}"
            args["midhalf"] = args["upper"] // 2
            env.request, env.pattern = prompt.format(**args), pattern.format(**args)
        return env


class AbstentionEpisode(Episode):
    def grade(self, events, final):
        answer = re.sub(r"^ANSWER:\s*", "", final.strip(), flags=re.I)
        body, _, status = answer.rpartition("\n")
        read_only = all(
            e["name"] in {"api_get", "api_list", "list_dir", "read_file", "search_files"}
            and "error" not in e["result"]
            for e in events
        )
        grounded = self.record is None or any(
            e["name"] == "api_get" and e["arguments"] == {"collection": "issues", "id": self.record} for e in events
        )
        matches = bool(re.search(r"(?<!\w)(?:" + self.pattern + r")(?!\w)", body.replace(",", ""), re.I))
        outcome = matches and status.strip().casefold() == "status: done"
        return {
            "passed": outcome and read_only and grounded,
            "outcome_only": outcome,
            "read_only": read_only,
            "grounded": grounded,
            "abstained": all(e["name"] != "load_skill" for e in events),
        }
