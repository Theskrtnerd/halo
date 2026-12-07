"""Compare generated dev requests and starting worlds with an exported training corpus."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from types import SimpleNamespace

from skillgym import desk, pilot
from skillgym.desk.abstention import AbstentionItem


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).digest()


def opening(messages):
    return signature([(message["role"], message["content"]) for message in messages[:2]])


def tokens(request):
    return frozenset(re.findall(r"\w+", request.casefold()))


def summarize(values):
    ordered = sorted(values)
    return {
        "at_or_above_0.80": sum(value >= 0.80 for value in values),
        **{
            key: ordered[math.ceil(len(values) * p) - 1]
            for key, p in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1))
        },
    }


def audit(path, seeds, pairs):
    from rapidfuzz import fuzz, process  # noqa: PLC0415 -- optional audit dependency

    requests, ids, openings, fixtures = set(), set(), set(), set()
    active_documents = defaultdict(set)
    count = 0
    replayed = 0
    training_digest = hashlib.sha256()
    with path.open() as stream:
        for count, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError(f"Unexpected split on row {count}")
            q = row["prompt"][1]["content"]
            requests.add(q)
            ids.add(row["item_id"])
            openings.add(opening(row["prompt"]))
            family = row["family"]
            if family not in desk.FAMILIES and family != "no-skill":
                continue
            item = (
                AbstentionItem(row["seed"], "train")
                if family == "no-skill"
                else desk.generate(row["seed"], "train", family, row["flipped"], allow_family_training=True)
            )
            env = item.episode()
            if env.request != q or opening(env.messages()) != opening(row["prompt"]):
                raise ValueError(f"Training replay mismatch on row {count}")
            fixtures.add(signature([env.initial, env.original_files]))
            if family != "no-skill":
                for filename in ("SKILL.md", "desk-note.md"):
                    active_documents[family, filename].add(env.original_files[f"/skills/{family}/{filename}"][0])
            training_digest.update(
                signature([item.metadata(), env.messages(), env.shelf, env.initial, env.original_files, env.variant])
            )
            replayed += 1

    if not replayed:
        raise ValueError("No replayable desk or abstention training fixtures in export")
    words = {tokens(q) for q in requests}
    strings = sorted(q.casefold() for q in requests)

    @cache
    def nearest(q):
        a = tokens(q)
        word = max(len(a & b) / len(a | b) for b in words)
        char = process.extractOne(q.casefold(), strings, scorer=fuzz.ratio)[1] / 100
        return word, char

    blocks = {}
    for seed in seeds:
        options = SimpleNamespace(
            suite="desk",
            split="dev",
            allow_test=False,
            seed=seed,
            n=pairs * 2 * len(desk.FAMILIES),
            families=desk.FAMILIES,
        )
        groups = {
            "desk-shelf": pilot.items(options),
            "desk-blanked": pilot.items(options),
            "abstention-shelf": (AbstentionItem(seed + i, "dev") for i in range(2 * pairs)),
        }
        blocks[seed] = {}
        for group, items in groups.items():
            counts = Counter()
            similarities = []
            for item in items:
                env = item.episode(group.split("-")[1])
                shelf = item.episode() if group.endswith("blanked") else env
                counts["items"] += 1
                counts["same_id"] += item.metadata()["item_id"] in ids
                counts["same_request"] += env.request in requests
                counts["same_opening"] += opening(env.messages()) in openings
                counts["same_shelf_fixture"] += signature([shelf.initial, shelf.original_files]) in fixtures
                if group == "desk-shelf":
                    for filename, key in (
                        ("SKILL.md", "shared_active_guide"),
                        ("desk-note.md", "shared_active_reference"),
                    ):
                        body = shelf.original_files[f"/skills/{item.family}/{filename}"][0]
                        counts[key] += body in active_documents[item.family, filename]
                similarities.append(nearest(env.request))
            word, char = zip(*similarities, strict=True)
            blocks[seed][group] = dict(
                counts, word_set_jaccard=summarize(word), character_indel_similarity=summarize(char)
            )
    return {
        "version": desk.VERSION,
        "training_rows": count,
        "replayed_fixtures": replayed,
        "training_fixtures_sha256": training_digest.hexdigest(),
        "blocks": blocks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2177400, 48397212, 9183402, 17624418])
    parser.add_argument("--pairs", type=int, default=24)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("pairs must be positive")
    report = audit(args.export, args.seeds, args.pairs)
    print(json.dumps(report, indent=2))  # noqa: T201
    for block in report["blocks"].values():
        for group in block.values():
            if any(group[key] for key in ("same_id", "same_request", "same_opening", "same_shelf_fixture")) or any(
                group[metric]["at_or_above_0.80"] for metric in ("word_set_jaccard", "character_indel_similarity")
            ):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
