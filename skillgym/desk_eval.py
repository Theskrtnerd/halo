"""Score fixed desk dev pilots and compare checkpoints by paired generator seed."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean, quantiles

from skillgym import desk


def read_slice(run, case, pairs, families=desk.FAMILIES):
    indexed = {}
    for line in (run / case / "episodes.jsonl").open():
        row = json.loads(line)
        key = row["seed"], row["family"], row["flipped"]
        if row["split"] != "dev" or row["condition"] != case or row["termination"].startswith("request_error"):
            raise ValueError(f"Invalid {case} episode {key}")
        if key in indexed:
            raise ValueError(f"Duplicate {key}")
        indexed[key] = row
    expected = {(s, f, t) for s in range(5100, 5100 + pairs) for f in families for t in (False, True)}
    if indexed.keys() != expected:
        raise ValueError(f"Incomplete or unexpected {case} inventory")
    return indexed


def family_scores(shelf, blank, families):
    table = {}
    for family in families:
        rows = [row for (_, f, _), row in shelf.items() if f == family]
        app = [row for (_, f, _), row in blank.items() if f == family and row["rule_shapes"] != ["lookup"]]
        pairs = [s for s, f, t in shelf if f == family and not t and shelf[s, f, t]["rule_shapes"] != ["lookup"]]
        table[family] = {
            "strict": sum(r["verdict"]["passed"] for r in rows),
            "outcome": sum(r["verdict"]["outcome_only"] for r in rows),
            "both": [
                sum(all(shelf[s, family, t]["verdict"]["passed"] for t in (False, True)) for s in pairs),
                len(pairs),
            ],
            "blanked": [sum(r["verdict"]["passed"] for r in app), len(app)],
            "failed_checks": dict(
                Counter(k for r in rows for k, v in r["verdict"].items() if not v and k != "passed")
            ),
        }
    return table


# Historical paired reports used the original eight-family inventory.
HISTORICAL = (*desk.TRAIN_FAMILIES, "agreement-review", "variance-brief")


def summarize(run):
    table = family_scores(
        read_slice(run, "shelf", 12, HISTORICAL), read_slice(run, "blanked", 5, HISTORICAL), HISTORICAL
    )
    mix = [json.loads(line) for line in (run / "mix/episodes.jsonl").open()]
    if (
        len(mix) != 112
        or len({r["item_id"] for r in mix}) != 112
        or any(r["split"] != "dev" or r["termination"].startswith("request_error") for r in mix)
    ):
        raise ValueError("Invalid v4 dev mix")
    return dict(
        families=table,
        v4=sum(r["verdict"]["passed"] for r in mix),
        **{group: mean(table[f]["strict"] / 24 for f in families) for group, families in groups(HISTORICAL).items()},
    )


def groups(families=desk.FAMILIES):
    return {"train": desk.TRAIN_FAMILIES, "held_out": tuple(f for f in families if f not in desk.TRAIN_FAMILIES)}


def bootstrap(diffs):
    rng = random.Random(7300)
    draws = [mean(rng.choices(diffs, k=len(diffs))) for _ in range(5000)]
    cuts = quantiles(draws, n=40, method="inclusive")
    return {"delta_pp": mean(diffs), "interval95_pp": [cuts[0], cuts[-1]]}


def compare(run, base):
    first, second = (read_slice(path, "shelf", 12, HISTORICAL) for path in (base, run))
    result = {}
    for group, families in {**groups(HISTORICAL), **{f: (f,) for f in HISTORICAL}}.items():
        diffs = [
            100
            * mean(
                int(second[k]["verdict"]["passed"]) - int(first[k]["verdict"]["passed"])
                for k in first
                if k[0] == s and k[1] in families
            )
            for s in range(5100, 5112)
        ]
        result[group] = bootstrap(diffs)
    # The v4 mix has unequal seed-cluster sizes. Resample the numerator and denominator together.
    v4 = []
    for directory in (base, run):
        rows = [json.loads(line) for line in (directory / "mix/episodes.jsonl").open()]
        v4.append({(r["seed"], r["item_id"]): int(r["verdict"]["passed"]) for r in rows})
    before, after = v4
    if before.keys() != after.keys() or len(before) != 112:
        raise ValueError("Unpaired v4 mix")
    seeds = sorted({s for s, _ in before})
    clusters = [
        (sum(after[k] - before[k] for k in before if k[0] == s), sum(k[0] == s for k in before)) for s in seeds
    ]
    rng = random.Random(7300)
    changes = []
    for _ in range(5000):
        gains, counts = zip(*rng.choices(clusters, k=len(clusters)), strict=True)
        changes.append(100 * sum(gains) / sum(counts))
    cuts = quantiles(changes, n=40, method="inclusive")
    result["v4"] = {
        "delta_pp": 100 * (sum(after.values()) - sum(before.values())) / len(before),
        "interval95_pp": [cuts[0], cuts[-1]],
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path, action="append", default=[])
    args = parser.parse_args()
    print(  # noqa: T201
        json.dumps(dict(**summarize(args.run), paired={p.name: compare(args.run, p) for p in args.baseline}), indent=2)
    )
