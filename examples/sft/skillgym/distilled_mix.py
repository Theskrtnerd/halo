"""Match the teacher recipe's optimizer budget using train-split desk trajectories."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from examples.sft.skillgym.family_folds import FOLDS, exposes_held_out_procedure


def assemble(teacher_path, self_paths, dest, fold, arm):
    bank = defaultdict(list)
    teacher_counts = Counter()
    ids = set()
    for path in [teacher_path, *self_paths]:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["split"] != "train":
                    raise ValueError(f"Expected a train row from {path}")
                if exposes_held_out_procedure(row, FOLDS[fold]):
                    continue
                item_id = row["item_id"]
                if item_id in ids:
                    raise ValueError(f"Duplicate item {item_id}")
                ids.add(item_id)
                family = row["family"]
                source = "teacher" if path == teacher_path else "self"
                if source == "self":
                    if row["source"] != "base-self-distilled":
                        raise ValueError(f"Unexpected source for {item_id}")
                    row["group"] = item_id if family == "no-skill" else f"desk/{family}/{row['seed']}"
                digest = hashlib.sha256(row["group"].encode()).hexdigest()
                split = "validation" if int(digest, 16) % 20 == 0 else "train"
                row["training_split"] = split
                bank[split, family, source].append(row)
                if source == "teacher":
                    teacher_counts[split, family] += 1

    selected = []
    for split in ("train", "validation"):
        families = sorted(f for sp, f in teacher_counts if sp == split and (arm == "mix" or bank[split, f, "self"]))
        weights = sum(teacher_counts[split, f] for f in families)
        if not weights:
            raise ValueError(f"No {split} families for arm {arm}")
        budget = sum(n for (sp, _), n in teacher_counts.items() if sp == split)
        assigned = cumulative = 0
        for family in families:
            cumulative += teacher_counts[split, family]
            goal = round(budget * cumulative / weights) - assigned
            assigned += goal
            nself = goal if arm == "self" else goal // 2 if bank[split, family, "self"] else 0
            for source, size in (("self", nself), ("teacher", goal - nself)):
                rows = bank[split, family, source].copy()
                rng = random.Random(f"7300/{split}/{family}/{source}")
                while size:
                    if not rows:
                        raise ValueError(f"No {source} rows for {split}/{family}")
                    rng.shuffle(rows)
                    selected.extend(rows[:size])
                    size -= min(size, len(rows))

    random.Random(7300).shuffle(selected)
    dest.mkdir(parents=True, exist_ok=False)
    shards = {}
    for offset in range(0, len(selected), 500):
        path = dest / f"train-{offset // 500:04}.jsonl"
        with path.open("w") as stream:
            for row in selected[offset : offset + 500]:
                print(json.dumps(row), file=stream)
        shards[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (dest / "manifest.json").write_text(json.dumps({"shards": shards}))
    return Counter((r["training_split"], r["source"]) for r in selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, type=Path)
    parser.add_argument("--base-traces", required=True, nargs="+", type=Path)
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--fold", required=True, choices=FOLDS)
    parser.add_argument("--arm", required=True, choices=("self", "mix"))
    args = parser.parse_args()
    print(assemble(args.teacher, args.base_traces, args.dest, args.fold, args.arm))  # noqa: T201
