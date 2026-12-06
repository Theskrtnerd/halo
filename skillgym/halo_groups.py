"""Emit one tie verdict per rank-local GRPO group from Halo's saved training completions."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def group_records(rows, size):
    if size < 2 or len(rows) % size:
        raise ValueError("Expected complete groups of at least two samples")
    for start in range(0, len(rows), size):
        group = rows[start : start + size]
        items = [json.loads(r["reward_details"]).get("item") for r in group]
        known = next((item for item in items if item), None)
        if any(item and item != known for item in items):
            raise ValueError("Completion group mixes SkillGym items")
        rewards = [r["environment_reward"] for r in group]
        yield {
            "group": start // size,
            "item": known,
            "rewards": rewards,
            "all_tied": len(set(rewards)) == 1,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("completions", type=Path)
    parser.add_argument("--size", type=int, default=8)
    args = parser.parse_args()
    parts = sorted(args.completions.glob("completions_[0-9]*/*.parquet"))
    if not parts:
        raise ValueError("No rank-local completion records found")
    for path in parts:
        if path.parent.name.endswith("_eval"):
            continue
        rows = pq.read_table(path, columns=["environment_reward", "reward_details"]).to_pylist()
        for group in group_records(rows, args.size):
            print(json.dumps({"part": str(path), **group}))  # noqa: T201


if __name__ == "__main__":
    main()
