"""Replay recorded shelf calls offline, retaining the original termination and final reply."""

import argparse
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from skillgym.realskills import select


@lru_cache(maxsize=8)
def pilot_items(seed, shelf_size):
    return {i.id: i for i in select(48, seed, shelf_size)}


def replay(path):
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            # The original pilot groups 48 episodes per generation seed.
            seed = row["seed"] // 48
            shelf = row["messages"][0]["content"].split("Skill shelf:\n", 1)[1]
            size = len(shelf.splitlines())
            item = pilot_items(seed, size)[row["item_id"]]
            env = item.episode("shelf")
            if row["condition"] != "shelf" or not all(f"{d.name}: " in shelf for d in item.shelf):
                raise ValueError(f"Cannot reconstruct original shelf for {item.id}")
            for event in row["event_log"]:
                env.call(event["name"], event["arguments"])
            final = row["messages"][-1].get("content", "") if row["termination"] == "stop" else ""
            yield item, env.grade(env.events, final or "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    counts = Counter()
    for item, verdict in replay(parser.parse_args().episodes):
        counts[item.family, verdict["passed"]] += 1
        sys.stdout.write(f"{item.id} {json.dumps(verdict)}\n")
    sys.stdout.write(f"{counts}\n")
