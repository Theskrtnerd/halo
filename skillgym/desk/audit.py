"""Measure the scripted desk baselines on paired dev fixtures."""

import argparse
import json
import math
import textwrap
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from statistics import median
from time import perf_counter

from skillgym.desk.items import FAMILIES, TRAIN_FAMILIES, generate
from skillgym.desk.policies import solve
from skillgym.desk.workpapers import WORKPAPERS


def transcript(env, final):
    messages = env.messages()
    for event in env.events:
        call_id = f"call_{event['tick']}"
        messages.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": event["name"], "arguments": json.dumps(event["arguments"])},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": call_id, "content": json.dumps(event["result"])},
            ]
        )
    messages.append({"role": "assistant", "content": final})
    return {"tools": env.tools(), "messages": messages}


def render(seed, family, flipped):
    env = generate(seed, "dev", family, flipped).episode()
    final = solve(env)
    lines = [env.messages()[0]["content"], "", env.request, ""]
    for event in env.events:
        lines.append(f"{event['name']} {json.dumps(event['arguments'], ensure_ascii=False)}")
        value = event["result"]
        lines.append(value["content"] if isinstance(value, dict) and "content" in value else json.dumps(value))
    lines.append(final)
    for name, rows in env.records.items():
        for key, record in rows.items():
            if record != env.initial[name].get(key):
                lines.append(f"Recorded in {name}: {json.dumps(record, ensure_ascii=False)}")
    for path, (content, rev) in env.files.items():
        if env.original_files.get(path) != (content, rev):
            lines.extend([f"Saved at {path} (revision {rev})", content])
    return "\n".join(lines)


def write_samples(path):
    rows = []
    for family in FAMILIES:
        pair = [render(0, family, flip) for flip in (False, True)]
        columns = [[part for line in side.splitlines() for part in textwrap.wrap(line, 72) or [""]] for side in pair]
        rows.extend(
            [family, *(f"{a:72} | {b}" for a, b in zip_longest(*columns, fillvalue="")), render(2, family, False)]
        )
    path.write_text("\n".join(rows) + "\n")


def fitted_defaults(family):
    # Fit a fixed operating policy per observed case type on disjoint calibration seeds.
    wins = {}
    split = "train" if family in TRAIN_FAMILIES else "dev"
    for seed in range(120):
        item = generate(seed, split, family)
        if item.cell == "lookup":
            continue
        counts = wins.setdefault(item.cell, Counter())
        for guess in range(16):
            env = item.episode()
            counts[guess] += env.grade(env.events, solve(env, default=guess))["passed"]
    return {cell: counts.most_common(1)[0][0] for cell, counts in wins.items()}


def benchmark(n):
    report = {}
    for family in FAMILIES:
        fitted = fitted_defaults(family)
        counts = Counter()
        start = perf_counter()
        for seed in range(1200, 1200 + n):
            for flipped in (False, True):
                env = generate(seed, "dev", family, flipped).episode()
                assert env.grade(env.events, solve(env))["passed"]
        elapsed = perf_counter() - start
        for seed in range(1200, 1200 + n):
            passed = Counter()
            for flipped in (False, True):
                item = generate(seed, "dev", family, flipped)
                if item.cell == "lookup":
                    continue
                counts["n"] += 1
                for policy, default in (("default", 0), ("fitted", fitted[item.cell]), ("read_all", 0)):
                    env = item.episode()
                    if policy == "read_all":
                        for name in env.shelf:
                            root = env.call("load_skill", {"name": name})["root"]
                            for file in env.call("list_dir", {"path": root}):
                                env.call("read_file", {"path": root + "/" + file})
                    final = solve(env, default=default)
                    accepted = env.grade(env.events, final)["passed"]
                    counts[policy] += accepted
                    passed[policy] += accepted
            counts["both_twins"] += sum(v == 2 for v in passed.values())
        report[family] = {"fitted_defaults": fitted, **counts, "oracle_per_min": 120 * n / elapsed}
    return report


def token_stats(n):
    import tiktoken  # noqa: PLC0415 -- optional dependency for the token budget audit

    encoding = tiktoken.get_encoding("o200k_base")

    def count(value):
        return len(encoding.encode(json.dumps(value, ensure_ascii=False)))

    report = {}
    for family in FAMILIES:
        sizes = []
        for seed in range(1200, 1200 + n):
            for flipped in (False, True):
                env = generate(seed, "dev", family, flipped).episode()
                sizes.append(count(transcript(env, solve(env))))
        sizes.sort()
        report[family] = {"p50": median(sizes), "p95": sizes[math.ceil(0.95 * len(sizes)) - 1], "max": sizes[-1]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=1000)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--check", action="store_true", help="Exit nonzero if a blind or throughput gate fails")
    parser.add_argument("--tokens", action="store_true", help="Measure whole oracle conversations with o200k_base")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("seeds must be positive")
    if args.samples:
        write_samples(args.samples)
    results = benchmark(args.seeds)
    if args.tokens:
        for family, stats in token_stats(args.seeds).items():
            results[family]["tokens"] = stats
    print(json.dumps(results, indent=2))  # noqa: T201

    if args.check and any(
        max(row[key] for key in ("default", "fitted", "read_all"))
        > (0.07 if family in WORKPAPERS else 0.10) * row["n"]
        or row["both_twins"]
        or row["oracle_per_min"] < 1000
        or row.get("tokens", {}).get("p95", 0)
        > (7000 if family in ("balance-review", "lead-routing", "stock-replenishment") else 6000)
        for family, row in results.items()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
