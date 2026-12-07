"""Score paired office procedure dockets on a local, keyless chat endpoint."""

import argparse
import json
import secrets
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from skillgym import pilot
from skillgym.editions.claims import SECTIONS
from skillgym.editions.docket import OfficeItem
from skillgym.editions.policies import play


def self_test(seed, pairs):
    totals = {}
    for family in SECTIONS:
        counts = Counter()
        for number in range(seed, seed + pairs):
            first = {}
            for twin in range(2):
                item = OfficeItem(family, number, twin)
                for condition in ("shelf", "blanked"):
                    for policy in ("oracle", "alternative", "lookup", "overlap", "public-prior", "ignore-body"):
                        env = item.episode(condition)
                        final = play(env, "oracle" if policy == "alternative" else policy, policy == "alternative")
                        key = condition + "/" + policy
                        passed = env.grade(env.events, final)["passed"]
                        counts[key] += passed
                        if twin:
                            counts[key + "/both"] += first[key] and passed
                        else:
                            first[key] = passed
        totals[family] = dict(counts)
        if min(counts["shelf/oracle"], counts["shelf/alternative"]) != 2 * pairs:
            raise ValueError(f"Positive control failed for {family}: {counts}")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--fresh-seed", type=int, nargs="?", const=None, default=481900)
    parser.add_argument("--pairs", type=int, help="Seed pairs per procedure (64 for controls, 12 for model scoring)")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    parser.set_defaults(
        prompt_arm="plain",
        temperature=0,
        reasoning_effort="medium",
        timeout=240,
        max_turns=48,
        max_tokens=8192,
        max_tool_calls=60,
        empty_turn_nudges=2,
    )
    args = parser.parse_args()
    if args.pairs is None:
        args.pairs = 64 if args.self_test else 12
    seed = args.fresh_seed if args.fresh_seed is not None else secrets.randbelow(2**30)
    if args.pairs < 1 or args.workers < 1:
        parser.error("pairs and workers must be positive")
    if args.self_test:
        result = self_test(seed, args.pairs)
        print(json.dumps({"seed": seed, "pairs": args.pairs, "counts": result}))  # noqa: T201
        failed = [
            name
            for name, row in result.items()
            if row["blanked/oracle"]
            or row["blanked/alternative"]
            or any(
                row["shelf/" + policy] / (2 * args.pairs) > 0.07
                or row["blanked/" + policy]
                or row["shelf/" + policy + "/both"]
                for policy in ("lookup", "overlap", "public-prior", "ignore-body")
            )
        ]
        if failed:
            raise SystemExit("Failed blind or blanked gates: " + ", ".join(failed))
        return
    accepted = json.loads(Path(__file__).with_name("admission.json").read_text())
    if not accepted:
        parser.exit(2, "No procedures passed admission.\n")
    if not args.model:
        with urlopen(args.base_url.rstrip("/") + "/models", timeout=30) as response:
            (model,) = json.load(response)["data"]
            args.model = model["id"]
    items = [OfficeItem(family, seed + i, twin) for family in accepted for i in range(args.pairs) for twin in range(2)]
    rows = []
    for condition in ("shelf", "blanked"):
        args.condition = condition
        with ThreadPoolExecutor(args.workers) as pool:
            rows.extend(pool.map(lambda item: pilot.run_episode(item, args, ""), items))
    if args.out:
        args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    for condition in ("shelf", "blanked"):
        selected = [row for row in rows if row["condition"] == condition]
        print(condition, sum(row["verdict"]["passed"] for row in selected), "/", len(selected))  # noqa: T201


if __name__ == "__main__":
    main()
