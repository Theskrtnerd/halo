"""Score a keyless OpenAI-compatible chat endpoint on paired, generated desk dev cases."""

import argparse
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

from skillgym import desk, pilot
from skillgym.desk.abstention import AbstentionItem
from skillgym.desk.policies import solve
from skillgym.desk_eval import family_scores, groups


def evaluate(options, operator):
    results = {}
    for condition in ("shelf", "blanked"):
        options.condition = condition

        def score(item, condition=condition):
            if operator == "endpoint":
                row = pilot.run_episode(item, options, "")
                if row["termination"].startswith("request_error"):
                    raise ValueError(row["termination"])
                return (item.seed, item.family, item.flipped), row
            else:
                env = item.episode(condition)
                default = 0 if operator == "blind" or condition == "blanked" else None
                verdict = env.grade(env.events, solve(env, default=default))
            return (item.seed, item.family, item.flipped), {"rule_shapes": [item.cell], "verdict": verdict}

        with ThreadPoolExecutor(options.workers) as pool:
            results[condition] = dict(pool.map(score, pilot.items(options)))
        if operator == "endpoint" and options.out:
            write_rows(options.out, condition, results[condition].values())
    table = family_scores(results["shelf"], results["blanked"], desk.FAMILIES)
    total = options.pairs * 2
    print(f"{operator}  dev seed {options.seed}  {options.model or ''}".rstrip())  # noqa: T201
    print("Family                Strict    Both twins    Outcome    Blanked applicable")  # noqa: T201
    for family, row in table.items():
        both, pairs = row["both"]
        blank, applicable = row["blanked"]
        print(  # noqa: T201
            f"{family:21} {row['strict']}/{total:<6} {both}/{pairs:<10} {row['outcome']}/{total:<7} {blank}/{applicable}"
        )
    for group, families in groups().items():
        print(f"{group} strict macro {mean(table[f]['strict'] / total for f in families):.2%}")  # noqa: T201
    return table


def write_rows(out, condition, rows):
    directory = out / condition
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "episodes.jsonl").open("x") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)


def evaluate_abstention(options):
    options.condition = "shelf"
    items = [AbstentionItem(options.seed + i, "dev") for i in range(2 * options.pairs)]
    with ThreadPoolExecutor(options.workers) as pool:
        rows = list(pool.map(lambda item: pilot.run_episode(item, options, ""), items))
    for row in rows:
        if row["termination"].startswith("request_error"):
            raise ValueError(row["termination"])
    if options.out:
        write_rows(options.out, "abstention", rows)
    print(f"no-skill  {sum(row['verdict']['passed'] for row in rows)}/{len(rows)}")  # noqa: T201


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write dev traces under this directory")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", help="Served model ID. Inferred when the endpoint lists exactly one model.")
    parser.add_argument(
        "--fresh-seed",
        type=int,
        nargs="?",
        const=None,
        default=2177400,
        metavar="SEED",
        help="Starting dev seed (default: %(default)s). Without a value, draw and print a random seed.",
    )
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--full", action="store_true", help="Score 24 paired seeds per family")
    size.add_argument("--pairs", type=int, help="Consecutive paired seeds per family and condition (default: 12, self-test: 3)")
    parser.add_argument("--reasoning-effort", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--capture-token-ids", action="store_true")
    parser.add_argument("--workers", type=int, default=48, help="Concurrent episodes (default: %(default)s)")
    parser.add_argument("--self-test", action="store_true")
    parser.set_defaults(
        suite="desk",
        split="dev",
        allow_test=False,
        families=desk.FAMILIES,
        prompt_arm="plain",
        max_tokens=8192,
        max_tool_calls=60,
        max_turns=48,
        temperature=0,
        timeout=240,
        empty_turn_nudges=2,
    )
    options = parser.parse_args()
    if options.pairs is None:
        options.pairs = 24 if options.full else (3 if options.self_test else 12)
    if options.pairs < 1 or options.workers < 1:
        parser.error("pairs and workers must be positive")
    options.seed = secrets.randbelow(2**30) if options.fresh_seed is None else options.fresh_seed
    options.n = len(desk.FAMILIES) * options.pairs * 2
    if options.self_test:
        oracle = evaluate(options, "oracle")
        blind = evaluate(options, "blind")
        if any(r["strict"] != options.pairs * 2 for r in oracle.values()) or any(r["both"][0] for r in blind.values()):
            raise SystemExit("Scripted checker control failed")
    else:
        if not options.model:
            with urlopen(options.base_url.rstrip("/") + "/models", timeout=options.timeout) as response:
                models = json.load(response)["data"]
            if len(models) != 1:
                parser.error("select a served model with --model")
            options.model = models[0]["id"]
        evaluate(options, "endpoint")
        evaluate_abstention(options)


if __name__ == "__main__":
    main()
