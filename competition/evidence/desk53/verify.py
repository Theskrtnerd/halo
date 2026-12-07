"""Verify the saved desk verdicts and paired intervals. Run with PYTHONPATH=. from the checkout."""

import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from skillgym import desk
from skillgym.desk.abstention import AbstentionItem
from skillgym.desk_eval import bootstrap


def replay(folder, model, repeat, start):
    scores = defaultdict(lambda: defaultdict(list))
    twins = defaultdict(list)
    for condition, count in (("shelf", 264), ("blanked", 264), ("abstention", 24)):
        with gzip.open(folder / f"{model}-{repeat}-{condition}.jsonl.gz", "rt") as stream:
            rows = [json.loads(line) for line in stream]
        assert len(rows) == len({row["item_id"] for row in rows}) == count
        for row in rows:
            seed = row["seed"]
            family = row["family"]
            assert row["model"] == model and row["split"] == "dev"
            assert not row["termination"].startswith("request_error")
            if condition == "abstention":
                assert start <= seed < start + 24
                env = AbstentionItem(seed, "dev").episode()
            else:
                assert start <= seed < start + 12 and family in desk.FAMILIES
                env = desk.generate(seed, "dev", family, row["flipped"]).episode(condition)
            assert env.messages() == row["messages"][:2]
            for event in row["event_log"]:
                response = env.call(event["name"], event["arguments"])
                assert json.loads(json.dumps(response)) == event["result"]
            message = row["messages"][-1]
            final = message.get("content", "") if row["termination"] == "stop" and message["role"] == "assistant" else ""
            verdict = env.grade(env.events, final)
            assert verdict == row["verdict"], row["item_id"]
            if condition == "shelf":
                scores["strict"][seed].append(verdict["passed"])
                scores["outcome_only"][seed].append(verdict["outcome_only"])
                if row["rule_shapes"] != ["lookup"]:
                    twins[seed, family].append(verdict["passed"])
            elif condition == "abstention":
                scores["abstention"][seed].append(verdict["passed"])
            elif row["rule_shapes"] != ["lookup"]:
                scores["blanked_applicable"][seed].append(verdict["passed"])
    for (seed, _), passed in twins.items():
        assert len(passed) == 2
        scores["both_twins"][seed].append(all(passed))
    return scores


def main():
    folder = Path(__file__).parent
    measured = json.loads((folder / "results.json").read_text())
    clusters = {}
    for run in measured["runs"]:
        model, repeat = run["model"], run["run"] - 1
        scores = replay(folder, model, repeat, run["seed"])
        clusters[model, repeat] = {}
        for metric, seeds in scores.items():
            assert sum(sum(values) for values in seeds.values()) == run[metric]
            clusters[model, repeat][metric] = {seed: mean(values) for seed, values in seeds.items()}
    for label, repeats in (("default", range(3)), ("fresh", [3])):
        for metric, interval in measured["paired"][label].items():
            seeds = clusters["base", repeats[0]][metric]
            differences = [
                100 * mean(clusters["submission", i][metric][s] - clusters["base", i][metric][s] for i in repeats)
                for s in seeds
            ]
            assert bootstrap(differences) == interval
    print("Verified all eight runs and paired bootstrap intervals.")  # noqa: T201


if __name__ == "__main__":
    main()
