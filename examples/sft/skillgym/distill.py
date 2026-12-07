"""Collect replay-verified train trajectories from a local base-model endpoint."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer

from examples.sft.skillgym.family_folds import FOLDS, exposes_held_out_procedure
from skillgym import desk, pilot
from skillgym.desk.abstention import AbstentionItem
from skillgym.export import analysis_tokens, replay


def collect(options):
    tokenizer = AutoTokenizer.from_pretrained(options.tokenizer)
    opening = tokenizer.encode("<|channel|>analysis<|message|>", add_special_tokens=False)
    endings = set(tokenizer.convert_tokens_to_ids(["<|end|>", "<|return|>", "<|call|>"]))
    excluded = FOLDS[options.fold]
    families = [f for f in desk.FAMILIES if f not in excluded] + ["no-skill"]

    def sample(item):
        row = pilot.run_episode(item, options, "")
        if row["termination"].startswith("request_error"):
            raise RuntimeError(row["termination"])
        if row["termination"] != "stop" or row["nudges"] or not row["verdict"]["passed"]:
            return None
        assistant = [msg for msg in row["messages"] if msg["role"] == "assistant"]
        for msg, ids in zip(assistant, row["generated_token_ids"], strict=True):
            msg["reasoning_content"] = tokenizer.decode(analysis_tokens(ids, opening, endings)).strip()
        if not any(msg["reasoning_content"] for msg in assistant):
            return None
        # Normalize tuple-valued metadata in exactly the same way as the JSONL replay path.
        sample_row = replay(json.loads(json.dumps(row)))
        if exposes_held_out_procedure(sample_row, excluded):
            return None
        return sample_row

    counts = Counter()
    options.out.parent.mkdir(exist_ok=True, parents=True)
    with options.out.open("x") as target, ThreadPoolExecutor(options.workers) as pool:
        for block in range(options.blocks):
            items = []
            for seed in range(options.start + block * 8, options.start + (block + 1) * 8):
                for family in families:
                    if family == "no-skill":
                        items.extend(AbstentionItem(2 * seed + b, "train") for b in (0, 1))
                    else:
                        items.extend(
                            desk.generate(seed, "train", family, b, allow_family_training=True) for b in (False, True)
                        )
            for row in pool.map(sample, items):
                if row:
                    row.update(source="base-self-distilled")
                    print(json.dumps(row), file=target)
                    counts[row["family"]] += 1
            target.flush()
            print("Completed block", block + 1, dict(counts), flush=True)  # noqa: T201
            if counts.total() >= options.goal:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--goal", type=int, default=1500)
    parser.add_argument("--blocks", type=int, default=40)
    parser.add_argument("--fold", choices=FOLDS, default="a")
    parser.add_argument("--workers", type=int, default=48)
    parser.set_defaults(
        model="base",
        temperature=0,
        max_turns=48,
        max_tokens=8192,
        max_tool_calls=60,
        base_url="http://127.0.0.1:8000/v1",
        condition="shelf",
        prompt_arm="plain",
        seed=7300,
        timeout=240,
        empty_turn_nudges=2,
        capture_token_ids=True,
    )
    collect(parser.parse_args())
