"""Bake SkillGym decisions under the same histories the pilot serves."""

import hashlib
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, GenerationConfig

from examples.sft.skillgym.family_folds import DISTILLED_RECIPES, exposes_held_out_procedure
from halo.data.chat_render import resolve_final_turn_closers
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.turn_markers import resolve_eos_token_ids
from skillgym.desk import FAMILIES, TRAIN_FAMILIES
from skillgym.export import combine_decision_labels, dated_harmony_template, harmony_decision, harmony_decisions

MARKER = "<|start|>assistant"


def decision_ids(tokenizer, history, target, tools, item_id, eos):
    prefix = tokenizer.apply_chat_template(history, tools=tools, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(history + [target], tools=tools, tokenize=False)
    if not target.get("tool_calls") and not target["thinking"]:
        empty = MARKER + "<|channel|>analysis<|message|><|end|>"
        header = prefix.removesuffix(MARKER)
        if not full.startswith(header + empty + MARKER):
            raise ValueError("Unexpected Harmony final channel")
        full = header + full[len(header + empty) :]
    if not full.startswith(prefix):
        raise ValueError(f"Training prefix differs for {item_id}")
    ids = tokenizer.encode(full, add_special_tokens=False)
    before = tokenizer.encode(prefix, add_special_tokens=False)
    if ids[: len(before)] != before or ids[-1] not in eos:
        raise ValueError(item_id)
    return before, ids


def episode_rows(tokenizer, row, eos, all_turns):
    turns = harmony_decisions(row["prompt"]) if all_turns else [harmony_decision(row["prompt"], row["item_id"])]
    decisions = (
        decision_ids(tokenizer, history, target, row["tools"], row["item_id"], eos) for history, target in turns
    )
    yield from combine_decision_labels(decisions)


def bake(store, dest, all_turns=False, sources=("teacher",), excluded_families=()):
    if dest.exists():
        raise FileExistsError(dest)
    model = (store / "base_path").read_text()
    tokenizer = AutoTokenizer.from_pretrained(model)
    template = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text()
    frozen_date = "teacher-abstention" in sources or any(name in DISTILLED_RECIPES for name in sources)
    if frozen_date:
        reference = json.loads((store / "diagnosis/desk/parity.json").read_text())
        template = dated_harmony_template(template, reference)
    tokenizer.chat_template = template
    eos = resolve_eos_token_ids(tokenizer, generation_config=GenerationConfig.from_pretrained(model))
    splits = {"train": [], "validation": []}
    parity = []
    review = []
    sample_rng = random.Random(7300)
    seen = 0
    for source in sources:
        teacher = store / source
        manifest = json.loads((teacher / "manifest.json").read_text())
        for name in sorted(manifest["shards"]):
            if Path(name).name != name or not name.startswith("train-"):
                raise ValueError(f"Unexpected teacher shard {name}")
            path = teacher / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["shards"][path.name]:
                raise ValueError(f"Teacher checksum mismatch for {path}")
            for line in path.open():
                row = json.loads(line)
                if row["split"] != "train" or row["workflow"] == "handoff":
                    raise ValueError(row["item_id"])
                if exposes_held_out_procedure(row, excluded_families):
                    continue
                if source in DISTILLED_RECIPES:
                    group = row["group"]
                elif source in ("teacher-desk", "teacher-family11"):
                    allowed = TRAIN_FAMILIES if source == "teacher-desk" else set(FAMILIES) - set(TRAIN_FAMILIES)
                    if row["suite"] != "desk" or row["family"] not in allowed:
                        raise ValueError(row["item_id"])
                    group = f"desk/{row['family']}/{row['seed']}"
                    if len(parity) < 2:
                        history, _ = harmony_decision(row["prompt"], row["item_id"])
                        prefix = tokenizer.apply_chat_template(
                            history, tools=row["tools"], add_generation_prompt=True, tokenize=False
                        )
                        parity.append(
                            {
                                "item": row["item_id"],
                                "messages": history,
                                "tools": row["tools"],
                                "ids": tokenizer.encode(prefix, add_special_tokens=False),
                                "rendered": prefix,
                            }
                        )
                elif source == "teacher-abstention":
                    if row["family"] != "no-skill":
                        raise ValueError(row["item_id"])
                    group = row["item_id"]
                else:
                    group = row["pair_id"] or row["item_id"]
                split = "validation" if int(hashlib.sha256(group.encode()).hexdigest(), 16) % 20 == 0 else "train"
                if frozen_date:
                    seen += 1
                    index = seen - 1 if seen <= 100 else sample_rng.randrange(seen)
                    if index < 100:
                        history, target = harmony_decision(row["prompt"], row["item_id"])
                        _, ids = decision_ids(tokenizer, history, target, row["tools"], row["item_id"], eos)
                        sample = f"{row['item_id']} ({split}, {source})\n{tokenizer.decode(ids)}"
                        if seen <= 100:
                            review.append(sample)
                        else:
                            review[index] = sample
                splits[split].extend(episode_rows(tokenizer, row, eos, all_turns))
    lengths = sorted(len(r["input_ids"]) for rows in splits.values() for r in rows)
    length = lengths[-1]
    print(  # noqa: T201
        "Baked p50/p95/max",
        [lengths[math.ceil(len(lengths) * p) - 1] for p in (0.5, 0.95, 1)],
        "split counts",
        {k: len(v) for k, v in splits.items()},
        flush=True,
    )
    config = PreprocessingConfig(
        model,
        max_length=length,
        tools_field="tools",
        chat_template=template,
        train_on_completions_only=True,
        assistant_message_template=MARKER,
    )
    metadata = PreprocessedDatasetMetadata(
        model_name=model,
        tokenizer_vocab_size=len(tokenizer),
        rendered_chat_template=template,
        eos_token_ids=sorted(eos),
        final_turn_closer_ids=resolve_final_turn_closers(tokenizer, eos),
        max_length=length,
        train_on_completions_only=True,
        config=asdict(config),
        total_train_examples=len(splits["train"]),
        total_test_examples=len(splits["validation"]),
    )
    DatasetDict({k: Dataset.from_list(v) for k, v in splits.items()}).save_to_disk(str(dest))
    (dest / "metadata.json").write_text(json.dumps(asdict(metadata)))
    if review:
        (dest / "sample-100.txt").write_text("\n\n".join(review))
    if parity:
        (dest / "parity.json").write_text(json.dumps(parity))
