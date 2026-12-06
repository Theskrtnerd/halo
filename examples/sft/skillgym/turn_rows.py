"""Bake one reproducibly sampled generation per teacher episode for the small SFT sweep."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, GenerationConfig

from halo.data.chat_render import resolve_final_turn_closers
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.turn_markers import resolve_eos_token_ids
from skillgym.export import harmony_decision


def bake(store, dest):
    model = (store / "base_path").read_text()
    tokenizer = AutoTokenizer.from_pretrained(model)
    template = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text()
    tokenizer.chat_template = template
    eos = resolve_eos_token_ids(tokenizer, generation_config=GenerationConfig.from_pretrained(model))
    splits = {"train": [], "validation": []}
    marker = "<|start|>assistant"
    teacher = store / "teacher"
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
            history, target = harmony_decision(row["prompt"], row["item_id"])
            prefix = tokenizer.apply_chat_template(
                history, tools=row["tools"], tokenize=False, add_generation_prompt=True
            )
            full = tokenizer.apply_chat_template(history + [target], tools=row["tools"], tokenize=False)
            if not target.get("tool_calls") and not target["thinking"]:
                empty = marker + "<|channel|>analysis<|message|><|end|>"
                header = prefix.removesuffix(marker)
                if not full.startswith(header + empty + marker):
                    raise ValueError("Unexpected Harmony final channel")
                full = header + full[len(header + empty) :]
            if not full.startswith(prefix):
                raise ValueError(f"Training prefix differs for {row['item_id']}")
            ids = tokenizer.encode(full, add_special_tokens=False)
            before = tokenizer.encode(prefix, add_special_tokens=False)
            if ids[: len(before)] != before or ids[-1] not in eos:
                raise ValueError(row["item_id"])
            group = row["pair_id"] or row["item_id"]
            split = "validation" if int(hashlib.sha256(group.encode()).hexdigest(), 16) % 20 == 0 else "train"
            splits[split].append({"input_ids": ids, "labels": [-100] * len(before) + ids[len(before) :]})
    length = max(len(r["input_ids"]) for rows in splits.values() for r in rows)
    config = PreprocessingConfig(
        model,
        max_length=length,
        tools_field="tools",
        chat_template=template,
        train_on_completions_only=True,
        assistant_message_template=marker,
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
