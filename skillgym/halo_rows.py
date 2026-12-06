"""Build balanced SkillGym train and dev JSONL for Halo's environmental trainer."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from skillgym import __version__, desk, workflows
from skillgym.specs import FAMILIES, generate


def build_row(
    seed,
    split,
    family,
    shelf_size=4,
    flipped=False,
    condition="shelf",
    *,
    allow_test=False,
    workflow=None,
    suite="synthetic",
):
    if suite == "desk":
        item = desk.generate(seed, split, family, flipped, allow_test=allow_test)
        metadata = item.metadata()
        spec = dict(**metadata, generator_version=metadata["skillgym_version"], condition=condition)
        return {"id": spec["item_id"], "family": family, "prompt": item.episode(condition).request, "skillgym": spec}
    if suite != "synthetic":
        raise ValueError("Unknown SkillGym suite")
    item = generate(seed, split, family, shelf_size, flipped, allow_test=allow_test, workflow=workflow)
    episode = item.episode(condition)
    metadata = item.metadata() if callable(item.metadata) else item.metadata
    spec = {
        **metadata,
        "generator_version": __version__,
        "seed": seed,
        "split": split,
        "family": family,
        "shelf_size": shelf_size,
        "flipped": flipped,
        "condition": condition,
    }
    return {
        "id": spec.get("item_id", f"{split}-{family}-{seed}-k{shelf_size}-{int(flipped)}-{condition}"),
        "family": family,
        "prompt": episode.messages("plain")[-1]["content"],
        "skillgym": spec,
    }


def write_split(path, split, per_family, *, allow_test=False, workflow_count=None, suite="synthetic"):
    if per_family < 1:
        raise ValueError("per_family must be positive")
    if suite == "desk":
        if workflow_count is not None:
            raise ValueError("workflow-count is for the synthetic suite")
        with path.open("x") as stream:
            for index in range(per_family):
                for family in desk.TRAIN_FAMILIES if split == "train" else desk.FAMILIES:
                    row = build_row(
                        index // 2, split, family, flipped=bool(index % 2), allow_test=allow_test, suite=suite
                    )
                    stream.write(json.dumps(row) + "\n")
        return
    choices = workflows.workflow_choices(split)
    if workflow_count is not None:
        if split != "train" or not 1 <= workflow_count <= len(choices):
            raise ValueError("Invalid training workflow count")
        choices = choices[:workflow_count]
    with path.open("x") as stream:
        for index in range(per_family):
            for offset, family in enumerate(FAMILIES):
                paired = family in ("flipped", "reference_flipped")
                slot = index // 2 if paired else index
                workflow = choices[(slot + offset) % len(choices)]
                row = build_row(
                    slot, split, family, flipped=paired and bool(index % 2), allow_test=allow_test, workflow=workflow
                )
                stream.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("desk", "synthetic"), default="synthetic")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-per-family", type=int, default=128)
    parser.add_argument("--dev-per-family", type=int, default=2 * len(workflows.DEFAULT_WORKFLOWS))
    parser.add_argument("--workflow-count", type=int)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be new or empty")
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "rows"
        stage.mkdir()
        write_split(
            stage / "train.jsonl", "train", args.train_per_family, workflow_count=args.workflow_count, suite=args.suite
        )
        write_split(stage / "dev.jsonl", "dev", args.dev_per_family, suite=args.suite)
        stage.replace(args.out)


if __name__ == "__main__":
    main()
