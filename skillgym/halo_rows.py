"""Build balanced SkillGym train and dev JSONL for Halo's environmental trainer."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from skillgym import __version__
from skillgym.specs import FAMILIES, generate


def build_row(seed, split, family, shelf_size=4, flipped=False, condition="shelf", *, allow_test=False):
    item = generate(seed, split, family, shelf_size, flipped, allow_test=allow_test)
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


def write_split(path, split, per_family, *, allow_test=False):
    if per_family < 1:
        raise ValueError("per_family must be positive")
    with path.open("x") as stream:
        for seed in range(per_family):
            for family in FAMILIES:
                row = build_row(seed, split, family, allow_test=allow_test)
                # Paired items expose an alternate world under the same seed.
                if seed % 2 and row["skillgym"].get("pair_id"):
                    row = build_row(seed - 1, split, family, flipped=True, allow_test=allow_test)
                stream.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-per-family", type=int, default=128)
    parser.add_argument("--dev-per-family", type=int, default=16)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be new or empty")
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "rows"
        stage.mkdir()
        write_split(stage / "train.jsonl", "train", args.train_per_family)
        write_split(stage / "dev.jsonl", "dev", args.dev_per_family)
        stage.replace(args.out)


if __name__ == "__main__":
    main()
