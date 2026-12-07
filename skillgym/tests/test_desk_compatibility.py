"""Byte-level compatibility with the desk 5.1 fixtures and Halo row format."""

import hashlib
import json
from pathlib import Path

from skillgym.desk.card import data_card
from skillgym.desk.desks import HELD_OUT
from skillgym.desk.items import FAMILIES, build_fixture, generate
from skillgym.desk.policies import solve
from skillgym.halo_rows import build_row


def test_original_fixture_digest():
    hashes = {
        "train": "1f2a0ee8aec3132d43aae191c5f5437a4994aa12c1bf1e14114af08e6a50b812",
        "dev": "ce539d12763382e7c0fc91b211b84c3e72d06e416b9340a2ab1d4d54d682a107",
    }
    for split, expected in hashes.items():
        digest = hashlib.sha256()
        for family in FAMILIES:
            for seed in range(18):
                for flip in (False, True):
                    item = generate(seed, split, family, flip, allow_family_training=True)
                    row = None
                    if split == "dev" or family not in HELD_OUT:
                        row = build_row(seed, split, family, flipped=flip, suite="desk")
                    payload = [build_fixture(item), item.episode().messages(), item.metadata(), row]
                    digest.update(json.dumps(payload).encode())
        assert digest.hexdigest() == expected


def test_generated_card_matches_sources():
    card = data_card()
    assert json.loads((Path(__file__).resolve().parents[2] / "competition/desk-data-card.json").read_text()) == card
    assert all(family["sources"] for family in card["families"])


def test_additional_train_families_replay_their_own_policy():
    for family in HELD_OUT:
        for seed in range(6):
            for flipped in (False, True):
                item = generate(seed, "train", family, flipped, allow_family_training=True)
                env = item.episode()
                final = solve(env)
                assert env.grade(env.events, final)["passed"]
                assert item.metadata()["item_id"].startswith("desk-train-")


def test_folds_exclude_labels_and_opened_distractors():
    from examples.sft.skillgym.family_folds import FOLDS, exposes_held_out_procedure  # noqa: PLC0415

    family = "extract-validation"
    prompt = [{"role": "user", "content": f"Shelf: {family}"}]
    row = {"suite": "desk", "family": "lead-routing", "prompt": prompt}
    assert not exposes_held_out_procedure(row, [family])
    assert exposes_held_out_procedure(row, FOLDS["b"])
    for name, args in (("load_skill", {"name": family}), ("read_file", {"path": f"/skills/{family}/desk-note.md"})):
        opened = {"function": {"name": name, "arguments": json.dumps(args)}}
        assert exposes_held_out_procedure({**row, "prompt": [{"role": "assistant", "tool_calls": [opened]}]}, [family])
