"""Byte-level compatibility with the desk 5.1 fixtures and Halo row format."""

import hashlib
import json
from pathlib import Path

from skillgym.desk.card import data_card
from skillgym.desk.items import build_fixture, generate
from skillgym.halo_rows import build_row


def test_original_fixture_digest():
    families = (
        "repeat-reports",
        "shift-handover",
        "balance-review",
        "lead-routing",
        "support-escalation",
        "starter-access",
        "agreement-review",
        "variance-brief",
    )
    digest = hashlib.sha256()
    for split, names in (("train", families[:6]), ("dev", families)):
        for family in names:
            for seed in range(18):
                for flip in (False, True):
                    item = generate(seed, split, family, flip)
                    row = build_row(seed, split, family, flipped=flip, suite="desk")
                    digest.update(json.dumps([build_fixture(item), item.episode().messages(), row]).encode())
    assert digest.hexdigest() == "e5997166b5044213babe1409fb201d6792fcf5323f3d9c518d1236372a0156b3"


def test_generated_card_matches_sources():
    card = data_card()
    assert json.loads((Path(__file__).resolve().parents[2] / "competition/desk-data-card.json").read_text()) == card
    assert all(family["sources"] for family in card["families"])
