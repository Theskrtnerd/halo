import json

import pytest

from skillgym import desk
from skillgym.desk_eval import read_slice


def test_desk_eval_requires_both_twins_per_seed_and_family(tmp_path):
    rows = [
        {
            "seed": 5100,
            "family": family,
            "flipped": flipped,
            "split": "dev",
            "condition": "shelf",
            "termination": "stop",
        }
        for family in desk.FAMILIES
        for flipped in (True, False)
    ]
    path = tmp_path / "shelf/episodes.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert len(read_slice(tmp_path, "shelf", 1)) == len(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[1:]))
    with pytest.raises(ValueError, match="Incomplete"):
        read_slice(tmp_path, "shelf", 1)
