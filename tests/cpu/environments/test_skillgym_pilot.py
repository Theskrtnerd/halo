"""Train-only pilot loading must never synthesize an evaluation split."""

import json
from types import SimpleNamespace

import pytest

from skillgym.halo_pilot_train import load_pilot_rows
from skillgym.halo_rows import build_row

@pytest.mark.parametrize("split", ["train", "dev"])
def test_pilot_loads_only_training_items(tmp_path, split):
    row = build_row(1, split, "applies")
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(row) + "\n")
    args = SimpleNamespace(dataset=str(path))
    parallelism = SimpleNamespace(data_parallel_size=1)
    if split == "dev":
        with pytest.raises(ValueError, match="only SkillGym training items"):
            load_pilot_rows(args, parallelism)
    else:
        splits, sharded = load_pilot_rows(args, parallelism)
        assert set(splits) == {"train"}
        assert splits["train"]["id"][:] == [row["id"]]
        assert not sharded


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
