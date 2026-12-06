import sys

import pytest
import yaml

from skillgym.halo_recipe import main


@pytest.mark.parametrize(("family", "rank", "carry"), [("gpt-oss", 32, False), ("qwen3", 8, True)])
def test_grpo_recipe_selects_family_adapter_and_history(monkeypatch, tmp_path, family, rank, carry):
    path = tmp_path / "recipe.yaml"
    monkeypatch.setattr(sys, "argv", ["halo_recipe", "grpo", family, "/merged", str(path)])
    main()
    recipe = yaml.safe_load(path.read_text())
    assert recipe["model_name_or_path"] == "/merged"
    assert recipe["lora_r"] == rank
    assert recipe["lora_alpha"] == 2 * rank
    assert recipe["environment_kwargs"]["carry_reasoning"] is carry
    assert ("gate_proj" in recipe["lora_target_modules"]) == (family == "gpt-oss")
