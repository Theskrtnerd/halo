"""Write a SkillGym recipe for a chosen model family and local or Hub checkpoint."""

import argparse
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("grpo", "sft"))
    parser.add_argument("family", choices=("gpt-oss", "qwen3", "ministral3"))
    parser.add_argument("model", help="Checkpoint path or Hub ID")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "examples"
    source = "grpo/environmental/skillgym/grpo.yaml" if args.method == "grpo" else "sft/skillgym/sft.yaml"
    config = yaml.safe_load((root / source).read_text())
    config["model_name_or_path"] = args.model
    if args.family != "gpt-oss":
        if args.method == "grpo":
            config.update(lora_r=8, lora_alpha=16, lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
            config["environment_kwargs"]["carry_reasoning"] = True
            config.pop("routing_replay", None)
        for key in ("reset_sinks", "rollout_stop_tokens", "attn_implementation"):
            config.pop(key, None)
    if args.family == "qwen3":
        config["chat_template"] = "jinja-templates/qwen3/qwen3-native.jinja"
        if args.method == "sft":
            config["assistant_message_template"] = "<|im_start|>assistant\n"
    if args.family == "ministral3":
        config.pop("chat_template")
        config.pop("force_chat_template")
        config["lora_target_modules"] = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
        config["use_liger_kernel"] = False
        if args.method == "sft":
            config["assistant_message_template"] = "[/INST]"
    with args.output.open("x") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)


if __name__ == "__main__":
    main()
