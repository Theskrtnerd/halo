"""Run the SkillGym pilot on a two-GPU Modal container."""

import os
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import modal

app = modal.App("skillgym-grpo-v42")
store = Path("/mnt/skillgym")
volume = modal.Volume.from_name("skillgym-sft-v42")
root = Path(__file__).resolve().parents[4] if modal.is_local() else Path("/checkout")
recipe = Path("examples/grpo/environmental/skillgym")
trainer = modal.Image.from_dockerfile(root / recipe / "Dockerfile.modal", context_dir=root / recipe)
if modal.is_local():
    for folder in ("halo", "scripts", "examples/grpo/environmental/skillgym", "skillgym", "jinja-templates"):
        trainer = trainer.add_local_dir(root / folder, "/checkout/" + folder, ignore=["**/__pycache__/**"])


def serve(model):
    address = "127.0.0.1"
    template = "/checkout/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
    args = [
        "/opt/rollout/bin/python",
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model),
        "--host",
        address,
        "--max-model-len",
        "32768",
        "--max-num-seqs",
        "16",
        "--weight-transfer-config",
        '{"backend":"nccl"}',
        "--moe-backend",
        "triton",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--tool-parser-plugin",
        "/opt/gpt_oss_text_tool_parser.py",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gpt_oss_text",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--chat-template",
        template,
    ]
    server = subprocess.Popen(
        args,
        cwd="/tmp",  # Keep the checkout from shadowing the engine image's NCCL pickle shim.
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="1",
            PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat",
            PYTHONSAFEPATH="1",
            VLLM_SERVER_DEV_MODE="1",
            VLLM_USE_V2_MODEL_RUNNER="1",
            VLLM_ENFORCE_STRICT_TOOL_CALLING="0",
            VLLM_NCCL_SO_PATH="/opt/rollout/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2",
        ),
    )
    try:
        deadline = time.monotonic() + 420
        url = f"http://{address}:8000"
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited with {server.returncode}")
            try:
                with urlopen(url + "/health", timeout=3):
                    break
            except (URLError, TimeoutError):
                time.sleep(2)
        else:
            raise TimeoutError("vLLM health")
        return server
    except BaseException:
        server.kill()
        server.wait(timeout=15)
        raise


@app.function(
    image=trainer,
    gpu="H100:2",
    cpu=12,
    memory=65536,
    timeout=13900,
    max_containers=1,
    retries=0,
    scaledown_window=2,
    volumes={str(store): volume},
)
def train(steps: int, label: str, desk_start: str = "", train_timeout: int = 0):
    import yaml  # noqa: PLC0415 (trainer image only)

    os.chdir("/checkout")
    os.environ.update(
        PYTHONPATH="/checkout",
        CUDA_VISIBLE_DEVICES="0",
        NCCL_IB_DISABLE="1",
        HALO_WEIGHT_SYNC_PARITY_PROBE="raise",
        WANDB_MODE="disabled",
    )
    output = store / "grpo-v42-pilot" / label
    output.mkdir(parents=True, exist_ok=False)
    hardware = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], timeout=10)
    (output / "hardware.csv").write_bytes(hardware)
    model = store / "diagnosis" / (desk_start or "wide-7300") / "merged"
    if desk_start == "base":
        model = Path((store / "base_path").read_text())
    rows = Path("/tmp/skillgym")
    subprocess.run(
        [
            "python",
            "-m",
            "skillgym.halo_rows",
            "--out",
            str(rows),
            "--suite",
            "desk" if desk_start else "synthetic",
            *(["--train-per-family", "120"] if desk_start else []),
        ],
        timeout=90,
        check=True,
    )
    recipe = Path("examples/grpo/environmental/skillgym")
    config = yaml.safe_load((recipe / "grpo.yaml").read_text())
    if desk_start:
        desk_config = yaml.safe_load((recipe / "desk.yaml").read_text())
        for key in ("max_turns", "rollout_max_tokens", "rollout_max_episode_tokens"):
            config[key] = desk_config[key]
        config["environment_kwargs"]["suite"] = "desk"
        config["rollout_server_configs"][0]["url"] = "http://127.0.0.1:8000"
    config.update(model_name_or_path=str(model), max_steps=steps, save_steps=min(steps, 50), seed=7300)
    path = output / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    server = serve(model)
    try:
        subprocess.run(
            ["bash", str(recipe / "train.sh"), str(path)],
            check=True,
            timeout=train_timeout or min(6600, 360 + 60 * steps),
            env=dict(
                os.environ,
                SKILLGYM_OUTPUT_DIR=str(output / "train"),
                SKILLGYM_TRAIN_MODULE="skillgym.halo_pilot_train",
            ),
        )
    finally:
        server.kill()
        server.wait(timeout=15)
        volume.commit()


@app.function(image=trainer, volumes={str(store): volume}, memory=32768, timeout=900)
def merge(label: str, step: int):
    os.chdir("/checkout")
    output = store / "grpo-v42-pilot" / label
    merged = output / f"merged-{step}"
    merged.mkdir(exist_ok=False)
    subprocess.run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--streaming",
            "--adapter_dir",
            str(output / "train" / f"checkpoint-{step}"),
            "--output_dir",
            str(merged),
        ],
        env=dict(os.environ, PYTHONPATH="/checkout"),
        check=True,
        timeout=840,
    )
    volume.commit()


@app.local_entrypoint()
def main(steps: int = 10, label: str = "smoke", merge_step: int = 0, desk_start: str = "", train_timeout: int = 0):
    if not 1 <= steps <= 200 or not label.isidentifier():
        raise ValueError("Expected 1–200 rounds and a simple run label")
    if merge_step:
        merge.remote(label, merge_step)
    else:
        if desk_start and desk_start not in ("base", "desk-7300", "desk-7391", "desk_v42-7300"):
            raise ValueError("Unknown desk starting checkpoint")
        if not 0 <= train_timeout <= 13200:
            raise ValueError("Training timeout must be between 0 and 13200 seconds")
        train.remote(steps, label, desk_start, train_timeout)
