"""Serve each checkpoint on loopback for the lifetime of its dev pilot."""

import json
import os
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import modal

app = modal.App("skillgym-sft-dev")
store = Path("/mnt/skillgym")
VOLUME_NAME = os.environ.get("SKILLGYM_MODAL_VOLUME", "skillgym-sft-v42")
volume = modal.Volume.from_name(VOLUME_NAME)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0")
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python && python -c 'import typing_extensions, vllm'")
)
image = image.run_commands(f"python -m pip install --no-cache-dir modal=={modal.__version__}").env(
    {"VLLM_SERVER_DEV_MODE": "0", "SKILLGYM_MODAL_VOLUME": VOLUME_NAME}
)
if modal.is_local():
    root = Path(__file__).resolve().parents[3]
    for folder in ("skillgym", "jinja-templates"):
        image = image.add_local_dir(root / folder, "/checkout/" + folder, ignore=["**/__pycache__/**"])


@app.function(
    image=image, gpu="H100", volumes={str(store): volume}, timeout=7200, max_containers=1, scaledown_window=2
)
def evaluate(tuned: bool):
    os.chdir("/checkout")
    name = "sft" if tuned else "base"
    model = store / "merged" if tuned else Path((store / "base_path").read_text())
    template = "/checkout/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
    args = [
        "vllm",
        "serve",
        str(model),
        "--host",
        "127.0.0.1",
        "--served-model-name",
        name,
        "--max-model-len",
        "32768",
        "--enable-prefix-caching",
        "--moe-backend",
        "triton",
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
    server = subprocess.Popen(args)
    try:
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited with {server.returncode}")
            try:
                with urlopen("http://127.0.0.1:8000/health", timeout=2):
                    break
            except (URLError, TimeoutError):
                time.sleep(2)
        else:
            raise TimeoutError("vLLM startup exceeded 15 minutes")
        cases = [("mix", 112, []), ("handoff", 48, ["--workflow", "handoff"]), ("desk", 48, ["--suite", "desk"])]
        if tuned:
            cases.append(("blanked", 112, []))
        for case, count, flags in cases:
            dest = store / "pilot" / name / case
            subprocess.run(
                [
                    "python3",
                    "-m",
                    "skillgym.pilot",
                    "--keyless",
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    name,
                    "--split",
                    "dev",
                    "--seed",
                    "7300",
                    "--n",
                    str(count),
                    "--workers",
                    "32",
                    "--condition",
                    "blanked" if case == "blanked" else "shelf",
                    "--temperature",
                    "0",
                    "--max-tokens",
                    "4096",
                    "--timeout",
                    "300",
                    "--out",
                    str(dest),
                    *flags,
                ],
                check=True,
            )
            volume.commit()
            summary = json.loads((dest / "summary.json").read_text())
            if summary["terminations"].get("request_error"):
                raise RuntimeError(f"Request errors in {dest}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


@app.local_entrypoint()
def main(tuned: bool = False):
    evaluate.remote(tuned)
