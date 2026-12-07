"""Serve each checkpoint on loopback for the lifetime of its dev pilot."""

import json
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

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
    {"PYTHONPATH": "/checkout", "VLLM_SERVER_DEV_MODE": "0", "SKILLGYM_MODAL_VOLUME": VOLUME_NAME}
)
if modal.is_local():
    root = Path(__file__).resolve().parents[3]
    for folder in ("skillgym", "jinja-templates"):
        image = image.add_local_dir(root / folder, "/checkout/" + folder, ignore=["**/__pycache__/**"])


def neutral_base(model):
    """Copy only shards with sinks and replace their exact tensor payloads at the stored dtype."""
    import torch  # noqa: PLC0415 (serving image only)
    from safetensors import safe_open  # noqa: PLC0415 (serving image only)

    patched = Path("/tmp/neutral-base")
    patched.mkdir()
    count = 0
    for path in model.iterdir():
        dest = patched / path.name
        if path.suffix != ".safetensors":
            dest.symlink_to(path)
            continue
        with safe_open(path, framework="pt") as tensors:
            tensor_names = tensors.keys()
            keys = [key for key in tensor_names if key.endswith(".sinks")]
            if not keys:
                dest.symlink_to(path)
                continue
            shutil.copyfile(path, dest)
            with dest.open("r+b") as file:
                size = struct.unpack("<Q", file.read(8))[0]
                header = json.loads(file.read(size))
                for key in keys:
                    tensor = tensors.get_tensor(key)
                    start, end = header[key]["data_offsets"]
                    data = torch.full_like(tensor, torch.finfo(tensor.dtype).min).view(torch.uint8).numpy().tobytes()
                    if len(data) != end - start:
                        raise ValueError(f"Sink byte count mismatch for {key}")
                    file.seek(8 + size + start)
                    file.write(data)
                    count += 1
    if count != 24:
        raise ValueError(f"Expected 24 attention sinks, found {count}")
    return patched


@app.function(
    image=image, gpu="H100", volumes={str(store): volume}, timeout=1200, max_containers=1, scaledown_window=2
)
def evaluate(
    tuned: bool,
    control: str = "",
    recipe: str = "",
    seed: int = 7300,
    blanked: bool = False,
    grpo: str = "",
    desk_run: str = "",
):
    os.chdir("/checkout")
    name = "sft" if tuned else "base"
    model = store / "merged" if tuned else Path((store / "base_path").read_text())
    if recipe:
        name = f"{recipe}-{seed}"
        model = store / "diagnosis" / name / "merged"
    if grpo:
        run, step = grpo.split("/")
        if not run.isidentifier() or not step.isdecimal() or control or recipe:
            raise ValueError("Use --grpo RUN/STEP on its own")
        model = store / "grpo-v42-pilot" / run / f"merged-{step}"
        name = f"grpo-{run}-{step}"
    if control:
        name = control
    if control == "neutral":
        model = neutral_base(model)
    template = "/checkout/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
    references = store / "diagnosis/desk/parity.json"
    probes = json.loads(references.read_text()) if desk_run and references.exists() else []
    if probes:
        from skillgym.export import dated_harmony_template  # noqa: PLC0415 (mounted checkout)

        frozen = Path("/tmp/frozen-harmony.jinja")
        frozen.write_text(dated_harmony_template(Path(template).read_text(), probes))
        template = str(frozen)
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
        if control == "neutral":
            cases = [case for case in cases if case[0] != "handoff"]
        if tuned or blanked or grpo:
            cases.append(("blanked", 112, []))
        if desk_run:
            for row in probes:
                request = Request(
                    "http://127.0.0.1:8000/tokenize",
                    data=json.dumps({"model": name, "messages": row["messages"], "tools": row["tools"]}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(request, timeout=30) as reply:
                    if json.load(reply)["tokens"] != row["ids"]:
                        raise ValueError(f"Serving token mismatch for {row['item']}")
                print("Matched serving prefix", row["item"], len(row["ids"]), flush=True)  # noqa: T201
            if not desk_run.isidentifier():
                raise ValueError("desk_run must be an identifier")
            cases = [
                ("shelf", 192, ["--suite", "desk"]),
                ("blanked", 80, ["--suite", "desk"]),
                ("mix", 112, []),
            ]
        for case, count, flags in cases:
            dest = store / "pilot" / name / case
            if desk_run:
                dest = store / "desk-eval" / desk_run / case
                if dest.exists():
                    raise FileExistsError(dest)
            desk_case = desk_run and case in ("shelf", "blanked")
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
                    "5100" if desk_case else "7300",
                    "--n",
                    str(count),
                    "--workers",
                    "32",
                    "--condition",
                    "blanked" if case == "blanked" else "shelf",
                    "--temperature",
                    "0",
                    "--max-tokens",
                    "8192" if desk_case else "4096",
                    "--timeout",
                    "300",
                    "--out",
                    str(dest),
                    *(["--empty-turn-nudges", "2"] if desk_case else []),
                    *flags,
                ],
                check=True,
            )
            volume.commit()
            summary = json.loads((dest / "summary.json").read_text())
            if summary["terminations"].get("request_error"):
                raise RuntimeError(f"Request errors in {dest}")
        if desk_run:
            directory = store / "desk-eval" / desk_run
            result = subprocess.check_output(["python3", "-m", "skillgym.desk_eval", str(directory)], timeout=90)
            (directory / "result.json").write_bytes(result)
            print(result.decode(), flush=True)  # noqa: T201
            volume.commit()
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


@app.local_entrypoint()
def main(
    tuned: bool = False,
    control: str = "",
    recipe: str = "",
    seed: int = 7300,
    blanked: bool = False,
    grpo: str = "",
    desk_run: str = "",
):
    evaluate.remote(tuned, control, recipe, seed, blanked, grpo, desk_run)
