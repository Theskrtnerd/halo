"""Run the SkillGym teacher SFT pilot on Modal from a competition checkout."""

import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import modal

from examples.sft.skillgym.family_folds import DISTILLED_RECIPES, FAMILY_RECIPES, FOLDS

ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/checkout")
STORE = Path("/mnt/skillgym")
MODEL = "unsloth/gpt-oss-20b-BF16"
REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
MODEL_FILES = ["*.safetensors", "*.json", "*.jinja", "*.txt"]
app = modal.App("skillgym-sft-v42")
VOLUME_NAME = os.environ.get("SKILLGYM_MODAL_VOLUME", "skillgym-sft-v42")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "SKILLGYM_MODAL_VOLUME": VOLUME_NAME,
            "PYTHONPATH": "/checkout",
            "HF_HOME": str(STORE / "hf"),
            "WANDB_MODE": "disabled",
        }
    )
)
if modal.is_local():
    for directory in ("halo", "skillgym", "scripts", "examples/sft/skillgym", "jinja-templates"):
        image = image.add_local_dir(ROOT / directory, "/checkout/" + directory, ignore=["**/__pycache__/**"])


@app.function(image=image, volumes={str(STORE): volume}, timeout=1800)
def prepare():
    from datasets import Dataset, DatasetDict  # noqa: PLC0415 (Halo image only)
    from huggingface_hub import snapshot_download  # noqa: PLC0415 (Halo image only)
    from transformers import AutoTokenizer  # noqa: PLC0415 (Halo image only)

    from skillgym.export import harmony_messages  # noqa: PLC0415 (mounted checkout)

    os.chdir("/checkout")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    template = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text()
    splits = {"train": [], "validation": []}
    lengths = []
    teacher = STORE / "teacher"
    manifest = json.loads((teacher / "manifest.json").read_text())
    for filename, checksum in sorted(manifest["shards"].items()):
        path = teacher / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {filename}")
        for line in path.open():
            row = json.loads(line)
            if row["split"] != "train" or row["workflow"] == "handoff":
                raise ValueError(f"Unexpected training item {row['item_id']}")
            messages = list(harmony_messages(row["prompt"]))
            rendered = tokenizer.apply_chat_template(
                messages, tools=row["tools"], chat_template=template, tokenize=False
            )
            calls = sum(bool(m.get("tool_calls")) for m in messages)
            if rendered.count("<|call|>") != calls or rendered.count(" to=assistant<|channel|>commentary") != calls:
                raise ValueError(f"Render mismatch for {row['item_id']}")
            if len(lengths) < 2:
                print(rendered[rendered.index("<|start|>user") :], flush=True)  # noqa: T201
            lengths.append(len(tokenizer.encode(rendered, add_special_tokens=False)))
            group = row["pair_id"] or row["item_id"]
            split = "validation" if int(hashlib.sha256(group.encode()).hexdigest(), 16) % 20 == 0 else "train"
            splits[split].append({"prompt": json.dumps(messages), "tools": json.dumps(row["tools"])})
    lengths.sort()
    print(  # noqa: T201
        "Rows",
        {name: len(rows) for name, rows in splits.items()},
        "p50/p95/max",
        [lengths[math.ceil(len(lengths) * p) - 1] for p in (0.5, 0.95, 1)],
        flush=True,
    )
    DatasetDict({name: Dataset.from_list(rows) for name, rows in splits.items()}).save_to_disk(str(STORE / "dataset"))
    (STORE / "max_length").write_text(str(math.ceil(lengths[-1] / 128) * 128))
    volume.commit()
    base = snapshot_download(MODEL, revision=REVISION, allow_patterns=MODEL_FILES)
    (STORE / "base_path").write_text(base)
    volume.commit()


@app.function(
    image=image, gpu="H100", volumes={str(STORE): volume}, timeout=5400, max_containers=1, scaledown_window=2
)
def train(smoke: bool, recipe: str = "", seed: int = 7300):
    import yaml  # noqa: PLC0415 (Halo image only)
    from huggingface_hub import snapshot_download  # noqa: PLC0415 (Halo image only)

    os.chdir("/checkout")
    config = yaml.safe_load(Path("examples/sft/skillgym/sft.yaml").read_text())
    output = STORE / ("smoke" if smoke else "sft")
    if recipe:
        output = STORE / "diagnosis" / f"{recipe}-{seed}" / "adapter"
    if output.exists():
        raise FileExistsError(output)
    config.update(
        model_name_or_path=snapshot_download(
            MODEL, revision=REVISION, allow_patterns=MODEL_FILES, local_files_only=True
        ),
        dataset_num_proc=2,
        dataset=str(STORE / "dataset"),
        test_size=None,
        reset_sinks=True,
        attn_implementation="flash_attention_2",
        max_length=int((STORE / "max_length").read_text()),
        lora_r=16,
        lora_alpha=32,
        num_train_epochs=2,
        learning_rate=1e-4,
        max_steps=20 if smoke else -1,
        logging_steps=1,
        eval_strategy="steps" if smoke else "epoch",
        eval_steps=20,
        save_strategy="steps" if smoke else "epoch",
        save_steps=20,
        save_total_limit=1,
        save_only_model=True,
        output_dir=str(output),
        seed=7300,
    )
    family_recipe = FAMILY_RECIPES.get(recipe)
    if recipe:
        dataset = (
            STORE
            / "diagnosis"
            / (recipe if recipe in ("mixed", "full", "desk", "desk_v42", "desk_abstention") else "turns")
        )
        if family_recipe:
            dataset = STORE / "diagnosis" / (recipe if recipe in DISTILLED_RECIPES else f"family11_{family_recipe[0]}")
        config.update(
            dataset=str(dataset),
            reset_sinks=False,
            attn_implementation="eager",
            seed=seed,
            max_length=json.loads((dataset / "metadata.json").read_text())["max_length"],
        )
        if family_recipe or recipe in ("wide", "desk", "desk_v42", "desk_abstention"):
            config.update(
                lora_r=32,
                lora_alpha=64,
                lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
        elif recipe in ("low1", "low3"):
            config.update(num_train_epochs=int(recipe[-1]), learning_rate=2e-5)
        elif recipe not in ("fixed", "mixed", "full"):
            raise ValueError(recipe)
    if family_recipe or recipe == "desk_abstention":
        from skillgym.export import dated_harmony_template  # noqa: PLC0415 (mounted checkout)

        probes = json.loads((STORE / "diagnosis/desk/parity.json").read_text())
        frozen = Path("/tmp/skillgym-training-harmony.jinja")
        frozen.write_text(dated_harmony_template(Path(config["chat_template"]).read_text(), probes))
        config["chat_template"] = str(frozen)
    if family_recipe:
        config.update(num_train_epochs=family_recipe[1], learning_rate=family_recipe[2])
    if recipe == "family11_a_default":
        config["save_total_limit"] = 2
    if not recipe:
        (STORE / "base_path").write_text(config["model_name_or_path"])
    path = Path("/tmp/skillgym.yaml")
    path.write_text(yaml.safe_dump(config))
    subprocess.run(
        ["torchrun", "--standalone", "--nproc_per_node=1", "scripts/training/sft.py", str(path)],
        check=True,
        timeout=5250
        if family_recipe or recipe in ("desk", "desk_v42", "desk_abstention")
        else 3150
        if recipe == "full"
        else 1500,
    )
    volume.commit()


@app.function(image=image, volumes={str(STORE): volume}, timeout=1800, memory=32768)
def merge(recipe: str = "", seed: int = 7300):
    os.chdir("/checkout")
    root = STORE / "diagnosis" / f"{recipe}-{seed}" if recipe else STORE
    source = root
    if recipe == "family11_a_early":
        source = STORE / "diagnosis" / f"family11_a_default-{seed}"
    adapters = list((source / ("adapter" if recipe else "sft")).rglob("adapter_model.safetensors"))
    if recipe in ("family11_a_early", "family11_a_default"):
        if len(adapters) != 2:
            raise ValueError("Expected one checkpoint per epoch")
        adapters.sort(key=lambda p: int(p.parent.name.split("-")[-1]))
        adapter = adapters[0 if recipe.endswith("_early") else -1]
    else:
        (adapter,) = adapters
    subprocess.run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--streaming",
            "--adapter_dir",
            str(adapter.parent),
            "--output_dir",
            str(root / "merged"),
        ],
        check=True,
    )
    volume.commit()


@app.function(image=image, volumes={str(STORE): volume}, timeout=600)
def prepare_turns(stage: str):
    os.chdir("/checkout")

    if stage == "mixed":
        from examples.sft.skillgym.toolace_mix import mix  # noqa: PLC0415 (Halo image only)

        mix(STORE)
    else:
        from examples.sft.skillgym.turn_rows import bake  # noqa: PLC0415 (Halo image only)

        sources = {
            "desk": ("teacher-desk",),
            "desk_abstention": ("teacher-desk", "teacher", "teacher-abstention"),
            "desk_v42": ("teacher-desk", "teacher"),
        }.get(stage, ("teacher",))
        exclusions = ()
        if stage in FAMILY_RECIPES:
            fold = FAMILY_RECIPES[stage][0]
            exclusions = FOLDS[fold]
            if stage in DISTILLED_RECIPES:
                sources = (stage,)
            else:
                stage = f"family11_{fold}"
                sources = ("teacher-desk", "teacher-family11", "teacher", "teacher-abstention")
        bake(
            STORE,
            STORE / "diagnosis" / stage,
            all_turns=stage == "full",
            sources=sources,
            excluded_families=exclusions,
        )
    volume.commit()


@app.local_entrypoint()
def main(stage: str, teacher_dir: str = "", recipe: str = "", seed: int = 7300):
    if teacher_dir:
        if stage not in FAMILY_RECIPES and stage not in ("prepare", "desk", "desk_abstention"):
            raise ValueError("--teacher-dir belongs to the prepare stage")
        source = Path(teacher_dir).expanduser()
        manifest = json.loads((source / "manifest.json").read_text())
        folder = {"desk": "/teacher-desk/", "desk_abstention": "/teacher-abstention/"}.get(stage, "/teacher/")
        if stage in FAMILY_RECIPES:
            folder = f"/{stage}/" if stage in DISTILLED_RECIPES else "/teacher-family11/"
        with volume.batch_upload(force=True) as upload:
            for filename, checksum in manifest["shards"].items():
                if Path(filename).name != filename or not filename.startswith("train-"):
                    raise ValueError(f"Unexpected training shard {filename!r}")
                if hashlib.sha256((source / filename).read_bytes()).hexdigest() != checksum:
                    raise ValueError(f"Checksum mismatch for {filename}")
                upload.put_file(source / filename, folder + filename)
            upload.put_file(source / "manifest.json", folder + "manifest.json")
    if stage == "prepare":
        prepare.remote()
    elif stage in FAMILY_RECIPES or stage in ("turns", "mixed", "full", "desk", "desk_v42", "desk_abstention"):
        prepare_turns.remote(stage)
    elif stage == "merge":
        merge.remote(recipe, seed)
    elif stage in ("smoke", "train"):
        train.remote(stage == "smoke", recipe, seed)
    else:
        raise ValueError("Choose prepare, turns, full, mixed, smoke, train or merge")
