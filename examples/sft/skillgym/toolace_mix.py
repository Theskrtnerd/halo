"""Mix public ToolACE single-call examples into the training split at a fixed row budget."""

import ast
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

from datasets import Dataset, concatenate_datasets, load_from_disk
from transformers import AutoTokenizer

URL = "https://huggingface.co/datasets/Team-ACE/ToolACE/resolve/6bda777c88d21e5a204703c1ee45597a8fa4f734/data.json"
SHA256 = "ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e"


def single_call(row):
    messages = row["conversations"]
    if len(messages) < 2 or [m["from"] for m in messages[:2]] != ["user", "assistant"]:
        return
    text = messages[0]["value"]
    if not re.search(
        r"\b(weather|forecast|song|music|album|movie|book|recipe|football|soccer|flight|hotel)\b", text, re.I
    ):
        return
    try:
        tree = ast.parse(messages[1]["value"], mode="eval").body
        if not isinstance(tree, ast.List) or len(tree.elts) != 1:
            return
        call = tree.elts[0]
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.args:
            return
        args = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        tools, _ = json.JSONDecoder().raw_decode(row["system"].split("you can invoke:", 1)[1].lstrip())
        if any(not re.fullmatch(r"[A-Za-z_]\w*", tool["name"]) for tool in tools):
            return
        params = next(t["parameters"] for t in tools if t["name"] == call.func.id)
        if not set(params.get("required", [])) <= args.keys() <= params.get("properties", {}).keys():
            return
        arguments = json.dumps(args, allow_nan=False)
    except (StopIteration, KeyError, IndexError, SyntaxError, ValueError, TypeError):
        return
    for tool in tools:
        tool["parameters"]["type"] = "object"
    return text, [{"type": "function", "function": t} for t in tools], {"name": call.func.id, "arguments": arguments}


def mix(store):
    with urlopen(URL, timeout=90) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("ToolACE checksum mismatch")
    src = store / "diagnosis/turns"
    dest = store / "diagnosis/mixed"
    ds = load_from_disk(str(src))
    tokenizer = AutoTokenizer.from_pretrained((store / "base_path").read_text())
    tokenizer.chat_template = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text()
    metadata = json.loads((src / "metadata.json").read_text())
    extra = []
    seen = set()
    n = len(ds["train"]) // 20
    for row in json.loads(raw):
        parsed = single_call(row)
        if parsed is None:
            continue
        user, tools, fn = parsed
        if user in seen:
            continue
        history = [{"role": "user", "content": user}]
        target = {"role": "assistant", "tool_calls": [{"type": "function", "function": fn}]}

        options = {"tools": tools, "tokenize": True, "return_dict": False}
        before = tokenizer.apply_chat_template(history, add_generation_prompt=True, **options)
        ids = tokenizer.apply_chat_template(history + [target], add_generation_prompt=False, **options)
        if ids[: len(before)] != before:
            raise ValueError("ToolACE prefix mismatch")
        if len(ids) > metadata["max_length"]:
            continue
        seen.add(user)
        extra.append({"input_ids": ids, "labels": [-100] * len(before) + ids[len(before) :]})
        if len(extra) == n:
            break
    if len(extra) != n:
        raise ValueError(f"Only {len(extra)} usable ToolACE rows")
    ds["train"] = concatenate_datasets(
        [
            ds["train"].shuffle(seed=7300).select(range(len(ds["train"]) - n)),
            Dataset.from_list(extra, features=ds["train"].features),
        ]
    )
    ds.save_to_disk(str(dest))
    (dest / "metadata.json").write_text(json.dumps(metadata))
