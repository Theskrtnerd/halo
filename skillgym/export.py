"""Export replay-verified pilot episodes as Halo tool-calling SFT conversations."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from skillgym import __version__, desk
from skillgym.desk.abstention import AbstentionItem
from skillgym.specs import generate


class ReplayError(ValueError):
    """A logged trajectory disagrees with its reconstructed episode."""


def dated_harmony_template(template, probes):
    """Keep the recorded system date when a bake or a server starts on a later day."""
    dates = set()
    for probe in probes:
        match = re.search(r"^Current date: (\d{4}-\d{2}-\d{2})$", probe["rendered"], re.M)
        if match is None:
            raise ValueError("Missing system date in Harmony parity probe")
        dates.add(match[1])
    expression = 'strftime_now("%Y-%m-%d")'
    if len(dates) != 1 or template.count(expression) != 1:
        raise ValueError("Cannot reproduce the date in the training parity probes")
    return template.replace(expression, json.dumps(dates.pop()))


def analysis_tokens(ids, opening, closers):
    """Extract the generated payload of each Harmony analysis message."""
    payload = []
    start = 0
    while start < len(ids):
        if ids[start : start + len(opening)] == opening:
            start += len(opening)
            end = next((i for i in range(start, len(ids)) if ids[i] in closers), len(ids))
            payload.extend(ids[start:end])
            start = end
        else:
            start += 1
    return payload


def harmony_messages(messages):
    """Serialize parallel calls in execution order for the single-recipient Harmony template."""
    turns = iter(messages)
    for message in turns:
        calls = message.get("tool_calls")
        if calls:
            analysis = message.get("reasoning_content") or message.get("content")
            for index, call in enumerate(calls):
                reply = next(turns, {})
                if reply.get("role") != "tool" or reply.get("tool_call_id") != call["id"]:
                    raise ValueError("Tool result is missing or out of order")
                turn = {"role": "assistant", "tool_calls": [call]}
                if index == 0 and analysis:
                    turn["content"] = analysis
                yield turn
                yield reply
        elif message["role"] == "assistant":
            yield {
                "role": "assistant",
                "thinking": message.get("reasoning_content") or "",
                "content": message["content"],
            }
        elif message["role"] == "tool":
            raise ValueError("Orphan tool reply")
        else:
            yield message


def harmony_decisions(messages):
    """Yield each target with the call/reply history the serving template sees."""
    history = []
    for message in harmony_messages(messages):
        if message["role"] == "assistant":
            yield history.copy(), message
        if message.get("tool_calls"):
            message = {k: v for k, v in message.items() if k != "content"}
        history.append(message)


def harmony_decision(messages, item_id):
    """Sample a single teacher decision, keeping analysis in its target only."""
    turns = list(harmony_decisions(messages))
    if not turns:
        raise ValueError(f"No teacher decision for {item_id}")
    choice = int(hashlib.sha256(item_id.encode()).hexdigest(), 16)
    return turns[choice % len(turns)]


def combine_decision_labels(decisions):
    """Share identical histories while labeling each generated continuation exactly once."""
    pending_ids, labels = [], []
    for before, ids in decisions:
        # A reasoned call loses its analysis in the next request. Start a new row
        # at that boundary. Identical prefixes can share one causal forward.
        if before[: len(pending_ids)] != pending_ids:
            yield {"input_ids": pending_ids, "labels": labels}
            pending_ids, labels = [], []
        labels.extend([-100] * (len(before) - len(pending_ids)))
        labels.extend(ids[len(before) :])
        pending_ids = ids
    if pending_ids:
        yield {"input_ids": pending_ids, "labels": labels}


def replay(row):
    match = re.search(r"-k(2|4|8)(-a|-b)?$", row["item_id"])
    if row.get("suite") == "desk" and row["family"] == "no-skill":
        item = AbstentionItem(row["seed"], "train")
    elif row.get("suite") == "desk":
        item = desk.generate(row["seed"], "train", row["family"], row["flipped"], allow_family_training=True)
    elif not match or not row["item_id"].startswith("v4-"):
        raise ReplayError("item_mismatch")
    else:
        item = generate(row["seed"], "train", row["family"], int(match[1]), match[2] == "-b", workflow=row["workflow"])
    metadata = item.metadata()
    if any(row[k] != v for k, v in json.loads(json.dumps(metadata)).items()):
        raise ReplayError("item_mismatch")
    env = item.episode(row["condition"])
    prompt = row["messages"]
    prefix = env.messages(row["prompt_arm"])
    if prompt[: len(prefix)] != prefix:
        raise ReplayError("prompt_mismatch")
    turns = iter(prompt[len(prefix) :])
    final = None
    for turn in turns:
        if turn["role"] != "assistant" or final is not None:
            raise ReplayError("invalid_turn")
        calls = turn.get("tool_calls", [])
        if not calls:
            final = turn["content"]
            if not isinstance(final, str):
                raise ReplayError("invalid_turn")
            continue
        for call in calls:
            fn = call["function"]
            args = fn["arguments"]
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except ValueError as exc:
                raise ReplayError("invalid_call") from exc
            if call["type"] != "function" or not call["id"] or not isinstance(args, dict):
                raise ReplayError("invalid_call")
            result = env.call(fn["name"], args)
            reply = next(turns, {})
            if reply.get("role") != "tool" or reply.get("tool_call_id") != call["id"]:
                raise ReplayError("tool_result_mismatch")
            if isinstance(result, str) and reply.get("content") == result:
                continue
            try:
                logged = json.loads(reply["content"])
            except (TypeError, ValueError) as exc:
                raise ReplayError("tool_result_mismatch") from exc
            if json.dumps(logged, sort_keys=True) != json.dumps(result, sort_keys=True):
                raise ReplayError("tool_result_mismatch")
    if not isinstance(final, str) or not env.grade(env.events, final)["passed"]:
        raise ReplayError("replay_failed")
    return {
        "prompt": prompt,
        "tools": env.tools(),
        **metadata,
        "teacher": row["model"],
    }


def export(runs, out, prefer=(), max_per_family=None, skip_non_train=False):
    if max_per_family is not None and max_per_family < 1:
        raise ValueError("max_per_family must be positive")
    paths = []
    for run in runs:
        files = sorted(run.rglob("episodes.jsonl")) if run.is_dir() else [run]
        if not files:
            raise ValueError(f"No episodes.jsonl under {run}")
        paths.extend(files)
    priority = {teacher: i for i, teacher in enumerate(prefer)}
    selected = {}
    dropped = Counter()
    total = 0
    suites = set()
    for path in paths:
        with path.open() as stream:
            for line_number, line in enumerate(stream, 1):
                row = json.loads(line)
                total += 1
                if row["split"] == "train":
                    suites.add(row.get("suite", "synthetic"))
                if row["split"] != "train":
                    if not skip_non_train or row["split"] not in ("dev", "test", "external"):
                        raise ValueError(f"{path.name}:{line_number}: unexpected split {row['split']!r}")
                    dropped["non_train"] += 1
                elif row["nudges"] != 0:
                    dropped["nudged"] += 1
                elif row["termination"] != "stop":
                    dropped["abnormal_stop"] += 1
                elif row["verdict"]["passed"] is not True:
                    dropped["failed"] += 1
                else:
                    try:
                        sample = replay(row)
                    except ReplayError as exc:
                        dropped[str(exc)] += 1
                        continue
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"{path.name}:{line_number}: malformed episode") from exc
                    key = sample["item_id"]
                    rank = priority.get(sample["teacher"], len(prefer))
                    if key in selected:
                        dropped["duplicate"] += 1
                        if selected[key][0] <= rank:
                            continue
                    selected[key] = (rank, sample)

    if len(suites) > 1:
        raise ValueError("Mixed suites require separate exports")
    balance = {key: Counter() for key in ("family", "domain", "rule_shape", "teacher")}
    kept = []
    for _, sample in selected.values():
        if balance["family"][sample["family"]] == max_per_family:
            dropped["family_cap"] += 1
            continue
        for key in ("family", "domain", "teacher"):
            balance[key][sample[key]] += 1
        balance["rule_shape"].update(sample["rule_shapes"])
        kept.append(sample)
    manifest = {
        "skillgym_version": desk.VERSION if suites == {"desk"} else __version__,
        "source_runs": [p.resolve().parent.name if p.name == "episodes.jsonl" else p.name for p in paths],
        "input": total,
        "kept": len(kept),
        "dropped": dropped,
        "balance": balance,
        "shards": {},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be new or empty")
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        rows = iter(kept)
        while batch := list(islice(rows, 1000)):
            name = f"train-{len(manifest['shards']):05d}.jsonl"
            digest = hashlib.sha256()
            with (stage / name).open("wb") as stream:
                for sample in batch:
                    data = (json.dumps(sample, ensure_ascii=False) + "\n").encode()
                    digest.update(data)
                    stream.write(data)
            manifest["shards"][name] = digest.hexdigest()
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.replace(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefer", nargs="+", default=[], help="Teacher models in descending priority")
    parser.add_argument("--max-per-family", type=int)
    parser.add_argument("--skip-non-train", action="store_true")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(export(**vars(args)), indent=2) + "\n")


if __name__ == "__main__":
    main()
