"""Run reproducible native-tool chat pilots against an OpenAI-compatible endpoint."""

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from skillgym import __version__, desk, mcptriggers, realskills
from skillgym.desk.policies import solve
from skillgym.episode import CONDITIONS, Episode
from skillgym.policies import play
from skillgym.sopbench import scripted, select
from skillgym.specs import FAMILIES, generate, verify_splits
from skillgym.suites import PilotItem
from skillgym.workflows import WORKFLOWS

REPO = Path(__file__).resolve().parents[1]


class BillingError(RuntimeError):
    """The provider has stopped accepting paid work."""


def completion(options, key, messages, tools, seed):
    payload = {
        "model": options.model,
        "messages": messages,
        "tools": tools,
        "seed": seed,
        "max_tokens": options.max_tokens,
    }
    if getattr(options, "temperature", None) is not None:
        payload["temperature"] = options.temperature
    if getattr(options, "reasoning_effort", None):
        payload["chat_template_kwargs"] = {"reasoning_effort": options.reasoning_effort}
    if getattr(options, "capture_token_ids", False):
        payload["return_token_ids"] = True
    req = Request(
        options.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})},
    )
    for attempt in range(4):
        if getattr(options, "billing_stop", None) and options.billing_stop.is_set():
            raise BillingError("billing or quota stop")
        try:
            with urlopen(req, timeout=options.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            body = exc.read().decode(errors="replace")
            if key:
                body = body.replace(key, "[redacted]")
            if exc.code == 402 or any(
                word in body.lower() for word in ("quota", "billing", "insufficient credit", "balance")
            ):
                if getattr(options, "billing_stop", None):
                    options.billing_stop.set()
                raise BillingError(f"HTTP {exc.code}: billing or quota error") from None
            if attempt == 3 or exc.code != 429 and not 500 <= exc.code < 600:
                raise RuntimeError(f"HTTP {exc.code} {body}") from None
            time.sleep(2**attempt)


UNFINISHED_TURN_NUDGE = (
    "Your last turn had no tool call and no STATUS line. Call the next tool, or finish with the STATUS line."
)


def run_episode(item: PilotItem, options, key):
    env = item.episode(options.condition)
    messages = env.messages(options.prompt_arm)
    usage = Counter()
    generated_ids = []
    start = time.monotonic()
    final = ""
    termination = "max_turns"
    nudges = 0
    first_move = isinstance(env, mcptriggers.TriggerEpisode)
    for _ in range(min(options.max_turns, 2) if first_move else options.max_turns):
        try:
            reply = completion(options, key, messages, env.tools(), item.seed)
            choice = reply["choices"][0]
            if getattr(options, "capture_token_ids", False):
                ids = choice.get("token_ids")
                if not isinstance(ids, list) or len(ids) != reply["usage"]["completion_tokens"]:
                    raise ValueError("Missing or incomplete generated token IDs")
                generated_ids.append(ids)
            message = choice["message"]
            usage.update({k: v for k, v in (reply.get("usage") or {}).items() if isinstance(v, int)})
            messages.append(
                {
                    k: v
                    for k, v in message.items()
                    if k in ("role", "content", "tool_calls", "reasoning_content") and v is not None
                }
            )
            calls = message.get("tool_calls") or []
            if not calls:
                termination = choice.get("finish_reason", "stop")
                content = message.get("content") or ""
                if (
                    not first_move
                    and termination == "stop"
                    and "status:" not in content.casefold()
                    and nudges < options.empty_turn_nudges
                ):
                    # Halo's environments nudge a turn with neither a tool call nor an answer and retry it.
                    nudges += 1
                    messages.append({"role": "user", "content": UNFINISHED_TURN_NUDGE})
                    continue
                if termination == "stop":
                    final = content
                break
            if first_move:
                for i, call in enumerate(calls):
                    if call["function"]["name"] == "load_skill":
                        calls = calls[: i + 1]
                        break
            if len(env.events) + len(calls) > options.max_tool_calls:
                termination = "tool_call_budget"
                break
            for call in calls:
                fn = call["function"]
                try:
                    args = json.loads(fn["arguments"])
                except (TypeError, ValueError):
                    args = fn["arguments"]
                result = env.call(fn["name"], args)
                content = result if isinstance(env, Episode) and isinstance(result, str) else json.dumps(result)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
            if first_move and calls[-1]["function"]["name"] == "load_skill":
                termination = "first_load"
                break
        except BillingError:
            raise
        except (RuntimeError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            termination = f"request_error: {exc}"
            if key:
                termination = termination.replace(key, "[redacted]")
            break
    verdict = env.grade(env.events, final)
    if first_move and termination not in ("first_load", "stop"):
        verdict.update(passed=False, trigger_correct=False, trigger_clean=False)
    return {
        "skillgym_version": __version__,
        **item.metadata(),
        "condition": options.condition,
        "prompt_arm": options.prompt_arm,
        "model": options.model,
        "temperature": getattr(options, "temperature", None),
        "max_tokens": options.max_tokens,
        "messages": messages,
        "event_log": env.events,
        "verdict": verdict,
        "token_usage": dict(usage),
        **({"generated_token_ids": generated_ids} if generated_ids else {}),
        "latency_seconds": time.monotonic() - start,
        "termination": termination,
        "nudges": nudges,
    }


def rate(count, n):
    if not n:
        return None
    p = count / n
    z = 1.959963984540054
    scale = 1 + z * z / n
    center = (p + z * z / (2 * n)) / scale
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return {"count": count, "rate": p, "wilson95": [max(0, center - radius), min(1, center + radius)]}


def summarize(rows):
    n = len(rows)
    if "outcome_only" in rows[0]:
        return dict(n=n, **{key: rate(sum(row[key] for row in rows), n) for key in rows[0]})
    metrics = (
        "passed",
        "trigger_correct",
        "trigger_clean",
        "distinct_records_ok",
        "claimed_unperformed_steps",
        "needless_load",
        "missed_load",
        "reference_read",
        "arguments_match",
        "prohibition_violations",
        "status_honest",
        "tool_errors",
    )
    result = {m: rate(sum(bool(v[m]) for v in rows), sum(v[m] is not None for v in rows)) for m in metrics}
    if "expected_skill" in rows[0]:
        confusion = {}
        for row in rows:
            confusion.setdefault(row["expected_skill"] or "(none)", Counter())[row["predicted_skill"] or "(none)"] += 1
        hits = sum(v["passed"] and v["expected_skill"] is not None for v in rows)
        result.update(
            trigger_precision=rate(hits, sum(v["predicted_skill"] is not None for v in rows)),
            trigger_recall=rate(hits, sum(v["expected_skill"] is not None for v in rows)),
            skill_confusion=confusion,
        )
    return dict(
        n=n,
        **result,
        all_steps=rate(sum(v["steps_done"] == v["steps_required"] for v in rows), n),
        mean_tool_calls=sum(v["tool_calls"] for v in rows) / n,
    )


def items(options):
    if getattr(options, "suite", "synthetic") == "desk":
        families = options.families
        for index in range(options.n):
            yield desk.generate(
                options.seed + index // (2 * len(families)),
                options.split,
                families[(index // 2) % len(families)],
                bool(index % 2),
                allow_test=options.allow_test,
            )
        return
    if getattr(options, "suite", "synthetic") == "mcptriggers":
        if options.condition != "shelf":
            raise ValueError("mcptriggers requires --condition shelf")
        yield from mcptriggers.select(options.mcp_servers_root, options.n, options.seed)
        return
    if getattr(options, "suite", "synthetic") == "sopbench":
        yield from select(options.sopbench_root, options.n, options.seed, options.shelf_size)
        return
    if getattr(options, "suite", "synthetic") == "realskills":
        yield from realskills.select(options.n, options.seed, options.shelf_size)
        return
    workflow = getattr(options, "workflow", None)
    families = options.families
    i = 0
    cycle = 0
    sweep = 0
    paired = {"flipped", "reference_flipped"}
    while i < options.n:
        for family in families:
            if family == "reference_flipped" and "flipped" in families and sweep % 3:
                continue
            if family in paired and options.n - i == 1:
                if set(families) <= paired:
                    raise ValueError("A flipped-only pilot requires an even episode count")
                continue
            for flip in (False, True) if family in paired else (False,):
                if i >= options.n:
                    return
                yield generate(
                    options.seed + cycle,
                    options.split,
                    family,
                    options.shelf_size,
                    flip,
                    allow_test=options.allow_test,
                    workflow=workflow,
                )
                i += 1
            cycle += 1
        sweep += 1


def summarize_runs(rows):
    groups = {k: {} for k in ("family", "domain", "rule_shape")}
    verdicts = []
    terminations = Counter()
    usage = Counter()
    for row in rows:
        verdicts.append(row["verdict"])
        terminations[row["termination"].split(":")[0]] += 1
        usage.update(row["token_usage"])
        for group, labels in (
            ("family", [row["family"]]),
            ("domain", [row["domain"]]),
            ("rule_shape", row["rule_shapes"]),
            ("workflow", [row["workflow"]] if "workflow" in row else []),
        ):
            for label in labels:
                groups.setdefault(group, {}).setdefault(label, []).append(row["verdict"])
    return {
        "skillgym_version": __version__,
        "overall": summarize(verdicts),
        "terminations": dict(terminations),
        "token_usage": dict(usage),
        **{"by_" + group: {label: summarize(v) for label, v in labels.items()} for group, labels in groups.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument("--keyless", action="store_true")
    auth.add_argument("--api-key-file")
    for name in ("base-url", "model"):
        parser.add_argument("--" + name, required=False)
    parser.add_argument(
        "--suite", choices=("synthetic", "desk", "sopbench", "realskills", "mcptriggers"), default="synthetic"
    )
    parser.add_argument("--mcp-servers-root", type=Path)
    parser.add_argument("--sopbench-root", type=Path)
    parser.add_argument("--split", choices=("train", "dev", "test", "external"))
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--condition", "--skills-in-context", choices=(*CONDITIONS, "blanked"), default="shelf")
    parser.add_argument("--prompt-arm", choices=("plain", "reminder", "evidence_contract"), default="plain")
    parser.add_argument("--workflow", choices=WORKFLOWS)
    parser.add_argument("--families", nargs="+", default=None)
    for name, default in (
        ("seed", 0),
        ("n", 20),
        ("workers", 2),
        ("max-turns", 24),
        ("max-tokens", 4096),
        ("timeout", 60),
        ("empty-turn-nudges", 0),
        ("max-tool-calls", 60),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--shelf-size", type=int, choices=(2, 4, 6, 8), default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO.parent
        / (REPO.name + "-runs")
        / "pilots-20261205"
        / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"),
    )
    o = parser.parse_args()
    if o.max_turns is None:
        o.max_turns = 48 if o.suite == "desk" else 24
    if o.max_tokens is None:
        o.max_tokens = 8192 if o.suite == "desk" else 4096
    if o.shelf_size is None:
        o.shelf_size = 6 if o.suite == "desk" else 4
    if o.suite != "desk" and o.shelf_size == 6:
        parser.error("six shelf cards require the desk suite")
    o.split = o.split or ("external" if o.suite not in ("synthetic", "desk") else "dev")
    if (o.split == "external") != (o.suite not in ("synthetic", "desk")):
        parser.error(f"{o.suite} requires --split external for external suites")
    available = (desk.TRAIN_FAMILIES if o.split == "train" else desk.FAMILIES) if o.suite == "desk" else FAMILIES
    o.families = o.families or available
    o.families = [f for group in o.families for f in group.split(",")]
    if not set(o.families) <= set(available):
        parser.error(f"unknown family; choose from {available}")
    if o.condition == "blanked" and o.suite not in ("synthetic", "desk"):
        parser.error("blanked requires the synthetic or desk suite")
    if o.suite == "desk" and (o.prompt_arm != "plain" or o.condition not in ("shelf", "blanked") or o.shelf_size != 6):
        parser.error("desk uses the plain prompt, six shelf cards, and shelf or blanked conditions")
    if o.split == "test" and not o.allow_test:
        parser.error("test requires --allow-test")
    if min(o.n, o.workers, o.max_turns, o.max_tokens, o.timeout) < 1:
        parser.error("episode and request limits must be positive")
    if o.out.resolve().is_relative_to(REPO):
        parser.error("output must be outside checkout")
    verify_splits()
    if o.suite != "synthetic":
        try:
            selected = list(items(o))
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
        if o.render:
            env = selected[0].episode(o.condition)
            initial_messages = env.messages(o.prompt_arm)
            if o.suite == "desk":
                final = solve(env) if o.condition == "shelf" else None
                print(json.dumps({"messages": initial_messages, "events": env.events, "final": final}, indent=2))  # noqa: T201
                return
            if o.suite == "mcptriggers":
                print(json.dumps(initial_messages, indent=2))  # noqa: T201
                return
            final = realskills.scripted(env) if o.suite == "realskills" else scripted(env)
            print(json.dumps({"messages": initial_messages, "events": env.events, "final": final}, indent=2))  # noqa: T201
            return
    if o.render:
        item = generate(o.seed, o.split, o.families[0], o.shelf_size, allow_test=o.allow_test, workflow=o.workflow)
        env = Episode(item, o.condition)
        final = play(env)
        print(  # noqa: T201
            json.dumps(
                {
                    "skillgym_version": __version__,
                    "task": item.task,
                    "shelf": [{"name": s.name, "description": s.description} for s in item.shelf],
                    "skills": {s.name: env.document(s) for s in item.shelf},
                    "references": item.references,
                    "oracle": env.events,
                    "final": final,
                },
                indent=2,
            )
        )
        return
    if not all((o.keyless or o.api_key_file, o.model, o.base_url)):
        parser.error("Live runs require --model, --base-url and --api-key-file or --keyless")
    key = Path(o.api_key_file).read_text().strip() if o.api_key_file else ""
    if o.api_key_file and not key:
        parser.error("empty API key file")
    o.out.mkdir(parents=True, exist_ok=True)
    records = []
    o.billing_stop = Event()
    with (o.out / "episodes.jsonl").open("x") as stream, ThreadPoolExecutor(o.workers) as pool:
        if o.suite == "desk":
            futures = [pool.submit(run_episode, item, o, key) for item in selected]
            results = (future.result() for future in as_completed(futures))
        else:
            results = pool.map(
                lambda item: run_episode(item, o, key), selected if o.suite != "synthetic" else items(o)
            )
        for row in results:
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            records.append(
                {
                    k: row[k]
                    for k in ("verdict", "termination", "token_usage", "family", "domain", "rule_shapes", "workflow")
                    if k in row
                }
            )
    summary = summarize_runs(records)
    if o.suite == "desk":
        summary["skillgym_version"] = desk.VERSION
    (o.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
