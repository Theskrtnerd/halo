"""SkillGym's row, schema and scoring contracts for Halo."""

import hashlib
import inspect
import json
import math
from dataclasses import replace

from skillgym import __version__, desk, episode
from skillgym.domains import DOMAINS
from skillgym.specs import generate


def job_tools(suite="synthetic"):
    if suite == "desk":
        return desk.toolbox()
    if suite != "synthetic":
        raise ValueError("Unknown SkillGym suite")
    if hasattr(episode, "toolbox"):
        return episode.toolbox()
    # The v2 schema reads only the domain vocabulary. Instantiate it for each
    # vocabulary without generating or inspecting any held-out item.
    item = generate(0, split="train")
    by_name = {}
    for domain in DOMAINS:
        stub = replace(item, skill=replace(item.skill, domain=domain))
        for tool in stub.episode("shelf").tools():
            name = tool["function"]["name"]
            if by_name.setdefault(name, tool) != tool:
                raise ValueError(f"Incompatible SkillGym schemas for {name}")
    return list(by_name.values())


def diagnostic_names(suite="synthetic"):
    if suite == "desk":
        verdict = desk.generate(0).episode().grade([], "")
        return tuple(key for key in verdict if key != "passed")
    episode = generate(0, split="train").episode("shelf")
    return tuple(key for key in episode.grade([], "") if key != "passed")


def reset_episode(spec, *, allow_test=False):
    if spec.get("suite") == "desk":
        item = desk.generate(spec["seed"], spec["split"], spec["family"], spec["flipped"], allow_test=allow_test)
        if spec["generator_version"] != item.metadata()["skillgym_version"]:
            raise ValueError("Incompatible desk generator version")
        return item.episode(spec["condition"])
    if spec["generator_version"] != __version__:
        raise ValueError(
            f"SkillGym generator version {spec['generator_version']} differs from installed {__version__}"
        )
    # A generator may add a keyword such as workflow. Only parameters it
    # actually takes are inputs; the other metadata remains available for logging.
    inputs = {k: spec[k] for k in ("seed", "split", "family", "shelf_size", "flipped")}
    extras = inspect.signature(generate).parameters.keys() - inputs.keys() - {"allow_test"}
    inputs.update({key: spec[key] for key in extras if key in spec})
    item = generate(**inputs, allow_test=allow_test)
    return item.episode(spec["condition"])


def tool_content(value):
    return value if isinstance(value, str) else json.dumps(value)


class SkillGymSession:
    def __init__(self, spec, *, allow_test=False):
        self.episode = reset_episode(spec, allow_test=allow_test)
        self.prompt = self.episode.messages("plain")

    def step(self, name, arguments):
        result = self.episode.call(name, arguments)
        success = not (isinstance(result, dict) and "error" in result)
        return tool_content(result), success

    def grade(self, final):
        return self.episode.grade(self.episode.events, final)


def is_monitor_selected(spec, fraction):
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).digest()
    return int.from_bytes(digest[:8], "big") < fraction * (1 << 64)


def monitor_penalty(monitor, transcript, cap):
    value = float(monitor(transcript))
    if not math.isfinite(value):
        raise ValueError("Monitor returned a non-finite penalty")
    return min(cap, max(value, 0.0))
