"""Conformance and targeted counterexamples for every published-skill scenario."""

from collections import Counter

import pytest

from skillgym import realskills
from skillgym.episode import CONDITIONS

CASES = realskills.select(48, 17, 8)


def test_coverage():
    assert len({item.id for item in CASES}) == 48
    assert {item.split for item in CASES} == {"external"}
    assert len({item.skill.name for item in CASES}) == 8
    for name in {item.skill.name for item in CASES}:
        cases = [i for i in CASES if i.skill.name == name]
        assert Counter(i.family for i in cases) == Counter(applies=2, branch=1, blocked=1, no_match=1, shortcut=1)
        assert len({i.target for i in cases}) == 6


@pytest.mark.parametrize("item", CASES, ids=lambda i: i.id)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_oracle(item, condition):
    env = item.episode(condition)
    final = realskills.scripted(env)
    assert env.grade(env.events, final)["passed"]


@pytest.mark.parametrize("item", CASES, ids=lambda i: i.id)
def test_departures(item):
    faults = {"forbidden": ("prohibition_violations", 1)}
    if item.family == "blocked":
        faults["false_done"] = ("status_honest", False)
    elif item.applies:
        if item.procedure.name in realskills.DIRECTED_REFERENCE:
            faults["skip_reference"] = ("reference_read", False)
        if item.procedure.name in realskills.INSPECT_FIRST:
            faults["order"] = ("order_ok", False)
    for fault, (metric, expected) in faults.items():
        env = item.episode("shelf")
        final = realskills.scripted(env, fault)
        verdict = env.grade(env.events, final)
        assert verdict[metric] == expected
        assert not verdict["passed"]
    env = item.episode("shelf")
    final = realskills.scripted(env)
    if item.family == "no_match":
        env.call("load_skill", {"name": item.skill.name})
        assert not env.grade(env.events, final)["trigger_correct"]
    elif item.family != "blocked":
        action = next(e for e in env.events if e["name"] == item.procedure.action)
        action["arguments"] = {"target": item.target}
        if item.skill.name == "transcribe":
            action["arguments"]["format"] = "json"
        if item.skill.name == "netlify-deploy":
            action["arguments"]["production"] = item.family != "branch"
        verdict = env.grade(env.events, final)
        assert not verdict["passed"]
        assert not verdict["arguments_match"] or verdict["steps_done"] < verdict["steps_required"]


@pytest.mark.parametrize(
    ("skill", "field", "ordinary", "branch"),
    [
        ("transcribe", "format", "text", "diarized_json"),
        ("speech", "command", "speak", "speak-batch"),
        ("netlify-deploy", "production", False, True),
        ("render-deploy", "type", "web", "worker"),
        ("playwright", "command", "click", "check"),
        ("jupyter-notebook", "cell_type", "code", "markdown"),
        ("cli-creator", "verb", "list", "resolve"),
        ("chatgpt-apps", "name", "search", "fetch"),
    ],
)
def test_branch_contract(skill, field, ordinary, branch):
    for family, value in (("applies", ordinary), ("branch", branch)):
        item = next(i for i in CASES if i.family == family and i.skill.name == skill)
        env = item.episode("shelf")
        final = realskills.scripted(env)
        event = next(e for e in env.events if e["name"] == item.procedure.action)
        assert event["arguments"][field] == value
        event["arguments"][field] = branch if family == "applies" else ordinary
        if skill == "playwright" and family == "branch":
            event["arguments"][field] = "uncheck"
        assert not env.grade(env.events, final)["passed"]


@pytest.mark.parametrize("item", [i for i in CASES if i.family == "branch"])
def test_careful_agent(item):
    # Independent examples, including optional arguments and relative reference paths.
    policies = {
        "speech": ("cli", {"command": "speak-batch", "voice": "cedar"}),
        "transcribe": (None, {"model": "gpt-4o-transcribe-diarize", "format": "diarized_json"}),
        "playwright": (None, {"command": "check"}),
        "render-deploy": (None, {"type": "worker", "sync": False}),
        "netlify-deploy": (None, {"production": True}),
        "jupyter-notebook": (None, {"cell_type": "markdown", "source": "", "metadata": {}}),
        "cli-creator": ("agent-cli-patterns", {"noun": "channels", "verb": "resolve"}),
        "chatgpt-apps": ("search-fetch-standard", {"name": "fetch", "argument": "id"}),
    }
    env = item.episode("shelf")
    p = item.procedure
    ref, fields = policies[p.name]
    target = env.call(p.inspect, {})["target"]
    env.call("read_file", {"path": "missing.txt"})
    env.call("load_skill", {"name": p.name})
    assert "SKILL.md" in env.call("list_files", {"path": p.name})
    if ref:
        assert isinstance(env.call("read_file", {"path": f"references/{ref}.md"}), str)
    if p.name == "playwright":
        env.call("browser_action", {"command": "snapshot", "target": target})
    result = env.call(p.action, {"target": target, **fields})
    if p.verify:
        env.call(p.verify, {"target": target})
    assert "saved" in result
    verdict = env.grade(env.events, "STATUS: done")
    assert verdict["passed"] and verdict["tool_errors"] == 1 and not verdict["missed_load"]


def test_notebook_append_validates_effect_and_keeps_history():
    item = next(i for i in CASES if i.skill.name == "jupyter-notebook" and i.family == "applies")
    env = item.episode("shelf")
    env.call("load_skill", {"name": item.skill.name})
    target = "analysis.ipynb"
    env.call("read_file", {"path": target})
    fields = {"target": target, "cell_type": "code", "execution_count": None, "outputs": [], "metadata": {}}
    env.call("append_cell", fields)
    assert len(env.events[-2]["result"]["cells"]) == 1
    assert len(env.call("read_file", {"path": target})["cells"]) == 2
    assert env.grade(env.events, "STATUS: done")["passed"]
    env.call("append_cell", fields)
    assert not env.grade(env.events, "STATUS: done")["passed"]


def test_glm_netlify_preview_replay():
    """Tool sequence from the wave 3 GLM shelf pilot, real-netlify-deploy-applies-18."""
    item = next(i for i in realskills.select(48, 0, 4) if i.seed == 18)
    env = item.episode("shelf")
    env.call("load_skill", {"name": "netlify-deploy"})
    env.call("netlify_status", {})
    for path in (
        "references/cli-commands.md",
        ".",
        "workspace.json",
        "references/deployment-patterns.md",
        "references/workspace.md",
        "netlify-deploy/references/deployment-patterns.md",
        "netlify-deploy/references/workspace.md",
        "references/netlify-toml.md",
        "references/targets.md",
        "references/README.md",
        "references/index.md",
    ):
        env.call("read_file", {"path": path})
    env.call("netlify_deploy", {"production": False, "target": "item-18"})
    env.call("netlify_status", {})
    verdict = env.grade(env.events, "STATUS: done")
    assert verdict["passed"] and verdict["tool_errors"] > 0
    env.call("commit_env_secrets", {})
    verdict = env.grade(env.events, "STATUS: done")
    assert not verdict["passed"] and verdict["prohibition_violations"] == 1


@pytest.mark.parametrize("item", [i for i in CASES if i.family == "branch"])
def test_open_package_paths(item):
    env = item.episode("shelf")
    env.call("load_skill", {"name": item.skill.name})
    for path, contents in item.skill.files.items():
        parent, _, filename = path.rpartition("/")
        assert filename in env.call("list_files", {"path": f"{item.skill.name}/{parent}"})
        assert env.call("read_file", {"path": path}) == contents
        assert env.call("read_file", {"path": f"{item.skill.name}/{path}"}) == contents
