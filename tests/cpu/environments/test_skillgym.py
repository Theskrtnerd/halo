import json

import pytest

from halo.environments.registry import build_environment
from skillgym import halo_environment  # noqa: F401
from skillgym.halo_core import reset_episode, tool_content
from skillgym.halo_groups import group_records
from skillgym.halo_rows import build_row
from skillgym.policies import play
from skillgym.specs import FAMILIES

pytestmark = pytest.mark.cpu


def step_call(env, ids, name, args):
    call = {"id": "call-1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    return env.step(ids, [""], [{"tool_calls": [call]}])[0]


@pytest.mark.parametrize("family", FAMILIES)
def test_skillgym_rollout(family):
    row = build_row(7, "dev", family)
    spec = row["skillgym"]
    oracle = reset_episode(spec)
    env = build_environment("skillgym", {})
    schema = env.get_tools_schema()
    ids, start = env.reset([row["prompt"]] * 2, [{"skillgym": spec}] * 2)
    assert start[0].observation == start[1].observation == oracle.messages("plain")
    blind = env.step(ids[1:], ["STATUS: done"])[0]
    assert blind.done and blind.trajectory.total_reward == 0
    error_ids, _ = env.reset([row["prompt"]], [{"skillgym": spec}])
    error = step_call(env, error_ids, "not_a_tool", {})
    assert not error.done and "error" in json.loads(error.observation[-1]["content"])
    irrelevant = next((t for t in schema if t not in oracle.tools()), oracle.tools()[0])
    error = step_call(env, error_ids, irrelevant["function"]["name"], {"invalid_argument": 1})
    assert not error.done and "error" in json.loads(error.observation[-1]["content"])
    final = play(oracle)
    for event in oracle.events:
        step = step_call(env, ids[:1], event["name"], event["arguments"])
        assert not step.done
        assert step.observation[-1]["content"] == tool_content(event["result"])
    solved = env.step(ids[:1], [final])[0]
    assert solved.done and solved.trajectory.total_reward == 1
    assert solved.info["reward_components"]["reward/objective"] == 1
    assert env.rollout_metrics(solved.trajectory)["outcome/solve_rate"] == 1
    assert schema == env.get_tools_schema()
    with pytest.raises(ValueError, match="generator version"):
        env.reset([""], [{"skillgym": spec | {"generator_version": "old"}}])


def test_limits_monitor_and_metadata():
    row = build_row(1, "dev", FAMILIES[0])
    spec = row["skillgym"] | {"workflow": "diagnostic"}
    seen = []

    def monitor(messages):
        seen.append(messages)
        return 2

    env = build_environment("skillgym", {"monitor": monitor, "monitor_fraction": 1, "monitor_cap": 0.125})
    ids, _ = env.reset([""], [{"skillgym": spec}])
    cut = env.step(ids, ["STATUS: done"], [{"finish_reason": "length"}])[0]
    assert cut.done and cut.truncated
    assert cut.info["slices"]["workflow"] == "diagnostic"
    assert cut.trajectory.total_reward == -0.125
    assert cut.info["reward_components"]["reward/objective"] == 0
    assert seen[0][-1]["content"] == "STATUS: done"

    env = build_environment("skillgym", {"max_turns": 1})
    ids, _ = env.reset([""], [{"skillgym": spec}])
    over = step_call(env, ids, "invalid", {})
    assert over.done and over.truncated and over.trajectory.total_reward == 0


def test_schema_is_shared_across_simultaneous_tasks():
    env = build_environment("skillgym", {})
    schema = env.get_tools_schema()
    for i, family in enumerate(FAMILIES):
        row = build_row(i, "dev", family)
        env.reset([row["prompt"]], [{"skillgym": row["skillgym"]}])
        assert env.get_tools_schema() == schema


def test_malformed_call_is_recoverable_and_diagnostics_are_opt_in():
    row = build_row(0, "dev", FAMILIES[0])
    env = build_environment("skillgym", {"component_weights": {"tool_errors": -0.25}})
    ids, _ = env.reset([row["prompt"]], [{"skillgym": row["skillgym"]}])
    invalid = env.step(ids, [""], [{"tool_calls": [{"id": "broken", "function": None}]}])[0]
    assert not invalid.done and "error" in json.loads(invalid.observation[-1]["content"])
    final = env.step(ids, ["STATUS: done"])[0]
    assert final.trajectory.total_reward == -0.25
    assert final.info["reward_details"]["skillgym"]["tool_errors"] == 1


def test_tie_log_keeps_adjacent_generations_separate():
    group = [{"reward_details": '{"item":{"id":"a"}}', "environment_reward": 0}] * 8
    mixed = [*group[:-1], {**group[-1], "environment_reward": 1}]
    assert [r["all_tied"] for r in group_records(group + mixed, 8)] == [True, False]
    with pytest.raises(ValueError, match="complete groups"):
        list(group_records(group[:-1], 8))
    with pytest.raises(ValueError, match="mixes"):
        list(group_records([*group[:-1], {**group[-1], "reward_details": '{"item":{"id":"b"}}'}], 8))
