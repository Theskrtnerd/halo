"""Native multi-turn SkillGym environment registered for training and eval."""

import math
from functools import partial

from halo.environments.episodes.episode_keys import CONTEXT_KEY, EPISODE_SLICES_KEY, REWARD_DETAILS_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, NativeToolResult
from skillgym.halo_core import (
    SkillGymSession,
    diagnostic_names,
    is_monitor_selected,
    job_tools,
    monitor_penalty,
)


class SkillGymToolError(ValueError):
    pass


class SkillGymEnvironment(NativeToolUseEnvironment):
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    DEFAULT_MAX_TURNS = 16
    DIAGNOSTICS = diagnostic_names()
    SHAPING_COMPONENTS = (*DIAGNOSTICS, *diagnostic_names("desk"), "monitor_penalty")

    def __init__(
        self,
        component_weights=None,
        monitor=None,
        monitor_fraction=0.0,
        monitor_cap=0.0,
        allow_test=False,
        suite="synthetic",
        **kwargs,
    ):
        self.suite = suite
        self.DIAGNOSTICS = diagnostic_names(suite)
        self.allow_test = allow_test
        self.weights = component_weights or {}
        if self.weights.keys() - set(self.DIAGNOSTICS) or not all(math.isfinite(w) for w in self.weights.values()):
            raise ValueError("Invalid SkillGym diagnostic weights")
        if not 0 <= monitor_fraction <= 1 or not math.isfinite(monitor_cap) or monitor_cap < 0:
            raise ValueError("Invalid SkillGym monitor fraction or cap")
        if monitor_fraction and not callable(monitor):
            raise ValueError("Sampling requires a callable monitor")
        self.monitor = monitor
        self.monitor_fraction = monitor_fraction
        self.monitor_cap = monitor_cap
        registry = NativeToolRegistry()
        for schema in job_tools(suite):
            fn = schema["function"]
            registry.register(
                NativeTool(
                    name=fn["name"],
                    description=fn["description"],
                    input_schema=fn["parameters"],
                    handler=partial(self._invoke, fn["name"]),
                )
            )
        kwargs.setdefault("max_length_cutoff_recoveries", 0)
        super().__init__(tool_registry=registry, **kwargs)

    def _reset_single(self, prompt, context=None):
        spec = context["skillgym"]
        if spec.get("suite", "synthetic") != self.suite:
            raise ValueError("SkillGym row and job suites differ")
        env = SkillGymSession(spec, allow_test=self.allow_test)
        trajectory = super()._reset_single(env.prompt, context)
        trajectory.info["_skillgym"] = env
        trajectory.info[EPISODE_SLICES_KEY] = {k: spec[k] for k in ("family", "workflow", "domain") if spec.get(k)}
        return trajectory

    def _invoke(self, name, /, **args):
        content, success = self.active_trajectory().info["_skillgym"].step(name, args)
        if not success:
            raise SkillGymToolError(content)
        return content

    def _result_from_call(self, tc, outcome):
        if isinstance(outcome, SkillGymToolError):
            return NativeToolResult(tc.id, tc.name, str(outcome), success=False)
        return super()._result_from_call(tc, outcome)

    def _unknown_tool_result(self, tc):
        env = self.active_trajectory().info["_skillgym"]
        content, _ = env.step(tc.name, tc.arguments)
        return NativeToolResult(tc.id, tc.name, content, success=False, unknown_tool=True)

    def _grade_episode(self, trajectory, context=None):
        env = trajectory.info["_skillgym"]
        verdict = env.grade(self._final_answer(trajectory) or "")
        objective = float(verdict.pop("passed"))
        if verdict.keys() != set(self.DIAGNOSTICS):
            raise ValueError(f"SkillGym diagnostic contract changed: {sorted(verdict)}")
        spec = trajectory.info[CONTEXT_KEY]["skillgym"]
        selected = is_monitor_selected(spec, self.monitor_fraction)
        shaping = {key: self.weights.get(key, 0.0) * value for key, value in verdict.items()}
        shaping["monitor_penalty"] = 0.0
        if selected:
            transcript = [m.to_dict(include_thinking=True) for m in trajectory.messages]
            shaping["monitor_penalty"] = -monitor_penalty(self.monitor, transcript, self.monitor_cap)
        trajectory.info[REWARD_DETAILS_KEY] = {
            "skillgym": {**verdict, "passed": objective, "monitor_selected": selected},
            "item": spec,
        }
        return EpisodeGrade(objective, shaping)

    def rollout_metrics(self, trajectory):
        metrics = super().rollout_metrics(trajectory)
        details = trajectory.info.get(REWARD_DETAILS_KEY, {}).get("skillgym")
        if details:
            metrics.update({f"skillgym/{k}": float(v) for k, v in details.items()})
            metrics[SOLVE_RATE_KEY] = details["passed"]
        return metrics


def build_skillgym(config):
    return SkillGymEnvironment(**config)


register_environment("skillgym", build_skillgym)
