"""Single-rank pilot with a sampled SkillGym turn scored across the first push."""

import json
import math
from pathlib import Path

from datasets import Dataset, DatasetDict

from halo.entrypoints.script import with_distributed_teardown
from halo.environments.rollouts.engine_wire import capture_generation_tokens
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.rollout.push_parity import PARITY_MAX_MEAN_GAP_NATS, _trainer_logps
from scripts.training.grpo.environmental import main
from skillgym import halo_environment  # noqa: F401 -- register for the driver
from skillgym.halo_core import SkillGymSession, job_tools


def load_pilot_rows(args, parallelism_config, **kwargs):
    """The pilot uses a single local train JSONL. Halo's generic loader would alias its first 100 rows as test."""
    if parallelism_config.data_parallel_size != 1:
        raise ValueError("Pilot row loading requires one data-parallel rank")
    rows = Dataset.from_json(args.dataset)
    if {row["split"] for row in rows["skillgym"]} != {"train"}:
        raise ValueError("Pilot inputs must contain only SkillGym training items")
    return DatasetDict(train=rows), False


class PilotTrainer(DistributedAsyncEnvironmentalGRPOTrainer):
    def _start_rollout_generation(self):
        if self._rollout_generation_started:
            return
        if self.accelerator.num_processes != 1 or self._prefetch_enabled:
            raise ValueError("The pilot parity probe requires one training rank and synchronous sampling")
        client = self._weight_sync_client.scoring_client
        spec = self.train_dataset[0]["skillgym"]
        messages = SkillGymSession(spec).prompt
        tools = job_tools(spec.get("suite", "synthetic"))
        payload = {
            "model": client.served_model_id(),
            "messages": messages,
            "tools": tools,
            "max_tokens": 256,
            "seed": 7300,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "logprobs": True,
            "return_token_ids": True,
            "stop": ["<|call|>"],
        }
        reply = client.request("POST", "/v1/chat/completions", retry=False, timeout=90, json=payload).json()
        sampled, served, prompt = capture_generation_tokens(reply["choices"][0], reply, "vllm")
        rendered = self.processing_class.apply_chat_template(
            messages, tools=tools, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        if not sampled or prompt != rendered:
            raise ValueError("Sampled SkillGym turn has missing completion IDs or different trainer prompt IDs")
        trained = _trainer_logps(self, prompt + sampled)[-len(sampled) :]
        record = {"item": spec, "prompt_ids": prompt, "sampled_ids": sampled, "trainer": trained}
        path = Path(self.args.output_dir) / "sampled-parity.json"

        def compare(phase, engine):
            gap = sum(abs(a - b) for a, b in zip(trained, engine, strict=True)) / len(trained)
            record[phase] = {"engine": engine, "mean_absolute_gap_nats": gap}
            path.write_text(json.dumps(record))
            if not math.isfinite(gap) or gap > PARITY_MAX_MEAN_GAP_NATS["bf16"]:
                raise ValueError(f"SkillGym sampled parity {phase}: {gap} nats")

        compare("before_push", served)
        super()._start_rollout_generation()
        compare("after_push", client.score_completion_logprobs(prompt, sampled))


if __name__ == "__main__":
    with_distributed_teardown(main)(PilotTrainer, load_pilot_rows)
