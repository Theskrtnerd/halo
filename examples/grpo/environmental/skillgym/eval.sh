#!/usr/bin/env bash
set -eu
python -m skillgym.halo_eval --dataset skillgym --split "${2:-dev}" \
    --base_url http://localhost:8000/v1 --api_key local --model "${1:?provide the locally served model name}" \
    --training_config examples/grpo/environmental/skillgym/grpo.yaml \
    --seed 0 "${@:3}"
