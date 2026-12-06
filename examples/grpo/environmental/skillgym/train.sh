#!/usr/bin/env bash
set -eu
output_dir="${SKILLGYM_OUTPUT_DIR:-/tmp/skillgym-grpo}"
status=0
torchrun --standalone --nproc_per_node=1 --module "${SKILLGYM_TRAIN_MODULE:-skillgym.halo_train}" \
    "${1:-examples/grpo/environmental/skillgym/grpo.yaml}" "${@:2}" --output_dir="$output_dir" || status=$?
if [[ -d "$output_dir/completions" ]]; then
    groups=$(mktemp "$output_dir/groups.XXXXXX")
    trap 'rm -f "$groups"' EXIT
    python -m skillgym.halo_groups "$output_dir/completions" > "$groups"
    mv "$groups" "$output_dir/groups.jsonl"
fi
exit "$status"
