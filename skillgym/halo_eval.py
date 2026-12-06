"""Score a locally served checkpoint on balanced dev or explicitly selected test items."""

import argparse
import json
import tempfile
from pathlib import Path

from halo.entrypoints.generic_env_eval import run_generic_env_eval
from halo.log import configure_cli_logging
from scripts.environments.eval_arguments import add_eval_args
from skillgym import halo_environment  # noqa: F401 -- registration for the stock evaluator
from skillgym.halo_rows import write_split


def main():
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    add_eval_args(parser)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--num_examples", type=int, default=0)
    parser.add_argument("--max_tokens", type=int)
    parser.add_argument("--temperature", type=float, default=0)
    parser.set_defaults(
        env_type="skillgym",
        prompt_field="prompt",
        answer_field="answer",
        context_fields=["skillgym"],
        group_by="family",
        id_field="id",
        max_turns=None,
        success_threshold=1.0,
    )
    args = parser.parse_args()
    args.env_kwargs = json.dumps({"allow_test": args.split == "test"})
    # A generated evaluation split is ephemeral, isolated from the training dataset.
    with tempfile.TemporaryDirectory() as tmp:
        if args.dataset == "skillgym":
            path = Path(tmp) / f"{args.split}.jsonl"
            write_split(path, args.split, 16, allow_test=args.split == "test")
            args.dataset = str(path)
        run_generic_env_eval(args)


if __name__ == "__main__":
    main()
