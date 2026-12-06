from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main
from skillgym import halo_environment  # noqa: F401 -- register before the training driver resolves environment_type

if __name__ == "__main__":
    with_distributed_teardown(main)()
