"""GRPO control for the instruction-following recovery recipe.

The same damaged student, prompts, environment and reward as
:mod:`training_sessions_cookbook.recipes.recover_if.train`, with the
distillation term removed: advantages come from the IFEval reward alone,
group-standardised. It exists so "does distillation reach the target faster
than RL?" can be asked where both arms actually move -- the recovery setting,
rather than a benchmark the student has already saturated::

    python -m training_sessions_cookbook.recipes.recover_if.train_grpo --help

Pair it with a recovery run on the same ``--init_from_checkpoint``: the OPD
arm is the distillation curve, this is its reference curve.
"""

from training_sessions_cookbook.rl.train import build_parser, parse_with_config, run


def main() -> None:
    # Parser restricted to the instruction-following environment, as in the
    # OPD entry point, so the two arms differ only in where advantages come from.
    parser = build_parser(envs=("ifeval",))
    args = parse_with_config(parser)
    run(args)


if __name__ == "__main__":
    main()
