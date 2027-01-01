"""GRPO control for the math_opd recipe.

The same SFT student, prompts, environment and reward as
:mod:`training_sessions_cookbook.recipes.math_opd.train`, with the distillation term
removed: advantages come from the verifiable math reward alone, group-standardised::

    python -m training_sessions_cookbook.recipes.math_opd.train_grpo \\
        --config training_sessions_cookbook/recipes/math_opd/configs/grpo_qwen3_5_9b_d5to16.json \\
        --init_from_checkpoint <SFT state ARN>

The env reads its problems from local files (``$MATH_DATA_DIR``, written by
``tools/build_math_opd_data.py``), so it runs without internet.
"""

from training_sessions_cookbook.rl.train import build_parser, parse_with_config, run


def main() -> None:
    # Parser restricted to the math environment, as in the OPD entry point, so the two arms
    # differ only in where advantages come from.
    parser = build_parser(envs=("math",))
    args = parse_with_config(parser)
    run(args)


if __name__ == "__main__":
    main()
