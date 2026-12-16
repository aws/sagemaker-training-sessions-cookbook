"""Entry point for the instruction-following recovery recipe.

Stage 2 of the chain in the README: the student is the domain-SFT adapter
(``--init_from_checkpoint <SFT state ARN>``), the teacher is the ARN-less base
model, i.e. the model before fine-tuning (``--teacher base``, untempered), and
the prompts are instruction-following prompts (``--env_type ifeval``). The loop
lives in :mod:`training_sessions_cookbook.distill.train`::

    python -m training_sessions_cookbook.recipes.recover_if.train --help

Programmatic use::

    from training_sessions_cookbook.distill.train import build_parser, parse_with_config, run_async

    args = parse_with_config(
        build_parser("opd", envs=("ifeval",)),
        argv=["--config", "training_sessions_cookbook/recipes/recover_if/configs/opd_recover_qwen3_6_27b.json",
              "--init_from_checkpoint", sft_state_arn],
    )
    await run_async(args)      # use run(args) in scripts

The GRPO control arm - same student, prompts and reward, reward-only advantages -
is :mod:`training_sessions_cookbook.recipes.recover_if.train_grpo`.
"""

from training_sessions_cookbook.distill.train import main as distill_main


def main() -> None:
    distill_main("opd", envs=("ifeval",))


if __name__ == "__main__":
    main()
