"""Entry point for the math_opd recipe (OPD stage).

Stage 2 of the chain in the README: the student is the OpenThoughts-3 SFT adapter
(``--init_from_checkpoint <SFT state ARN>``), the teacher is a second training session on
``--teacher_base_model_arn`` (Qwen3.6-27B, ``--teacher session``) that scores every token the
student samples, and the prompts are competition-math problems (``--env_type math``). The loop
lives in :mod:`training_sessions_cookbook.distill.train`::

    python -m training_sessions_cookbook.recipes.math_opd.train \\
        --config training_sessions_cookbook/recipes/math_opd/configs/opd_qwen3_5_9b_from_q36_27b_d5to16_16k.json \\
        --init_from_checkpoint <SFT state ARN>

The GRPO control arm - same student, prompts and reward, reward-only advantages - is
:mod:`training_sessions_cookbook.recipes.math_opd.train_grpo`.
"""

from training_sessions_cookbook.distill.train import main as distill_main


def main() -> None:
    distill_main("opd", envs=("math",))


if __name__ == "__main__":
    main()
