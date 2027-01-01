# math_opd results

Numbers behind the tables in
[`training_sessions_cookbook/recipes/math_opd/README.md`](../../training_sessions_cookbook/recipes/math_opd/README.md).
Run names: `qwen3_5_9b` (no fine-tuning), `sft_ot3` (SFT on OpenThoughts-3), `opd16k_d5to16` (OPD
from Qwen3.6-27B with 16K student rollouts on Skywork-OR1 difficulty 5-16 prompts) and
`grpo_d5to16` (GRPO on the same prompts). OPD and GRPO start from the SFT checkpoint.

| File | Contents |
| --- | --- |
| `training_metrics/opd16k_d5to16.csv` | per-step OPD training metrics (rollout reward, truncation, response length, grad norm, step time, in-run validation on AIME at 16K, reverse KL to the teacher), 100 steps |
| `training_metrics/grpo_d5to16.csv` | per-step GRPO training metrics (same columns, no reverse KL; in-run validation on AIME at 64K) |
| `plots/learning.png` | OPD vs GRPO learning curves |
