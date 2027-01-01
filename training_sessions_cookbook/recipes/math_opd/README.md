# math_opd: SFT, then on-policy distillation, for math reasoning

A two-stage recipe for Qwen3.5-9B on competition math: supervised fine-tuning (SFT) on
OpenThoughts-3 traces, then **on-policy distillation (OPD)** from Qwen3.6-27B with the student's
rollouts capped at 16K tokens. Under a 32K answer budget each stage raises AIME:

| AIME 2024/2025/2026 at a 32K answer budget | avg@64 | AIME 25 | AIME 26 |
| --- | --- | --- | --- |
| Qwen3.5-9B | 0.560 | 0.512 | 0.553 |
| 1. + SFT on OpenThoughts-3 | 0.695 | 0.676 | 0.693 |
| 2. + OPD from Qwen3.6-27B, 16K rollouts, step 21 | **0.771** | **0.761** | **0.754** |

| Stage | What | Config |
| --- | --- | --- |
| 1. SFT | LoRA SFT of Qwen3.5-9B on 19,200 OpenThoughts-3 math traces (QwQ-32B) | `configs/sft_ot3_qwen3_5_9b.json` |
| 2. OPD | on-policy distillation from Qwen3.6-27B (teacher as a second session), pure distillation (`alpha_task` 0), student rollouts capped at 16K | `configs/opd_qwen3_5_9b_from_q36_27b_d5to16_16k.json` |
| control | GRPO from the same SFT checkpoint, same prompts | `configs/grpo_qwen3_5_9b_d5to16.json` |
| eval | answer budget, samples per problem and sampling for AIME and for the validation slice | `configs/eval_aime.json`, `configs/eval_val.json` |

All stages: thinking on (`--template hf --reasoning auto`), LoRA 64/128, 64 prompts x 4
responses per RL step, Skywork-OR1 prompts that DeepSeek-R1-Distill-Qwen-32B gets wrong 5-16
times out of 16 ("d5to16"). Evaluation: AIME 2024/2025/2026 (89 problems), recommended sampling
(T 1.0, top_p 0.95, top_k 20), at a 32K answer budget; the results also report 16K.

## Data

Nothing is shipped except `val_ids.txt` (375 Skywork-OR1 row IDs). Every file is rebuilt from
Hugging Face at run time, byte-identical to the files used for the results below:

```bash
python tools/build_math_opd_data.py --out data/math_opd
```

| File | Source | Rows |
| --- | --- | --- |
| `ot3_math_sft_19712.jsonl` | `open-thoughts/OpenThoughts3-1.2M` shards 0-99, math, filtered by `tools/prepare_ot3_math_sft.py` | 19,200 train + 512 eval |
| `skywork_d32_5to16_noval.jsonl` | `Skywork/Skywork-OR1-RL-Data` (math), deduplicated, AIME/MATH-500 overlaps dropped, rows R1-Distill-Qwen-32B gets wrong 5-16 of 16 times, validation IDs removed, seed-0 order | 38,713 |
| `skywork_val400.jsonl` | the rows of `val_ids.txt` | 375 |
| `math/aime24.jsonl`, `aime25`, `aime26`, `math500` | `math-ai/aime24`, `aime25`, `aime26`, `HuggingFaceH4/MATH-500` | 30 / 30 / 29 / 500 |

The **validation slice** (`skywork_val400.jsonl`) is for picking checkpoints, so AIME stays a test
set: 375 Skywork-OR1 problems never used for training (outside the first 10,000 rows of the
training prompts, and removed from `skywork_d32_5to16_noval.jsonl`), stratified by R1-Distill-32B
difficulty (5-9 / 10-13 / 14-16), screened with the untrained Qwen3.5-9B (kept problems it solves 1-7 of 8 times, at most ~10% at 0/8).
Because the screen used the untrained model, use the slice to rank checkpoints of one run, not to
compare against that model.

## Running

`examples/math_opd.sh` runs each stage (OPD through `recipes/math_opd/train.py`, the GRPO
control through `recipes/math_opd/train_grpo.py`, SFT and evaluation through the shared `sft/`
and `eval/` entry points); account values come from `.env` (`ROLE_ARN`,
`MODEL_PACKAGE_GROUP_ARN`, `OUTPUT_S3_PATH`, see `env.example.sh`), everything else from the presets.

```bash
bash examples/math_opd.sh data               # 0. rebuild the data from Hugging Face
bash examples/math_opd.sh sft                # 1. SFT on OpenThoughts-3
export SFT_RUN=results/math_opd/sft/<run>
bash examples/math_opd.sh eval base          # 2. AIME at 32K of the untrained model
bash examples/math_opd.sh eval sft           #    ... and of the SFT adapter
bash examples/math_opd.sh opd                # 3. OPD, 16K student rollouts (from SFT_RUN's final state)
bash examples/math_opd.sh grpo               # 4. GRPO control (independent of 3)
export OPD_RUN=<opd run folder> GRPO_RUN=<grpo run folder>
bash examples/math_opd.sh eval opd           # 5. AIME at 32K after OPD / after the control
bash examples/math_opd.sh eval grpo
bash examples/math_opd.sh eval opd val       #    the held-out validation slice (at 32K)
CKPT=<sampler ARN> bash examples/math_opd.sh eval opd   # a specific checkpoint
MAX_TOKENS=16384 bash examples/math_opd.sh eval opd     # at a 16K answer budget
SAMPLES=64 bash examples/math_opd.sh eval opd           # 64 samples per problem (avg@64)
```

`eval` reads its settings from `configs/eval_aime.json` (89 problems x 16 samples at 32K) or
`configs/eval_val.json` (the training configs' `math_val` x 4 samples at 32K), both at T 1.0,
top_p 0.95, top_k 20. `MAX_TOKENS`, `SAMPLES`, `PASS_K`, `MATH_VAL`, `TEMPERATURE`, `TOP_P` and
`TOP_K` override them. Scores are avg@k (the mean over the k samples, i.e. pass@1); pass@k is
recorded alongside.

**Validation.** The OPD and GRPO runs score the validation slice (the configs' `math_val`) at
step 0 and every 5 steps (`val_every`, 4 samples per prompt). In-run validation uses the run's
rollout budget, so the 16K-rollout OPD run validates at 16K. To choose a checkpoint for a 32K
serving budget, score saved checkpoints with `eval <run> val` (32K by default), pick the best,
then report AIME at that checkpoint. The same command lets you score checkpoints in parallel
instead: set `val_every 0` in the config, so training is not paused by validation, and run
`CKPT=<sampler ARN> bash examples/math_opd.sh eval opd val` on each saved checkpoint.
`MATH_VAL=<file>` points it at another validation file.

Resuming a run passes `--data_start_index <start_step x batch_size>` so it continues with fresh
prompts instead of re-reading the pool from row 0.

## Results

*Single seed per run; avg@16 on 89 problems carries about +-2-3 points. Numbers are in
[`results/math_opd/`](../../../results/math_opd).*

AIME 2024/2025/2026, avg@16 (avg@64 where measured), at 16K and 32K answer budgets:

| Model | 16K | 32K | 32K, avg@64 | AIME 25 @32K | AIME 26 @32K |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-9B | 0.140 | 0.569 | 0.560 | 0.521 | 0.558 |
| + SFT on OpenThoughts-3 | **0.546** | 0.697 | 0.695 | 0.662 | 0.711 |
| + OPD from Qwen3.6-27B, 16K rollouts, step 21 | 0.506 | **0.773** | **0.771** | **0.785** | 0.741 |
| + GRPO, step 100 (control) | 0.497 | 0.718 | | 0.717 | 0.713 |

**1. SFT.** OpenThoughts-3 traces (QwQ-32B) are short, at most ~18K tokens, so the student learns
to finish by ~16K. That is a large gain at tight budgets: +41 points at 16K and +13 at 32K.

**2. OPD.** About 20 OPD steps from the SFT checkpoint, with the student's rollouts capped at 16K,
add another +8 points at 32K (both AIME 2025 and AIME 2026 improve), and score 4 points below the
SFT model at 16K. GRPO from the same checkpoint and prompts adds 2 points at 32K.

**When to stop OPD.** The gain is early; continuing lets answers grow long again, which costs the
short budgets:

| OPD step (16K rollouts) | 0 (SFT) | 9 | 21 | 39 | 57 | 81 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AIME @16K | 0.546 | 0.211 | **0.506** | 0.484 | 0.459 | 0.029 | 0.061 |
| AIME @32K | 0.697 | 0.615 | **0.773** | 0.749 | 0.739 | 0.414 | 0.450 |

Step 9 is a short dip (answers briefly lengthen before settling). The shipped 16K config runs 30
steps; pick the checkpoint on the validation slice at your serving budget (`MAX_TOKENS=32768
eval opd val`), not on AIME.

**Learning curves.** OPD and GRPO per update, from the same SFT checkpoint and prompts (64 prompts
x 4 rollouts per update). The OPD run shown continued past the config's 30 steps to 100; the dotted
line marks step 30. GRPO was evaluated on AIME at 32K only at its start and end. Its rollouts are
capped at 64K (the GRPO config), OPD's at 16K, which is why OPD's median length sits at the cap
and most of its truncation is there.

![OPD vs GRPO learning curves](../../../results/math_opd/plots/learning.png)

**On SageMaker Training Sessions.** SFT, OPD and GRPO also run end to end on the service
(one seed): SFT held-out NLL 0.936 -> 0.853 over 150 steps; OPD and GRPO validation-slice
accuracy 0.36 -> 0.45 and 0.44-0.46 over 60 steps.

## Caveats

- Single seed per run; avg@16 on 89 problems carries about +-2-3 points.
- The results are for 16K and 32K answer budgets. Qwen3.5-9B is designed for longer budgets,
  and these conclusions should not be assumed to hold there.
- Use a teacher that shares the student's tokenizer. Qwen3.6-27B does; Qwen3.8-27B does not, and as
  an OPD teacher its log-probs at the student's stop tokens are unusable (the student stops ending
  its responses).

## References

Data and evaluation
- OpenThoughts-3 (SFT traces): Guha et al., *OpenThoughts: Data Recipes for Reasoning Models*, 2025. [arXiv:2506.04178](https://arxiv.org/abs/2506.04178); data: [`open-thoughts/OpenThoughts3-1.2M`](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M).
- Skywork-OR1 (RL prompts, validation slice): He et al., *Skywork Open Reasoner 1 Technical Report*, 2025. [arXiv:2505.22312](https://arxiv.org/abs/2505.22312); data: [`Skywork/Skywork-OR1-RL-Data`](https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data).
- DeepSeek-R1-Distill-Qwen-32B (difficulty filter): DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, 2025. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948).
- AIME 2024/2025/2026: problems from the Mathematical Association of America's American Invitational Mathematics Examination, via [`math-ai/aime24`](https://huggingface.co/datasets/math-ai/aime24), [`math-ai/aime25`](https://huggingface.co/datasets/math-ai/aime25) and [`math-ai/aime26`](https://huggingface.co/datasets/math-ai/aime26).
- MATH-500 (overlap filter): the subset of MATH (Hendrycks et al., *Measuring Mathematical Problem Solving With the MATH Dataset*, 2021, [arXiv:2103.03874](https://arxiv.org/abs/2103.03874)) chosen by Lightman et al., *Let's Verify Step by Step*, 2023, [arXiv:2305.20050](https://arxiv.org/abs/2305.20050); data: [`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500).

Methods
- On-policy distillation: Agarwal et al., *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*, 2023, [arXiv:2306.13649](https://arxiv.org/abs/2306.13649); Lu and Thinking Machines Lab, [*On-Policy Distillation*](https://thinkingmachines.ai/blog/on-policy-distillation/), 2025 (per-token reverse-KL advantage).
- GRPO (control): Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
- CISPO loss: MiniMax, *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention*, 2025. [arXiv:2506.13585](https://arxiv.org/abs/2506.13585).
- Models: [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (student), [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) (teacher).
