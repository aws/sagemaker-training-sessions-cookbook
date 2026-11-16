# DPO Preference Alignment

[DPO](https://arxiv.org/abs/2305.18290) (Direct Preference Optimization) aligns
a model from **paired** preferences: for each prompt, a *chosen* reply and a
*rejected* one. It raises the policy's log-probability of the chosen reply
relative to a frozen reference model, and lowers it for the rejected reply,
with no reward model and no sampling during training.

The training session computes the DPO loss on the service: each training call
names `loss_fn="dpo_sigmoid"`. The client renders and packs the pairs and
supplies the reference model's log-probs, which the same training session
scores before its first update. This needs a `sagemaker-train`
release that includes `LossFunction.DPO_SIGMOID`; with an older SDK the recipe
stops before opening a session and says which package to upgrade.

## Run

Set up the environment and account config first (see the
[repo README](../../../README.md)). Loading a HuggingFace dataset needs
`datasets` (`pip install datasets`, or the `code-rl` extra). Then:

```bash
python -m training_sessions_cookbook.recipes.preference_dpo.train \
    --base_model_arn "$BASE_MODEL_ARN" \
    --model_package_group_arn "$MODEL_PACKAGE_GROUP_ARN" \
    --role_arn "$ROLE_ARN" \
    --output_s3_path "$OUTPUT_S3_PATH" \
    --dataset_path HuggingFaceH4/ultrafeedback_binarized \
    --train_split train_prefs --eval_split test_prefs \
    --beta 0.1 --batch_size 64 --learning_rate 5e-6

# Or drive everything from the preset
python -m training_sessions_cookbook.recipes.preference_dpo.train \
    --config training_sessions_cookbook/recipes/preference_dpo/configs/dpo_ultrafeedback.json
```

Launcher: [`examples/dpo_ultrafeedback.sh`](../../../examples/dpo_ultrafeedback.sh)
(sources `.env` for account ARNs; optional MLflow publishing).

## Data

Three row shapes load:

- **`HuggingFaceH4/ultrafeedback_binarized`** (the preset; MIT): `chosen` and
  `rejected` are whole conversations ending in the assistant reply. Use the
  `train_prefs` and `test_prefs` splits (the recipe picks them by default for
  this dataset).
- **`Anthropic/hh-rlhf`** (MIT): `chosen` and `rejected` are
  `Human:`/`Assistant:` transcripts; the turns before the last reply become the
  prompt.
- **Local JSONL**, one object per line with `prompt`, `chosen` and `rejected`.
  `prompt` is a string or a chat-message list; `chosen` and `rejected` are
  strings, or message lists ending in the assistant reply.

```json
{"prompt": "What is 2+2?", "chosen": "2+2 is 4.", "rejected": "2+2 is 5."}
```

Earlier turns are prompt only (weight 0); only the final reply is scored. A row
whose chosen and rejected conversations disagree before the final reply is
dropped.

Pairs are rendered in the same qwen3 chat layout as the KTO and SFT recipes:
the prompt ends with the assistant header and an empty `<think>` block, and
each reply is its text plus `<|im_end|>`. Text-only pairs only.

### Length limits

A pair is sent as one packed row holding both sides, so the prompt counts
twice against the model's maximum sequence length. With prompt length `p` and
reply lengths `c` and `r`, the packed row is `(p + c - 1) + (p + r - 1) + 1`
tokens. The reference pass sends the same packed rows as training, so the
packed row is the only length that has to fit.

The recipe drops pairs whose side exceeds `--max_length` (default 4096, which
keeps every packed row under 8,192 tokens). Set `--packed_row_token_limit` to
your model's maximum sequence length to also drop pairs whose packed row
exceeds it.

## The reference model

The reference is the frozen base model. A LoRA adapter starts at zero, so
until its first update the training session *is* the base model.

So before the first `optim_step`, the recipe scores the reference on the
session itself. For every training batch and every eval batch it packs the
pairs without `ref_log_prob` and makes one call:

```python
forward(datums, loss_fn="dpo_sigmoid",
        loss_fn_config={"beta": beta, "reference_free": True})
```

The result's `loss_fn_outputs` hold the per-token log-probs, one row per datum
in the order sent, `len(model_input) + 1` values per row. The recipe joins
every entry (the SDK returns one per request when it splits a large call),
splits the values per datum, keeps the first `len(model_input)` of each row
(one per target token) and attaches them as `ref_log_prob`. Training then sends
`reference_free: false`.

It has to be the `dpo_sigmoid` forward: the service scores each side of a
packed pair on its own, so the rejected reply is conditioned on the prompt
alone. A `cross_entropy` forward of the same packed row would score the
rejected side with the chosen side in its context, and nothing downstream
would notice the wrong values.

The reference calls use the same batches as training, so each one is the size
of a training call. The values are cached in `{run_folder}/dpo_reference.npz`
(about 4 bytes per reply token), under a key built from the pairs' tokens, the
batches, the base model and the tokenizer.
`--reference_free` skips the reference entirely.

**Resume.** After the first update the session is no longer the reference
model, so it can't score the reference again. `--resume` reads the cache, and
stops with a message when the file is missing or its key doesn't match (a
changed dataset, data setting such as `--max_steps` or `--batch_size`, model or
tokenizer). Resume with the settings of the original run.

## What to watch

| Metric | Meaning | Healthy trend |
|---|---|---|
| `dpo/loss` | mean DPO loss over the step's pairs | starts at ln 2 ≈ 0.693, decreasing |
| `dpo/accuracy` | fraction of pairs whose chosen reward beats the rejected one | rising from chance |
| `dpo/chosen_reward` | mean `beta * (log pi_theta - log pi_ref)` on chosen replies | steady or rising |
| `dpo/rejected_reward` | the same on rejected replies | falling |
| `dpo/reward_margin` | chosen minus rejected reward | widening (> 0) |
| `dpo/sft_loss` | chosen-side NLL, only with `--sft_weight > 0` | steady or falling |
| `data/num_pairs` | pairs sent this step, counted by the client | close to `--batch_size` |
| `check/initial_loss_gap_from_ln2` | step 0 only: `abs(dpo/loss - ln 2)` | below `--initial_loss_tolerance` |

Every `--eval_every` steps a forward-only pass over the held-out pairs adds
`dpo/eval_loss`, `dpo/eval_accuracy`, `dpo/eval_reward_margin` and the other
`dpo/eval_*` metrics to that step's record. The held-out margin and accuracy
are the numbers to trust.

If `dpo/chosen_reward` falls along with `dpo/rejected_reward`, the model is
buying margin by lowering the probability of both replies. Lower the learning
rate, raise `--beta`, or add a small `--sft_weight`.

**Step-0 check.** When the run uses a reference and `--sft_weight` is 0, the
recipe logs `check/initial_loss_gap_from_ln2` and warns when it exceeds
`--initial_loss_tolerance` (0.05). The reference comes from the same session
and the same weights, so the gap should be numerical noise. A large gap means
the reference values were matched to the wrong pairs, or the reference isn't
the starting weights.
`--strict_checks` stops the run instead of warning; `--check_first_step`
also re-runs step 0's batch after the first update and checks the loss dropped.

## Expected results

To be filled from the reference run (`configs/dpo_ultrafeedback.json`, 300
steps), with metrics and plots in `results/preference_dpo/`.

| Metric | Start | Healthy trend | Reference run (300 steps) |
|---|---|---|---|
| `dpo/eval_loss` | ~0.693 | falls | to be filled |
| `dpo/eval_accuracy` | ~0.5 | rises | to be filled |
| `dpo/eval_reward_margin` | ~0 | rises and stays > 0 | to be filled |
| `check/initial_loss_gap_from_ln2` | — | small | to be filled |

## Key flags

| Flag | Default | Notes |
|---|---|---|
| `--beta` | `0.1` | temperature on the implicit reward; > 0 |
| `--label_smoothing` | `0.0` | conservative DPO; in [0, 0.5) |
| `--sft_weight` | `0.0` | adds this times the chosen side's NLL; >= 0 |
| `--reference_free` | off | no reference model, no reference pass |
| `--batch_size` | `64` | pairs per step |
| `--max_length` | `4096` | longest side; longer pairs are dropped |
| `--learning_rate` | `5e-6` | preference tuning wants a smaller LR than SFT |
| `--eval_every` | `50` | held-out pass cadence (`0` disables) |
| `--strict_checks` | off | stop the run when a step-0 check fails |

The SDK may split a large step into several requests; the service adds the
gradients and divides by the step's total pair count at `optim_step`, so the
update is the same as one request.

## Checkpoints

Every saved checkpoint is a SageMaker model package recorded in
`{run_folder}/checkpoints.jsonl`. `--save_every N` adds periodic full
checkpoints; the final checkpoint (weights + optimizer, resumable) is always
saved. `--resume --log_path <run_folder>` continues an interrupted run from
its newest checkpoint and reads the reference values cached in that folder;
keep `dpo_reference.npz` with the run (see "Resume" above).
