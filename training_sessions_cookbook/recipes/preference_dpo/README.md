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
  this dataset). The preset pins the dataset to one commit with
  `--dataset_revision`, so a hub update can't change its rows. A local path (a
  `.jsonl` file or a folder of data files) has no revision, so the flag is
  ignored there, with a warning.
- **`Anthropic/hh-rlhf`** (MIT): `chosen` and `rejected` are
  `Human:`/`Assistant:` transcripts; the turns before the last reply become the
  prompt.
- **Local JSONL**, one object per line with `prompt`, `chosen` and `rejected`.
  `prompt` is a string or a chat-message list; `chosen` and `rejected` are
  strings, or message lists ending in the assistant reply.

```json
{"prompt": "What is 2+2?", "chosen": "2+2 is 4.", "rejected": "2+2 is 5."}
```

A dataset with no `train` split needs `--train_split`: the recipe stops rather
than train on whichever split comes first, which can be a test split.

Earlier turns are prompt only (weight 0); only the final reply is scored. A row
whose chosen and rejected conversations disagree before the final reply is
dropped, and so is a row whose chosen and rejected replies are the same text
(`identical_replies`): its margin is 0 under any policy, so it adds no gradient
but would still count in `dpo/num_pairs` and `dpo/accuracy`.

Pairs are rendered in the same qwen3 chat layout as the KTO and SFT recipes:
the prompt ends with the assistant header and an empty `<think>` block, and
each reply is its text plus `<|im_end|>`. Text-only pairs only.

### Length limits

A pair is sent as one packed row holding both sides, so the prompt counts
twice against the row's token limit. With prompt length `p` and
reply lengths `c` and `r`, the packed row is `(p + c - 1) + (p + r - 1) + 1`
tokens. The reference pass sends the same packed rows as training, so the
packed row is the only length that has to fit.

The recipe drops pairs whose side exceeds `--max_length` (default 4096, which
keeps every packed row under 8,192 tokens). To also drop pairs whose packed row
is too long, set `--packed_row_token_limit` to the longest packed row the
service accepts for your model, which can be shorter than the model's context
length. A row over that limit can fail the whole session, not only its pair.
Each step logs its longest packed row as `data/longest_packed_row`.

## The reference model

The reference is the frozen base model. A LoRA adapter starts at zero, so
until its first update the training session *is* the base model.

So before the first `optim_step`, the recipe scores the reference on the
session itself. For every training batch and every eval batch it packs the
pairs without `ref_log_prob` and makes one call per request group (see
"Request groups" below):

```python
forward(datums, loss_fn="dpo_sigmoid",
        loss_fn_config={"beta": beta, "reference_free": True})
```

The result's `loss_fn_outputs` hold the per-token log-probs, one row per datum
in the order sent, `len(model_input) + 1` values per row. The recipe joins
every entry (the SDK returns one per request when it splits a large call),
splits the values per datum, keeps the first `len(model_input)` of each row
(one per target token) and attaches them as `ref_log_prob`. Training then sends
`reference_free: false`. A log-prob is at most 0, so a reference value above
1e-4 at a trained position means the output isn't laid out the way the recipe
reads it; the recipe stops there rather than train on wrong values.

It has to be the `dpo_sigmoid` forward: the service scores each side of a
packed pair on its own, so the rejected reply is conditioned on the prompt
alone. A `cross_entropy` forward of the same packed row would score the
rejected side with the chosen side in its context, and nothing downstream
would notice the wrong values.

**Request groups.** The SDK sends one call as several requests when its
estimated payload passes 10,000,000 bytes (10 bytes per token or per-token
value) or 1,024 datums. A training datum carries `ref_log_prob` and a reference
datum doesn't, so left to the SDK, the same batch would be cut at different
points for the two calls. The recipe cuts each batch itself, into request
groups of at most 1,024 pairs and 8,000,000 estimated bytes counting
`ref_log_prob`, and sends the reference forward, the training
`forward_backward` and the eval forward one group at a time, with the same
groups. Each group then goes out as one request. The service adds the
gradients of a step's requests and divides by the step's total pair count at
`optim_step`, so the update is the same as one request. The preset's batches
of 64 pairs fit in one request each; at UltraFeedback lengths a `--batch_size`
of about 230 or more needs two. `data/num_requests` logs the count per step.

**Cache.** The values are cached in `{run_folder}/dpo_reference.npz` (about 4
bytes per reply token), under a key built from the pairs' tokens, the batches,
the base model, the tokenizer and the request limits. The train values are
saved as soon as they are scored, before the eval pass. Before its first update
a new session is the base model, so a new run in the same `--log_path` reuses
any split the cache already holds under the same key and scores only what is
missing. It does so only when `--base_model_arn` ends in a model version (such
as `.../1.23.0`): an ARN without one can resolve to a newer model than the one
the cache was scored on. `--reference_free` skips the reference entirely.

**Resume.** After the first update the session is no longer the reference
model, so it can't score the reference again. `--resume` reads the cache, and
stops with a message when the file is missing or its key doesn't match (a
changed dataset, data setting such as `--max_steps` or `--batch_size`, model,
tokenizer or recipe version). Resume with the settings of the original run.
A missing cache stops the run before a session opens. When the newest
checkpoint is the final one and no step is left, the run trains and saves
nothing more; with a higher `--num_epochs` it continues from that checkpoint.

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
| `data/num_requests` | requests the step was sent as (see "Request groups") | 1 for the preset |
| `check/initial_loss_gap_from_ln2` | first trained step only: `abs(dpo/loss - ln 2)` | below `--initial_loss_tolerance` |
| `check/initial_eval_loss_gap_from_ln2` | baseline record only: `abs(dpo/eval_loss - ln 2)` | below `--initial_eval_loss_tolerance` |

Every `--eval_every` steps a forward-only pass over the held-out pairs adds
`dpo/eval_loss`, `dpo/eval_accuracy`, `dpo/eval_reward_margin` and the other
`dpo/eval_*` metrics to that step's record. The held-out margin and accuracy
are the numbers to trust.

**Baseline.** Before the first update, the recipe runs one held-out pass and
writes it to `metrics.jsonl` as its own record, with `"step": 0` and
`"phase": "pre_training_baseline"`, as the RL recipes do with `--val_at_start`.
The in-loop eval at step 0 is then skipped. `--no-eval_at_start` turns the
baseline off.

If `dpo/chosen_reward` falls along with `dpo/rejected_reward`, the model is
buying margin by lowering the probability of both replies. Lower the learning
rate, raise `--beta`, or add a small `--sft_weight`.

**Checks before the first update.** When the run uses a reference and
`--sft_weight` is 0, every loss before the first update should be ln 2: each
pair's margin is 0. The recipe checks it twice:

- The baseline's `dpo/eval_loss`, logged as `check/initial_eval_loss_gap_from_ln2`,
  against `--initial_eval_loss_tolerance` (1e-3). The baseline sends the same
  eval batches, in the same request groups, that the reference pass scored, so
  the gap should be numerical noise. A baseline that returns no
  `dpo/eval_loss` fails the check.
- The first trained step's `dpo/loss`, logged as
  `check/initial_loss_gap_from_ln2`, against `--initial_loss_tolerance`
  (0.05). It runs on the first step that trains, so it still runs when batch 0
  has no pair that can be sent.

A large gap means the reference values were matched to the wrong pairs, or the
reference isn't the starting weights. Each check warns; `--strict_checks`
stops the run instead (the baseline check stops it before any update).
`--check_first_step` also re-runs the first step's batch after its update and
checks the loss dropped.

## Expected results

To be filled from the reference run (`configs/dpo_ultrafeedback.json`, 300
steps), with metrics and plots in `results/preference_dpo/`.

| Metric | Start | Healthy trend | Reference run (300 steps) |
|---|---|---|---|
| `dpo/eval_loss` | ~0.693 | falls | to be filled |
| `dpo/eval_accuracy` | ~0.5 | rises | to be filled |
| `dpo/eval_reward_margin` | ~0 | rises and stays > 0 | to be filled |
| `dpo/eval_loss` at the baseline | ~0.693 | — | to be filled |
| `check/initial_eval_loss_gap_from_ln2` | — | below 1e-3 | to be filled |
| `check/initial_loss_gap_from_ln2` | — | below 0.05 | to be filled |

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
| `--eval_at_start` | on | held-out baseline before the first update |
| `--dataset_revision` | none | HuggingFace dataset commit to load; the preset pins one |
| `--strict_checks` | off | stop the run when the baseline or first-trained-step check fails |

## Checkpoints

Every saved checkpoint is a SageMaker model package recorded in
`{run_folder}/checkpoints.jsonl`. `--save_every N` adds periodic full
checkpoints; the final checkpoint (weights + optimizer, resumable) is always
saved. `--resume --log_path <run_folder>` continues an interrupted run from
its newest checkpoint and reads the reference values cached in that folder;
keep `dpo_reference.npz` with the run (see "Resume" above).
