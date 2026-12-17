# Recovering Instruction Following After Domain Fine-Tuning

Fine-tuning a chat model on a narrow domain (code, chemistry, internal
documents) teaches the domain and erodes general behavior, instruction
following first. This recipe repairs it with **on-policy distillation (OPD)
from the model before fine-tuning**: the fine-tuned student answers
instruction-following prompts, the pre-fine-tune model scores every token the
student actually sampled, and the student is pulled back toward the base
model's behavior on those prompts.

The same damaged student is also trained with **GRPO** on the same prompts and
the same verifier, so the two arms differ in one thing only: where the
per-token advantage comes from.

| | signal per response | source |
|---|---|---|
| **OPD** | one number per **token** | teacher log-probs |
| **GRPO** | one number per **response** | IFEval verifier reward |

Everything here ran on SageMaker AI Training Sessions with Qwen3.5-9B and the
presets in [`configs/`](configs/).

---

## Contents

- [Motivation](#motivation)
- [Setup](#setup)
- [Results](#results)
- [Learnings](#learnings)
- [Sampling from the teacher: serial vs. concurrent](#sampling-from-the-teacher-serial-vs-concurrent)
- [Run it](#run-it)
- [What this recipe exercises](#what-this-recipe-exercises): the Training Session operations
- [The distillation objective](#the-distillation-objective): the math
- [What to watch](#what-to-watch)
- [Key flags](#key-flags)
- [Implementation notes](#implementation-notes)

---

## Motivation

Domain SFT is usually where a model's general behavior is lost, and it is
easy to miss: the domain metric goes up, so the run looks like a success. The
question this recipe answers is what it costs to get the general behavior back
afterwards, and whether the domain survives the repair.

Two things make the pre-fine-tune model the natural teacher:

- **It already has the behavior you lost.** No reward model, no preference
  data, no stronger external model: the teacher is the checkpoint you started
  from.
- **Under LoRA it is free.** The base weights are frozen, so the base model is
  the student's own session with the adapter switched off
  ([section 3](#3-the-teacher-is-an-arn-less-sampling-client)). No second
  session, no second copy of the weights.

GRPO is the control: it needs only the verifier, and it is the usual way to
train on a checkable objective. If OPD is not cheaper or better than GRPO on the
same prompts, the teacher is not earning its place.

### How the SFT is rendered matters more than the recovery method

Qwen3.5's chat template has two response branches: reasoning (an open
`<think>` block, the default) and non-reasoning (`enable_thinking=False`, an
empty `<think>\n\n</think>\n\n` block). Code SFT data has no reasoning, so the
choice is which branch to write it into. Same data, same hyperparameters, same
149 steps, decoded in reasoning mode at T=0:

| SFT data rendered as | GSM8K | MMLU-Pro | math |
|---|---|---|---|
| Qwen3.5-9B, before SFT | 0.9356 | 0.7960 | 0.5314 |
| reasoning branch (`reasoning: auto`) | 0.0023 | 0.0140 | 0.1783 |
| **non-reasoning branch (`reasoning: off`)** | **0.9083** | **0.6400** | **0.4431** |

Supervising non-reasoning answers in the reasoning branch destroys it: the model
answers every question with Python. Rendering them in the closed branch keeps
the reasoning channel degraded but intact. **So the SFT preset here renders
with `reasoning: off`, and both recovery arms train and decode with
`reasoning: auto`.** These numbers come from separate evaluations on a similar
setup (same recipe and data, an independently trained SFT checkpoint); see
[Results](#results).

---

## Setup

```
Qwen3.5-9B  --SFT (code, reasoning off)-->  damaged student  --+-- OPD K=1 (teacher = Qwen3.5-9B)
                                                                +-- GRPO    (reward = IFEval verifier)
```

| setting | SFT | OPD recovery | GRPO recovery |
|---|---|---|---|
| preset | [`sft_code_qwen3_5_9b.json`](configs/sft_code_qwen3_5_9b.json) | [`opd_recover_qwen3_5_9b.json`](configs/opd_recover_qwen3_5_9b.json) | [`grpo_recover_qwen3_5_9b.json`](configs/grpo_recover_qwen3_5_9b.json) |
| data | 20,000 rows of [`nvidia/OpenCodeInstruct`](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) | [`allenai/IF_multi_constraints_upto5`](https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5), 18,221 checkable rows | same |
| signal | next-token NLL | sampled-token reverse KL to the base model | group-standardized IFEval-strict reward |
| template | `hf`, `reasoning: off` | `hf`, `reasoning: auto` | `hf`, `reasoning: auto` |
| LoRA rank / alpha | 64 / 128 | 64 / 128 (loaded from the SFT state) | 64 / 128 (loaded from the SFT state) |
| learning rate | 5e-5, linear | 1e-5 | 1e-5 |
| batch | 128 conversations | 256 prompts × 1 rollout | 64 prompts × 4 rollouts |
| rollouts per step | — | 256 | 256 |
| length | 150 steps, `max_length` 16,384 | one epoch = 71 steps, `max_tokens` 16,384 | 100 steps reported, `max_tokens` 16,384 |
| loss | cross-entropy | `importance_sampling` (corrects the trainer-sampler mismatch) | `importance_sampling` |
| teacher | — | `base`, `alpha_task` 0, no clip, no reference KL | — |
| sampling | — | temperature 1.0, `top_p` / `top_k` unset | same |
| validation | held-out NLL every 25 steps | IFEval (541 prompts × 4, T=1.0) every 10 steps | same |

### Sampling settings

The recommended settings for training rollouts, and the ones every preset here
uses, are **temperature 1.0 with `top_p` and `top_k` unset**, for both OPD and
GRPO. The loss assumes each rollout was sampled from the policy being trained;
rescaled or truncated sampling breaks that assumption. In-loop validation uses
the same settings. For held-out evaluation, use whatever the model's own
recommended decoding is; nothing is trained on those samples.

Both recovery arms see the same filtered prompt set, drawn with the same seed,
with `drop_last`: one epoch is 18,176 prompts, 71 steps for OPD and 284 for GRPO.

**Why OPD draws one rollout per prompt.** GRPO needs several rollouts per prompt
for its group baseline. The OPD advantage is per token and never reads the
group (`alpha_task 0`, `distill_adv_norm none`), so OPD spends the same 256
rollouts per step on 256 distinct prompts instead of 64. At matched rollouts
that is four times the prompt coverage per step; it also means one epoch is 71
OPD steps.

---

## Results

### IFEval during recovery (training sessions runs)

In-loop validation: IFEval prompt-level strict accuracy on all 541 prompts,
4 samples each at T=1.0 (avg@4, n = 2,164; standard error about ±0.006 near
0.9), in reasoning mode. In-loop validation samples at T=1.0, like the training
rollouts, because avg@4 needs four distinct samples per prompt; the held-out
table below decodes at T=0. Step 0 is the SFT checkpoint. Both arms generate 256
training rollouts per update (OPD 256 prompts × 1, GRPO 64 prompts × 4), so the
comparison is at matched rollouts; it is reported up to **60 updates = 15,360
rollouts**.

| updates | training rollouts | OPD K=1 | GRPO |
|---|---|---|---|
| 0 (SFT) | 0 | 0.7699 | 0.7537 |
| 10 | 2,560 | 0.8877 | 0.8646 |
| 20 | 5,120 | 0.9191 | 0.8785 |
| 30 | 7,680 | 0.9210 | 0.8799 |
| 40 | 10,240 | 0.9127 | 0.8882 |
| 50 | 12,800 | 0.9071 | 0.9071 |
| 60 | 15,360 | 0.9113 | 0.9210 |

Qwen3.5-9B itself scores 0.9076 on the same protocol (mean of 5 replicates,
0.9030–0.9117). The two step-0 values are the same SFT checkpoint scored in two
validation passes, 0.016 apart: treat differences of that size as noise (it is
larger than the binomial standard error because samples of one prompt are
correlated).

These runs used the code before the `time/*` sampling-split metrics landed, so
the committed metrics do not have them. They scored the teacher serially (the
presets now score it concurrently), GRPO sampled with 64 rollout workers (the
preset uses 256), and GRPO was launched for a full epoch (`max_steps` 284 in its
config); both arms are reported at 60 updates. None of this changes the updates,
only the wall clock.

![learning curves](../../../results/recover_if/learning.png)

[`results/recover_if/`](../../../results/recover_if/) has the run configs, the
per-step metrics up to the cutoff, the SFT loss curve, the OPD reverse-KL curve
(`opd_reverse_kl.png`), and 20 validation prompts with their responses at
steps 0 and 60 for each arm.

### Held-out retention (separate evaluations, similar setup)

Held-out benchmarks for these exact checkpoints are a follow-up. In separate
evaluations on a similar setup (same recipe, data and hyperparameters, an
independently trained SFT checkpoint, OPD read at its epoch end and GRPO at
step 99), decoded in reasoning mode at T=0, avg@1, 16,384 tokens, full prompt
sets:

| benchmark | n | Qwen3.5-9B | SFT | OPD K=1 | GRPO |
|---|---|---|---|---|---|
| math | 589 | 0.5314 | 0.4431 | 0.5671 | 0.5654 |
| GSM8K | 1,319 | 0.9356 | 0.9083 | 0.9393 | 0.9378 |
| MMLU-Pro | 2,000 | 0.7960 | 0.6400 | 0.7905 | 0.6915 |
| IFEval (the objective) | 541 × 4 | 0.9076 | 0.7629 / 0.7787 | 0.9076 | 0.9127 |
| OpenCodeInstruct (the SFT domain) | 500 | 0.170 * | 0.768 | 0.740 | 0.760 |

IFEval there is the in-loop protocol above; its two SFT values are step 0 of
each recovery run. \* Qwen3.5-9B's low code score is mostly response format
(it rarely emits a single gradable code block), not ability.

---

## Learnings

1. **Render non-reasoning SFT data in the non-reasoning branch.** It is the
   difference between a degraded reasoning channel and a destroyed one
   ([Motivation](#how-the-sft-is-rendered-matters-more-than-the-recovery-method)).
2. **Both methods recover the objective.** IFEval comes back to the
   pre-fine-tune level with either method.
3. **OPD gets there in fewer rollouts.** OPD reaches 0.9191 after 20 updates
   (5,120 rollouts), against 0.8785 for GRPO. By 50–60 updates the two perform
   similarly (within the 0.016 noise floor above). GRPO hill-climbs the reward
   directly, so run long enough it generally overtakes OPD on the objective;
   the goal here is recovery, and OPD gets there faster.
4. **OPD preserves more of what you did not train on.** In the held-out table, on MMLU-Pro, OPD returns
   to 0.7905 against Qwen3.5-9B's 0.7960; GRPO stays at 0.6915. OPD imitates the
   whole distribution of the pre-fine-tune model, GRPO only the part the verifier
   checks.
5. **Neither method gives back the domain.** OpenCodeInstruct stays within
   0.740–0.768 after either recovery: recovery is not a rollback of the SFT.
6. **One rollout per prompt is enough for OPD.** In the separate evaluations, at
   matched rollouts per step, K=1 and K=4 OPD curves are indistinguishable, so K=1 covers four times more
   prompts per step.
7. **On a shared engine, how you call the teacher sets the step time.** See the
   next section: the serial teacher queue was two-thirds of every OPD step on
   the service.

---

## Sampling from the teacher: serial vs. concurrent

OPD adds one teacher call per rollout: `compute_logprobs` on the prompt plus
the student's sampled response, a single forward pass with no decoding. With
`teacher: base` that call goes to the student's own inference engine. How the
calls are issued turns out to matter more than anything else in the step.

### The slow version: one teacher call at a time

The rollout collector launches every rollout of a step at once and hands each
finished group to a callback, in completion order
(`rl/rollouts.py: collect_grouped_batch_streamed_async`):

```python
tasks = [asyncio.create_task(_group(i, p)) for i, p in enumerate(prompts)]
for fut in asyncio.as_completed(tasks):
    idx, group = await fut
    await on_group_complete(group)          # blocks the loop until it returns
```

The callback computed the group's advantages, which for OPD is the teacher
call, and then queued the forward_backward submission:

```python
async def on_group(self, group):
    transitions = await _grouped_advantages(        # OPD: teacher compute_logprobs
        self._advantage_fn, [group], step=self._step, sampling_client=self._sampling_client)
    self._pending.extend(transitions)
    self._groups_since_submit += 1
    if self._groups_since_submit >= self._chunk_groups:
        await self._submit()                          # forward_backward sub-batch
```

Decoding never waits (all rollouts are already running), but teacher scoring
does: rollout N+1 cannot be scored until rollout N's call has returned, so
exactly one teacher request is ever in flight, and `--teacher_max_concurrency`
never comes into play. Whenever rollouts finish faster than one teacher call
takes, a queue builds and keeps draining after the last rollout has decoded.

### The fast version: score each finished group as its own task

`--advantage_concurrency N` turns the callback into a spawn. Each finished
group is scored in its own task, up to N at once (and still capped by
`--teacher_max_concurrency`); only the bookkeeping and the submission stay
serial, behind a lock (`rl/loops.py: _FbStreamer`):

```python
async def on_group(self, group):
    if self._adv_concurrency <= 0 or not self._first_done:
        self._first_done = True                       # first group inline: per-step setup
        await self._score_and_queue(group)
        return
    self._tasks.append(asyncio.create_task(self._score_and_queue(group)))

async def _score_and_queue(self, group):
    async with self._adv_sem:                         # <= advantage_concurrency at once
        transitions = await _grouped_advantages(
            self._advantage_fn, [group], step=self._step, sampling_client=self._sampling_client)
    async with self._lock:                            # bookkeeping + submit stay ordered
        self._pending.extend(transitions)
        self._groups_since_submit += 1
        if self._groups_since_submit >= self._chunk_groups:
            await self._submit()
```

`flush()` waits for every spawned task before the last submission, so every
group of the step still lands in that step's forward_backward before
`optim_step`: the update is unchanged, only the timing moves. The inference
engine batches whatever requests are in flight together, so concurrency is
what lets it batch teacher scoring at all. The OPD presets set
`advantage_concurrency 64` and `teacher_max_concurrency 64`.

### What it does to a step on the service

Same config as the OPD arm (K=1, 256 prompts, 16,384 tokens, from the same SFT
checkpoint), 10 steps each, validation off. Sampling = decode (step start to
the last rollout finishing) + after-decode (waiting on queued teacher calls and
submission):

| | serial (`advantage_concurrency 0`) | concurrent (`advantage_concurrency 64`) |
|---|---|---|
| step total | 806–1,278 s (mean 883) | 278–477 s (mean 343) |
| decode | 238–376 s | 241–442 s |
| after decode | 508–871 s | 5.5–35 s |
| teacher time per rollout (summed over calls) | 2.9–4.7 s | 3.9–18.5 s |
| most teacher calls in flight | 1 | 13–64 |
| generated tokens/s over the step | 1,605–2,665 | 4,043–7,458 |

Serial teacher scoring was two-thirds of every OPD step: each call took ~3 s,
rollouts finished faster than that, and the queue drained for 8–15 minutes
after decoding ended. Concurrent scoring hides it behind decoding: the mean
step drops from 883 s to 343 s, and after-decode from minutes to seconds. Each
teacher call takes longer when many are in flight, but they overlap. Where the
teacher is fast relative to rollout completions the serial queue never builds
and concurrency changes nothing, so measure before tuning: the
`time/decode_seconds`, `time/after_decode_seconds`, `time/advantage_seconds`
and `time/advantage_inflight_max` metrics split `time/sample_seconds` for
exactly this.

The reported recovery runs above used serial scoring (the presets now default
to concurrent); concurrency changes the wall clock, not the update.

---

## Run it

Setup: environment and account config per the [repo README](../../../README.md),
then the recipe's extras:

```bash
pip install -e '.[ifeval]'          # datasets, langdetect, nltk
python -m nltk.downloader punkt_tab # sentence counts identical to the reference IFEval impl
python tools/prepare_code_sft.py    # -> data/opencodeinstruct_sft.jsonl
```

The configs ship with `ACCOUNT_ID` / `YOUR_BUCKET` placeholders; the launcher
overrides them from `.env`, so you never edit a config to run it:

```bash
bash examples/recover_if.sh sft                     # stage 1: damage the model
export SFT_RUN=results/recover_if/sft_code_9b/<run> # printed by stage 1
bash examples/recover_if.sh recover                 # stage 2: OPD recovery
bash examples/recover_if.sh grpo                    # stage 3: GRPO control (independent of 2)
bash examples/recover_if.sh eval base               # IFEval, greedy, all four metrics
bash examples/recover_if.sh eval sft
export RECOVER_RUN=<OPD run folder> GRPO_RUN=<GRPO run folder>
bash examples/recover_if.sh eval recovered
bash examples/recover_if.sh eval grpo
bash examples/recover_if.sh domain sft              # domain retention (needs a sandbox)
```

Stages 2 and 3 only read the SFT checkpoint, so they can run side by side, each
in its own shell. Or drive a stage directly from its preset:

```bash
python -m training_sessions_cookbook.recipes.recover_if.train \
    --config training_sessions_cookbook/recipes/recover_if/configs/opd_recover_qwen3_5_9b.json \
    --init_from_checkpoint "$SFT_STATE_ARN" \
    --role_arn "$ROLE_ARN" --model_package_group_arn "$MODEL_PACKAGE_GROUP_ARN" \
    --output_s3_path "$OUTPUT_S3_PATH"

python -m training_sessions_cookbook.recipes.recover_if.train_grpo \
    --config training_sessions_cookbook/recipes/recover_if/configs/grpo_recover_qwen3_5_9b.json \
    --init_from_checkpoint "$SFT_STATE_ARN" ...
```

### Model and smoke switches

| Variable | Values | Presets selected |
|---|---|---|
| `MODEL` | `9b` (default), `27b` | `*_qwen3_5_9b*.json` / `*_qwen3_6_27b*.json` |
| `SMOKE` | unset (default), `1` | adds the `_smoke` suffix |

```bash
SMOKE=1 bash examples/recover_if.sh sft      # wiring check
MODEL=27b bash examples/recover_if.sh recover
```

The `*_smoke.json` presets run a few steps at 8K tokens on a handful of prompts:
enough to validate the account wiring, the SFT-to-OPD model-package hand-off and
the teacher-parity check before a full run. The Qwen3.6-27B presets are the same
recipe; only the 9B line has been run to completion. `BASE_MODEL_ARN` in `.env`
must name the same model as the preset's `base_model`, or the tokenizer and the
engine disagree.

### Measuring the damage and the retention

[`tools/eval_ifeval.py`](../../../tools/eval_ifeval.py) samples all 541
[google/IFEval](https://huggingface.co/datasets/google/IFEval) prompts (greedy
by default) from the base model (`--model base`, an ARN-less sampling client) or
an adapter (`--model <run folder or sampler ARN>`), and reports prompt- and
instruction-level accuracy, strict and loose, with a per-category breakdown in
`results/recover_if/ifeval_<model>/ifeval_metrics.json`. The SFT adapter should
score clearly below the base; if it does not, the domain run did not cause the
forgetting this recipe repairs.

`bash examples/recover_if.sh domain <model>` scores a checkpoint on 200 held-out
problems of the DeepCoder test split, sandbox-graded with the
[`code_rl`](../code_rl/) recipe's validation (needs `bash tools/sandbox_up.sh`).
The training loop has no eval-only mode, so the stage runs the pre-training
baseline validation (`--val_at_start`) plus one step at learning rate 0; read the
`metrics.jsonl` row with `"phase": "pre_training_baseline"`.

### Data

[`nvidia/OpenCodeInstruct`](https://huggingface.co/datasets/nvidia/OpenCodeInstruct)
(CC-BY-4.0; solutions generated by the Apache-2.0 Qwen2.5-Coder-32B-Instruct):
`tools/prepare_code_sft.py` keeps 20,000 Python questions whose solutions pass
all of their generated unit tests. Nearly every answer is a fenced code block, a
narrow output format, which is exactly the drift that costs IFEval points. Any
`messages`-style JSONL works in its place.

[`allenai/IF_multi_constraints_upto5`](https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5)
(IFTrain, ODC-BY): 95,373 prompts with 1–5 verifiable constraints. It mixes the
25 IFEval instruction types with IFBench-style types that have no checker here:

| `--ifeval_constraints` | Rows kept | Constraints scored |
|---|---|---|
| `all` (default): every constraint is an IFEval type | 18,221 (19.1%) | 29,279 |
| `any`: at least one IFEval type, others ignored | 71,004 (74.4%) | 113,351 of 248,446 (45.6%) |

> IFEval's constraint **types** also appear in IFTrain, so recovery measured on
> IFEval is in-distribution for constraint types; only the prompts differ. Use
> IFBench for an out-of-distribution check.

---

## What this recipe exercises

Beyond the objective itself, this is the cookbook's worked example of
**chaining three training stages through model packages**. Every stage boundary
is an explicit operation on the Training Session API, and each one is worth
understanding on its own.

### 1. A checkpoint is a SageMaker model package

Nothing is written to disk as weights. Each save registers a **model package**
in the group you pass as `--model_package_group_arn`, and the ARN is the only
handle the next stage needs:

```python
# training_sessions_cookbook/service/checkpoint_utils.py: save_checkpoint_async
await training_client.save_state_async(name, ttl_seconds=ttl)               # -> state_path
await training_client.save_weights_for_sampler_async(name, ttl_seconds=ttl) # -> sampler_path
```

Two kinds, and the difference matters at every stage boundary:

| kind | contains | ARN recorded as | used for |
|---|---|---|---|
| **state** | adapter weights **+ optimizer state** | `state_path` | resuming, and seeding the next stage |
| **sampler** | inference weights only | `sampler_path` | serving / evaluating that checkpoint |

Both land as one line per checkpoint in `{run_folder}/checkpoints.jsonl`
(`service/checkpoint_utils.py: CheckpointRecord`). That file *is* the interface
between stages — the launcher reads the final record and passes its `state_path`
to the next stage and its `sampler_path` to the evals. `--save_every N` adds
periodic checkpoints; the final one is always saved.

### 2. Adapting the SFT stage's adapter into the OPD / GRPO stage

The stage-2 and stage-3 sessions do **not** start from the base model. They
start from the stage-1 adapter, with a **fresh optimizer** — because the
objective has changed, so SFT's Adam moments are not merely useless but
actively wrong to carry over:

```python
# training_sessions_cookbook/service/session.py: open_session
if load_state_arn:            # --resume: same objective, continue the same run
    svc.create_training_client_from_state_with_optimizer(
        model_package_arn=load_state_arn, base_model=base_model_arn, rank=..., alpha=...)
elif init_weights_arn:        # --init_from_checkpoint: NEW objective, fresh optimizer
    svc.create_training_client_from_state(
        model_package_arn=init_weights_arn, base_model=base_model_arn, rank=..., alpha=...)
else:
    svc.create_lora_training_client(base_model_arn, rank=..., alpha=...)
```

So `--init_from_checkpoint <SFT state_path>` is the load-bearing flag of the
whole recipe. Three consequences:

- **`--lora_rank` / `--lora_alpha` must match the SFT stage** (64 / 128 in
  these configs). The checkpoint is loaded into *this* session's adapter; a
  different shape cannot accept it.
- **Step 0's sampler must be bound to the loaded weights, not the base.** With
  a plain LoRA client the step-0 policy *is* the base model (zero delta), so an
  ARN-less sampling client is correct. Initialized from a checkpoint it is not,
  so `create()` binds explicitly (`rl/backends/service.py`,
  `save_weights_and_get_sampling_client("initial-bound")`). Without this, step 0
  would roll out the undamaged base and measure nothing.
- **Omitting it makes OPD a no-op.** Student and base teacher would be the same
  model, every advantage would be ~0, and `distill/train.py` would emit the
  same-model warning instead of the "recovery distillation" line.

### 3. The teacher is an ARN-less sampling client

Under LoRA the base weights are frozen — everything the domain SFT learned
lives in the adapter. A sampling client created with **no** model package ARN
serves the base model with the adapter switched off, which is exactly the
weights before fine-tuning, inside the student's own session, with no second
session and no extra cost:

```python
training_client.create_sampling_client()                       # base model  = the teacher
training_client.create_sampling_client(model_package_arn=arn)  # a checkpoint = the student
```

The teacher never samples. It only scores, one `compute_logprobs` call per
sampled sequence (`distill/teacher.py`), and how those calls are issued sets
the step time ([serial vs. concurrent](#sampling-from-the-teacher-serial-vs-concurrent)).

### 4. Per step: bind the sampler, score, train

```
rollouts  ->  teacher compute_logprobs  ->  advantages  ->  forward_backward  ->  optim_step
```

One subtlety that is easy to get wrong and silent when you do:
`save_weights_for_sampler` **registers** a checkpoint but does not point the
sampling path at it, and a sample request without a `modelPackageArn` samples
the *base* model. So every refresh must save **and bind**:

```python
# rl/backends/service.py: refresh_sampler
self._sampling_client = self._tc.save_weights_and_get_sampling_client(f"refresh-{step:06d}")
```

Miss the bind and the run looks healthy while every rollout samples frozen base
weights for its entire length.


---

## The distillation objective

OPD and GRPO ship the **identical outer loss** and differ only in what fills
the per-token advantage $A_t$. Full derivation, with every symbol traced to the
function that computes it, in [`distill/LOSSES.md`](../../distill/LOSSES.md).

### Notation

| symbol | meaning | where it comes from |
|---|---|---|
| $q(\cdot \mid y_{<t};\theta)$ | student policy being trained | training engine |
| $q_{\text{old}}(y_t)$ | sampler's policy at rollout time | `transition.act_logprobs` |
| $p(\cdot \mid y_{<t})$ | teacher (the pre-fine-tune base model) | `compute_logprobs` |
| $y = (y_1 \ldots y_{\lvert y \rvert})$ | one sampled response | `transition.act_tokens` |
| $g$ | the group of responses to one prompt | `--responses_per_prompt` |
| $R(y)$ | verifier score of a whole response | `envs/ifeval.py: score_response` |

### The outer loss

$$
r_t(\theta) \;=\; \frac{q(y_t \mid y_{<t};\theta)}{q_{\text{old}}(y_t \mid y_{<t})}
\qquad\qquad
\mathcal{L}(\theta) \;=\; -\,\frac{1}{\sum_y \lvert y \rvert}\sum_{y}\sum_{t}
\mathrm{sg}\big[\,r_t(\theta)\,\big]\; A_t \; \log q(y_t \mid y_{<t};\theta)
$$

with $\mathrm{sg}[\cdot]$ a stop-gradient, so the gradient is
$-\,r_t A_t \nabla_\theta \log q$ averaged over tokens. These presets set
`"loss": "importance_sampling"`, `refresh_every: 1` and one `optim_step` per
rollout batch, so the student is never a step behind the sampler that generated
its rollouts.

$r_t$ is still not exactly 1. $q_{\text{old}}$ comes from the inference engine
and $q$ from the training engine: the same weights, but different kernels and
numerics, so the two log-probs of a token differ slightly. The importance weight
corrects that trainer-sampler mismatch. On the reported OPD run it was small
(`train/rollout_corr/kl` 0.0001–0.0003 nats per token; the step-0
`distill/logprob_check_abs_diff` 0.005), but nothing in the recipe assumes it is
zero. Keep `importance_sampling` (or a clipped loss) rather than dropping the
ratio.

### Sampled-token distillation: what fills $A_t$ under OPD

Reverse KL is an expectation over the student's **own** samples, which is what
makes it estimable from a rollout:

$$
\mathrm{KL}\big(q \,\|\, p\big) \;=\; \mathbb{E}_{y \sim q}\big[\log q(y) - \log p(y)\big]
$$

At the single token the student actually sampled, $\log q(y_t) - \log p(y_t)$ is
an unbiased (if noisy) estimate of that position's contribution. Taking its
**negative** as the advantage turns distillation into ordinary policy-gradient
RL — no new loss kernel, no teacher logits over the vocabulary, one scalar per
token:

$$
\boxed{\;A_t \;=\; \log p(y_t \mid y_{<t}) \;-\; \log q_{\text{old}}(y_t \mid y_{<t})\;}
$$

`distill/losses.py: reverse_kl_advantages`.
Substituted into the loss above, the gradient pushes **up** the tokens the
teacher likes more than the student and **down** those it likes less. Every
token carries its own number — that is the entire efficiency argument for OPD
over GRPO: ~$\lvert y \rvert$ signals per response instead of 1.

Three things that are easy to get wrong:

- **Unscored positions get $A_t = 0$, not a teacher log-prob of 0.** A missing
  score means "no gradient"; $\log p = 0$ would mean "the teacher is certain" —
  the opposite.
- **Both log-probs must come from comparable engines.** $\log q_{\text{old}}$ is
  the sampler's, $\log p$ is `compute_logprobs`. Subtracting across engines adds
  a constant offset to *every* advantage, which is what the step-0
  `--logprob_check_samples` probe exists to catch.
- **A teacher equal to the student gives $A_t \equiv 0$.** Hence
  `--init_from_checkpoint` is mandatory for this recipe to do anything.

### What fills $A_t$ under GRPO

$$
A_t \;=\; \frac{R(y) - \operatorname{mean}_{y' \in g} R(y')}{\operatorname{std}_{y' \in g} R(y') + \epsilon}
\qquad \text{identical for every } t \in y
$$

`rl/advantages.py: compute_grouped_advantages`. Two consequences that drive the
whole comparison:

1. **One scalar per episode.** Tens of thousands of response tokens share one
   number, so the signal is sparse.
2. **A group whose responses all score the same gets $A_t = 0$.** On
   IFEval-strict, where $R \in \{0,1\}$, a prompt the student always passes or
   always fails contributes **no gradient at all**. The usable fraction of a
   batch is the fraction of prompts with mixed outcomes — watch
   `rollout/reward_std`.

### The reference form, and what these configs turn off

The published reference form of on-policy distillation is the boxed $A_t$ and
nothing else. This implementation adds an advantage clip, a reference-KL brake,
an RMS normalizer and a task-reward mix — all of which are **off** in these
configs, so the OPD arm runs the reference form exactly:

| key | value | effect |
|---|---|---|
| `alpha_task` | `0.0` | pure distillation; the constraint reward is logged, not trained on |
| `clip_mode` | `none` | no clipping of $A_t$ anywhere (`adv_clip` unset) |
| `ref_kl_coef` | `0.0` | no brake toward the frozen starting policy |
| `distill_adv_norm` | `none` | advantages used at their natural scale |

Turn them on only as an ablation, and only one at a time
([`LOSSES.md` §5](../../distill/LOSSES.md) walks each stage in execution order).

> **`advantage_mode: grouped` is still required at `alpha_task = 0.0`.** It is a
> plumbing constraint, not a statistical one: with the task term zeroed the
> group baseline is multiplied by 0 and contributes nothing.


---

## What to watch

| Metric | Meaning | Healthy trend |
|---|---|---|
| `val/accuracy` | IFEval prompt-level strict accuracy at the training temperature | rising from the SFT level toward the base's |
| `distill/reverse_kl` | mean $\log q - \log p$ over sampled tokens | falling toward 0 |
| `distill/frac_sequences_scored` | fraction of rollouts the teacher scored | ~1.0; a drop means scoring failures, not a signal |
| `distill/logprob_check_abs_diff` | step-0 sampler vs. `compute_logprobs` gap | ~0 (`LOGPROB_CHECK_TOLERANCE` = 0.05) |
| `rollout/reward_mean` | fraction of rollouts satisfying every constraint (logged, not trained on, at `alpha_task 0`) | rising |
| `rollout/reward_std` | **the GRPO arm's usable signal** | near zero means most groups contribute no gradient |
| `rollout/frac_truncated` | responses cut at the token budget | low and **not rising** |
| `rollout/response_tokens_p50` | median response length | stable; a steady fall is length collapse |
| `time/after_decode_seconds` | sampling time spent waiting on the teacher after the last rollout decoded | near 0; large means raise `--advantage_concurrency` |

In-loop validation samples at temperature 1.0, so it reads below greedy
`tools/eval_ifeval.py` numbers. In-loop responses are kept in
`validation_examples.jsonl` and can be re-scored with all four IFEval metrics:

```bash
python tools/eval_ifeval.py --score_responses <run>/validation_examples.jsonl --step 50
```

### Truncation and length collapse

A response the sampler cut at the budget is still scored by the teacher, and
imitating a teacher that never concludes rewards "keep thinking", so length can
collapse while every other metric looks fine. Two controls:

- `--truncation_reward -0.1` (set in both presets) replaces the *grade* of a
  truncated response, so the task signal stops rewarding non-termination. In
  OPD it only acts through the task term: at `alpha_task 0` (these presets) it
  has no effect, and with `alpha_task > 0` it is how a length penalty enters
  the distillation advantage alongside the teacher signal.
- `--distill_skip_truncated` (off by default) withholds truncated responses from
  the teacher entirely. It also catches a reasoning block that opened and never
  closed.

Watch `rollout/frac_truncated` and response length together: rising truncation
with falling length is the signature.

---

## Key flags

| Flag | Value here | Notes |
|---|---|---|
| `--init_from_checkpoint` | the SFT run's final `state_path` | **required**; student starts as the domain model, fresh optimizer |
| `--teacher` | `base` | ARN-less sampling client = the model before fine-tuning |
| `--temperature` / `--top_p` / `--top_k` | `1.0` / unset / unset | recommended for training rollouts ([sampling settings](#sampling-settings)) |
| `--distill_method` | `opd` | sampled-token reverse-KL advantage |
| `--alpha_task` | `0.0` | pure distillation |
| `--clip_mode` / `--ref_kl_coef` / `--distill_adv_norm` | `none` / `0.0` / `none` | the reference OPD form; ablation knobs, off |
| `--batch_size` / `--responses_per_prompt` | OPD `256` / `1`, GRPO `64` / `4` | 256 rollouts per step in both |
| `--advantage_concurrency` / `--teacher_max_concurrency` | `64` / `64` | concurrent teacher scoring ([above](#sampling-from-the-teacher-serial-vs-concurrent)) |
| `--loss` | `importance_sampling` | importance weight corrects the trainer-sampler mismatch (see above) |
| `--lora_rank` / `--lora_alpha` | `64` / `128` | **must match the SFT stage** |
| `--max_tokens` | `16384` | drop to 8192 for a smoke run |
| `--reasoning` | SFT `off`, recovery `auto` | see [Motivation](#how-the-sft-is-rendered-matters-more-than-the-recovery-method) |
| `--truncation_reward` | `-0.1` | stops the task term rewarding non-termination; no effect in OPD at `alpha_task 0` |
| `--env_type` / `--ifeval_val` | `ifeval` / `ifeval` | IFTrain prompts; validation = IFEval |
| `--advantage_mode` | `grouped` | required even at `alpha_task 0` (plumbing) |
| `--max_fb_request_bytes` | `8000000` (default) | splits a forward_backward sub-batch under the service's 11 MB request limit |
| `--logprob_check_samples` | `8` | step-0 engine-parity probe; `0` skips it |

---

## Implementation notes

- Checkers: `rl/envs/ifeval_checks.py` adapts Google Research's IFEval
  reference (Apache-2.0; see
  [`THIRD_PARTY_NOTICES.md`](../../../THIRD_PARTY_NOTICES.md)) for all 25
  instruction types. Scored against the reference on its own published
  responses, every one of the 1,664 instruction verdicts matches, strict and
  loose, except the two prompts whose `letter` kwarg is not a letter (`#`, `!`):
  the reference substitutes a random letter there, this module counts the
  character requested. Without NLTK's Punkt data, sentence counts fall back to
  the reference's regex splitter (2 more verdicts differ on that set);
  `tokenizer_backend` is recorded in `ifeval_metrics.json`.
- Responses are scored on the answer only: a `<think>` block or a reasoning
  channel is stripped first (`rl/envs/ifeval.py: response_text`).
- In-loop validation uses the env registry hooks (`val_dataset_builder` /
  `val_score`), so `--val_dataset_path` files must be in the env's row shape
  (`{"question", "answer"}` — see `normalize_row`).
- Checkpoints: every save is a model package recorded in
  `{run_folder}/checkpoints.jsonl`. `--resume --log_path <run_folder>` continues
  an interrupted run (weights **and** optimizer, via
  `create_training_client_from_state_with_optimizer`).

