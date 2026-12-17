# OPD and GRPO: the loss, and where each config key enters

Math in LaTeX (renders on GitHub and in VS Code preview). Every symbol is traced to the
function that computes it. Written against the `recipes/recover_if` OPD / GRPO pair, whose
configs ship with that recipe.

The one-line version: **OPD and GRPO ship the identical outer loss and differ only in what
fills the per-token advantage $A_t$.** GRPO fills it from a verifier; OPD fills it from a
teacher's log-probs. Everything else — rollouts, datum construction, `forward_backward`,
`optim_step`, checkpoints, validation, metrics — is shared code.

---

## 1. Notation

| symbol | meaning | where it comes from |
|---|---|---|
| $q(\cdot \mid y_{<t};\theta)$ | student policy being trained | training engine |
| $q_{\text{old}}(y_t)$ | sampler's policy at rollout time | `transition.act_logprobs` |
| $p(\cdot \mid c_T, y_{<t})$ | teacher | `compute_logprobs` on the teacher client |
| $q_{\text{ref}}(y_t)$ | student's frozen *starting* policy | a never-trained adapter |
| $y = (y_1 \ldots y_{|y|})$ | one sampled response | `transition.act_tokens` |
| $g$ | the group of responses to one prompt | `responses_per_prompt` |
| $R(y)$ | verifier score of a whole response | `envs/ifeval.py: score_response` |

$q_{\text{old}} \neq q$ because the trainer may have stepped since the sampler produced the
tokens; that is what the importance ratio corrects.

---

## 2. The common outer loss — `"loss"`

$$
r_t(\theta) \;=\; \frac{q(y_t \mid y_{<t};\theta)}{q_{\text{old}}(y_t \mid y_{<t})}
$$

$$
\mathcal{L}(\theta) \;=\; -\,\frac{1}{\sum_y |y|}\sum_{y}\sum_{t}
\underbrace{\mathrm{sg}\!\left[\min\!\big(r_t(\theta),\, c_{\text{hi}}\big)\right]}_{\text{clipped IS weight, no gradient}}
\cdot A_t \cdot \log q(y_t \mid y_{<t};\theta)
$$

with $\mathrm{sg}[\cdot]$ a stop-gradient and $c_{\text{hi}}$ = `clip_high_threshold` = **2.0**.
The discount is 0, so each token's advantage is its own — no bootstrapping.

CISPO's distinguishing property: the ratio enters only as a **weight**, and the gradient flows
through $\log q$ alone. PPO instead puts the ratio inside the differentiated term, so a token
whose ratio leaves the trust region contributes *zero* gradient. CISPO keeps the gradient and
merely caps the weight, which is why it tolerates the sampler/trainer skew a disaggregated
engine pair produces.

**Where the config enters.** The cookbook does not implement this loss. It sends a loss name and,
optionally, two clip thresholds; the service computes the gradient:

- `rl/backends/base.py: build_loss_fn_config` — reads `clip_low_threshold` / `clip_high_threshold`
  and returns e.g. `{"clip_high_threshold": 2.0}`. Returns `None` when **neither** is set, so the
  plumbing is inert by default and the server's own default applies.
- `rl/backends/service.py: submit_forward_backward` — hands the datums, the loss name and that
  config to `forward_backward_async`.
- The thresholds are **absolute ratio bounds**, converted server-side.
  `importance_sampling` ignores them: it is unclipped.

### 2.1 The loss choice and the trainer-sampler mismatch

The shipped configs set `importance_sampling`. Three facts from the config and the loop:

| fact | source | consequence |
|---|---|---|
| `refresh_every: 1` | the OPD config | the sampler is re-snapshotted from the trainer at the top of every step |
| `max_steps_off_policy` **absent** | the OPD config | the synchronous loop runs, not the off-by-K bounded-staleness loop (`run_training_async`, gated on `max_steps_off_policy > 0`) |
| `fb_stream_chunks: 4` | the OPD config | four `submit_forward_backward` sub-batches **accumulate gradients**, then exactly **one** `optim_step` via `finish_train_step` (the on-policy barrier) |

So the student is never an optimizer step behind its sampler. That does **not** make
$r_t = 1$: $q_{\text{old}}$ is the inference engine's log-prob and $q$ the training engine's,
the same weights through different kernels and numerics. The importance weight corrects this
trainer-sampler mismatch, so keep it. Its size is logged: `train/rollout_corr/kl` was
0.0001–0.0003 nats per token on the reported Qwen3.5-9B OPD run, and `_logprob_check` bounds
the step-0 gap at `LOGPROB_CHECK_TOLERANCE = 0.05` nats/token (measured 0.005).

**What is actually guarding the unbounded advantage is `adv_clip`, not the loss.** OPD's
$A_t$ is a raw log-ratio (§4) — one token the teacher finds near-impossible gives an arbitrarily
large negative advantage — and the clip is the only thing bounding it. So the real difference
between a clipped run and the published reference form of OPD is **the advantage clip**, not the
loss name, which is exactly what the `clip_mode=none` cell of the loss ablation isolates.

**When clipping starts to matter more:** `max_steps_off_policy > 0` (the off-by-K loop, where a
group's rollouts can be up to K optimizer steps stale), `refresh_every > 1`, or more than one
`optim_step` per rollout batch. Then $r_t$ also carries policy staleness, not just the engine
mismatch, and a clipped loss (`ppo`, `cispo`) bounds it. The CISPO argument from MiniMax-M1 (keep
the gradient on high-entropy fork tokens, cap only the weight) is about that multi-epoch off-policy
long-CoT setting.

**The datum.** `rl/backends/base.py: rl_datum_fields` builds, per transition:

```
tokens  = obs_tokens + act_tokens
input   = tokens[:-1]
target  = tokens[1:]
weights, logprobs, advantages:  0 over the (obs_n - 1) prompt positions, active over the response
```

so a scalar `transition.advantage` is broadcast over the response and a **list** is used per
token. That one polymorphism is the entire seam between GRPO and OPD.

---

## 3. GRPO's advantage — `"advantage_mode": "grouped"`

`rl/advantages.py: compute_grouped_advantages(groups)`

$$
A_t \;=\; \frac{R(y) - \operatorname{mean}_{y' \in g} R(y')}{\operatorname{std}_{y' \in g} R(y') + \epsilon}
\qquad \text{identical for every } t \in y
$$

$\epsilon$ = `_ADV_EPS`. Two consequences worth stating because they drive the difference between
the two arms:

1. **One scalar per episode.** 2048 response tokens share one number, so the signal is sparse —
   which is why GRPO is slower off the mark than OPD.
2. **A group whose responses all score the same gets $A_t = 0$.** On IFEval-strict, where
   $R \in \{0,1\}$, a prompt the student always passes or always fails contributes **no
   gradient at all**. The usable fraction of a batch is the fraction of prompts with mixed
   outcomes.

By construction this has unit RMS over the episodes of any group with reward variance. That is
the reference scale `distill_adv_norm="rms"` targets (§5).

---

## 4. OPD's advantage — `"distill_method": "opd"`

Reverse KL is an expectation over the student's *own* samples:

$$
\mathrm{KL}(q \,\|\, p) \;=\; \mathbb{E}_{y \sim q}\big[\log q(y) - \log p(y)\big]
$$

so at the single sampled token, $\log q(y_t) - \log p(y_t)$ is an unbiased (noisy) estimate of
that position's contribution. Using its negative as the advantage turns distillation into
ordinary policy-gradient RL:

$$
\boxed{\;A_t \;=\; \frac{1}{T}\log p(y_t \mid c_T, y_{<t}) \;-\; \log q_{\text{old}}(y_t \mid y_{<t})\;}
$$

`distill/losses.py: reverse_kl_advantages`, $T$ = `teacher_temperature`.

Substituted into §2, the gradient is $-\sum_t A_t \nabla_\theta \log q(y_t)$: push up tokens the
teacher likes more than the student, down those it likes less. **Every token carries its own
number**, which is the whole efficiency argument for OPD over GRPO — ~2048 signals per response
instead of 1.

Three implementation facts that are easy to get wrong:

- **Unscored positions get $A_t = 0$, not a teacher log-prob of 0.** A missing score means "no
  gradient"; $\log p = 0$ would mean "the teacher is certain", the opposite.
- **Both log-probs must come from comparable engines.** $\log q_{\text{old}}$ is the sampler's;
  $\log p$ is `compute_logprobs`. Subtracting across engines adds a constant offset to *every*
  advantage — see §7.
- **$T = 1$ with a teacher equal to the student gives $A_t \equiv 0$.** See §6.

### 4.1 Teacher temperature, and why $T > 0$ is enforced

`--teacher_temperature T` changes the *target*: the student is trained toward
$p_T(v) \propto p(v)^{1/T}$. Only $p$ is tempered because only $p$ is the target.
$\log q(y_t)$ is the log-prob of the sampled token under the distribution that generated it
(the sampler at `--temperature`); the reverse KL is an expectation over those samples, so it
must use their real log-probs.

$$
\log p_T(y_t) \;=\; \frac{1}{T}\log p(y_t) \;-\; \log Z_t,
\qquad Z_t = \sum_v p(v \mid y_{<t})^{1/T}.
$$

`compute_logprobs` returns only the sampled token's $\log p(y_t)$, so $\log Z_t$ is dropped.
The expected gradient is unchanged, because $\log Z_t$ does not depend on which token was
sampled and acts as a baseline:

$$
\mathbb{E}_{y \sim q}\!\left[\log Z_t \cdot \nabla_\theta \log q(y_t)\right]
= \log Z_t \cdot \nabla_\theta \!\sum_v q(v) = \log Z_t \cdot \nabla_\theta 1 = 0 .
$$

So $A_t = \frac{1}{T}\log p(y_t) - \log q(y_t)$ trains toward the tempered teacher in
expectation; only the variance changes. `distill/reverse_kl` is offset by the dropped
normalizer when $T \neq 1$, so its *trend* is meaningful and its *level* is not.

The guard:

```python
if teacher_temperature <= 0:
    raise ValueError(f"teacher_temperature must be > 0 (got {teacher_temperature})")
```

- $T = 0$ → division by zero at `inv_t = 1.0 / teacher_temperature`.
- $T < 0$ → flips the sign of the teacher term, i.e. trains *away* from the teacher.
- $T \to 0^+$ → $p_T$ becomes the argmax one-hot, so every non-argmax sampled token has
  $\log p_T = -\infty$ and almost every advantage is $-\infty$. Degenerate, which is why the
  bound is open rather than $T \geq 0$.

---

## 5. The stages between the teacher and the loss

`distill/advantages.py: DistillAdvantageFn.__call__`, in execution order. All are **off** in
this recipe.

**1 — skip truncated** (`--distill_skip_truncated`, `_skip`). A sample the sampler cut at the
token budget, or whose reasoning block opened and never closed, is not sent to the teacher at
all; its advantage is the task term alone. Imitating a teacher that never concludes otherwise
rewards "keep thinking". *This is the knob that matters for any thinking-on arm: the 64K gate
measurements put non-termination at 18–38% for the 9B.*

**2 — pre-clip** (`clip_mode ∈ {pre, both}`, $\kappa$ = `adv_clip` = 5.0):
$A_t \leftarrow \operatorname{clip}(A_t, -\kappa, +\kappa)$. A token the teacher finds
near-impossible gives an unbounded negative advantage.

**3 — reference-KL brake** (`ref_kl_coef` $=\beta$, `reference_kl_penalty`):

$$
\text{pen}_t = \beta\big(\log q_{\text{old}}(y_t) - \log q_{\text{ref}}(y_t)\big),
\qquad A_t \leftarrow A_t - \text{pen}_t
$$

the advantage-side form of a $+\beta\,\mathrm{KL}(q \,\|\, q_{\text{ref}})$ term against the
student's own starting policy. Positive where the student has drifted above the reference, so
that token is pulled back. The standard brake on length inflation and repetition.

**4 — post-clip** (`clip_mode ∈ {post, both}`) — re-clip so the sum stays bounded after step 3.

> **Identity worth knowing:** with $\beta = 0$, steps 3–4 collapse and `pre`, `post`, `both`
> are all just "clip once". Only `none` differs. The `clip_mode` knob is meaningful **only**
> when $\beta > 0$ — which is exactly why the running loss ablation pairs `clip_mode` with
> `ref_kl_coef`.

**5 — reasoning mask** (`answer_marker`) — zero $A_t$ before the answer marker.
**6 — stop-token mask** (`--distill_mask_stop_tokens`) — zero $A_t$ on the student's
termination tokens, because a sampled-token reverse KL punishes stopping whenever the teacher
would have used a *different* ender.

**7 — per-group RMS norm** (`--distill_adv_norm rms`, `distill_rms_scale`):

$$
\text{rms} = \sqrt{\frac{1}{N_{\text{active}}}\sum_{i,t} A_{i,t}^2}, \qquad
A_t \leftarrow A_t / \text{rms}
$$

over the tokens that actually carry a distillation signal. Target 1 because that is GRPO's
scale by construction (§3), so the two terms of the mix below are comparable.

**8 — task mix** (`mix_task_advantage` / `task_lambda`):

$$
A_t \leftarrow A_t + \alpha\,A_t^{\text{task}}
\qquad\text{or}\qquad
A_t \leftarrow (1-\lambda) A_t + \lambda A_t^{\text{task}}
$$

`alpha_task` = 0 in the OPD arm, so it is **pure** distillation with no task reward.

> **"Does OPD use GRPO's advantage?" — the function is called; the number is thrown away.**
> This is the single most confusing thing in the file, so here is the whole trace:
>
> ```python
> flat = compute_grouped_advantages(groups)                    # advantages.py:195
> #   -> sets t.advantage = (R - mu_g)/(sigma_g + eps) on every transition
> task_advantage = {id(t): float(t.advantage) for t in flat}   # advantages.py:196  (captured)
> ...
> t.advantage = self._mix(distill[id(t)][0], a_task, self.alpha_task)   # advantages.py:299
> #   -> losses.py:162   if alpha == 0.0: return [float(a) for a in distill_advantages]
> ```
>
> At `alpha_task: 0.0` the grouped scalar is **overwritten** before it ever reaches a datum. Its
> only surviving contribution is the flat transition ordering `flat` gives the loop. So the OPD arm's
> advantage is **not** mean-centered, **not** std-divided, and **not** RMS-normalized
> (`distill_adv_norm` is absent → `none`): it is the raw reverse-KL log-ratio, clipped once at
> ±5.0, and nothing else. The `--advantage_mode grouped` hard-fail at `train.py:308` is a
> plumbing requirement, not a statistical one.
>
> The mean/std only reaches the loss when `alpha_task > 0` or `task_lambda` is set — which is
> also the only regime where `distill_adv_norm: rms` has a job, since its whole purpose is to put
> the distill term on the task term's unit-RMS scale so $\alpha$ / $\lambda$ means what it says.

---

## 6. Why pure distillation has any signal at all

`--teacher base` is an ARN-less client on the student's **own frozen base model**, served from
the student's own session — no teacher session, no second model, no extra engine.

With `--teacher base`, $T = 1$, and `alpha_task = 0`, the teacher is normally the student's own
model on the same prompt, so $A_t \equiv 0$ and the run learns nothing.
`distill/train.py` detects this (`untempered_self_opd`) and warns.

This recipe escapes it for exactly one reason: **`--init_from_checkpoint` makes the student ≠ the base.**
The student starts from the domain-SFT adapter; the teacher is the untouched base. The code
names this case explicitly:

```python
if untempered_self_opd and args.teacher == "base" and cfg(args, "init_from_checkpoint"):
    logger.info("OPD with --teacher base and --init_from_checkpoint: the student starts "
                "from the checkpoint and is distilled back toward the untouched base "
                "model (recovery distillation).")
```

So $T = 1.0$ is correct and load-bearing here, and `teacher_temperature` is **not** a knob to
tune for this recipe — the signal comes from the checkpoint, not from tempering. Run the OPD arm without
`--init_from_checkpoint` and you get a null result plus that warning.

---

## 7. `_logprob_check` and `_engine_check`

**"Engine" is not in the API, and that is the right design.** The Training Session surface is
method-shaped, not engine-shaped: `forward_backward`, `optim_step`, `sample`, `compute_logprobs`,
`save_state`, `load_state`. You never name an engine, never see a port, never choose which process
serves a call. The split is the service's: `forward_backward` / `optim_step` are routed to a
**training** engine, `sample` / `compute_logprobs` to an **inference** engine, and the two can be
different processes on different hosts.

`teacher.engine` is therefore a **cookbook-internal label, not an API concept**. It records which
*method* a teacher scores with — `forward` (training engine) versus `compute_logprobs` (inference
engine) — because those two give numerically different log-probs on identical tokens, and OPD
subtracts one kind of log-prob from another. The abstraction leaks exactly once, here, and
`_engine_check` exists to measure how much.

$A_t$ subtracts a **sampler** log-prob from a **`compute_logprobs`** log-prob. If those are not
on the same scale, a constant offset is added to every advantage in the run. Two checks guard it,
both one-shot on the first advantage call:

**`_logprob_check`** (always, `logprob_check_samples: 8`) re-scores 8 sampled transitions with
the student's *own* sampler via `compute_logprobs` and compares against the sampled log-probs on
the same weights, same engine. Warns above `LOGPROB_CHECK_TOLERANCE = 0.05` nats/token, with the
remedy: sample at `--temperature 1.0` with `--top_p`/`--top_k` unset, so the sampled log-probs
are unprocessed. The OPD arm runs `temperature: 1.0`, `top_p: null`, `top_k: null` — correct.

**`_engine_check`** runs **only** when `getattr(self.teacher, "engine", None) == "training"`
(advantages.py:451), which is true for exactly one teacher: `ForwardTeacher`
(`--teacher forward`, `engine = "training"`). That teacher scores with a no-grad `forward` on a
**never-trained** LoRA adapter — zero delta, so it reproduces the base model exactly — on the
training engine. The check measures the *cross-engine* gap: training-engine forward versus
sampler, on identical tokens.

**For the OPD/GRPO recipe neither of the above applies to `_engine_check`:** `teacher: base` builds
a plain `Teacher` with no `engine` attribute, so it never fires. And its docstring premise ("at
step 0 the student is the base model") is false here anyway — at step 0 the student is the
domain-SFT adapter, which is the entire point. `_logprob_check` is the check that runs, and the
metric to read is `distill/logprob_check_abs_diff`.

---

## 8. Pseudocode, end to end

```
# ---- rl/loops.py : one training step --------------------------------------
groups = await collect_rollouts(...)      # responses_per_prompt per prompt
                                          # each transition carries act_tokens + act_logprobs (= log q_old)

if advantage_fn is None:                  # ===== GRPO arm =====
    flat = compute_grouped_advantages(groups)        # rl/advantages.py
    # t.advantage = scalar (R - mean_g)/(std_g + eps), broadcast over tokens
else:                                     # ===== OPD arm =====
    flat = await advantage_fn(groups, step=step, sampling_client=sampler)
    # -> DistillAdvantageFn.__call__, below

datums = [make_datum(**rl_datum_fields(t)) for t in flat]   # backends/base.py
await backend.train_step(datums, loss_name=args.loss, ...)  # backends/service.py
#   -> forward_backward_async(datums, "importance_sampling",
#                             build_loss_fn_config(args),   # None: no clip thresholds set
#                             temperature=1.0)
#   -> optim_step_async(adam(lr=1e-5, b1=0.9, b2=0.95, eps=1e-8))
```

```
# ---- distill/advantages.py : DistillAdvantageFn.__call__ ------------------
await teacher.update(step, sampling_client)        # no-op for `base`; re-binds for `lagged`
flat           = compute_grouped_advantages(groups)       # ordering (+ A_task if alpha>0)
task_advantage = {id(t): t.advantage for t in flat}

if first_call:
    await _logprob_check(flat, sampling_client)    # sampler vs compute_logprobs, 8 samples
                                                   # -> _engine_check only if teacher.engine == "training"

jobs = []                                          # which transitions get teacher-scored
for group in groups:
  for episode in group:
    queries = context.queries(episode, group)      # OPD: SameContext -> the student's own prompt
    for i, t in enumerate(episode):
        if skip_truncated and _skip(t):      distill[t] = zeros; continue
        if queries is None or i >= len(queries): distill[t] = zeros; continue
        if len(queries[i].tokens) > max_seq_len: distill[t] = zeros; continue
        jobs.append((t, queries[i]))

scores = await gather(teacher.score(q.tokens, q.n_tail) for _, q in jobs)   # ONE prefill per sequence
                                                                            # -> log p(y_t) per token

for (t, _), teacher_lp in zip(jobs, scores):
    if teacher_lp is None: distill[t] = zeros; continue                      # failed request: no gradient
    A = reverse_kl_advantages(t.act_logprobs, teacher_lp,                    # distill/losses.py
                              clip=adv_clip if clip_mode in ("pre","both") else None,
                              teacher_temperature=T)                         # A_t = log p/T - log q_old
    if ref_lp is not None:                                                   # ref_kl_coef > 0
        A = [a - p for a, p in zip(A, reference_kl_penalty(t.act_logprobs, ref_lp, beta))]
    if clip_mode in ("post","both"):
        A = [clip(a, -adv_clip, adv_clip) for a in A]
    if answer_marker: A, start = _mask_reasoning(A, t.act_tokens)
    if stop_token_ids: A, _    = mask_stop_tokens(A, t.act_tokens, stop_token_ids)
    distill[t] = (A, n_active)

for group in groups:                                # per group, so streamed == batched
    if adv_norm == "rms":
        _, scale = distill_rms_scale(values, active)
        A *= scale                                  # unit per-token RMS, GRPO's scale

for t in flat:
    t.advantage = mix_task_advantage(distill[t][0], task_advantage[t], alpha_task)
    # alpha_task = 0 in the OPD arm  ->  t.advantage is the per-token LIST, unchanged
return flat
```

The structural difference in one sentence: **GRPO sets `t.advantage` to a float, OPD sets it to a
list of floats, and `rl_datum_fields` accepts either.**
