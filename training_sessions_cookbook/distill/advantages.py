"""The teacher-scoring stage that replaces GRPO advantages in the RL loop.

:class:`DistillAdvantageFn` plugs into the RL loop's ``advantage_fn`` seam
(``rl/loops.py``). For each completed group of rollouts it:

1. builds the teacher's view of every transition (:mod:`.context`);
2. scores all of them concurrently under the teacher (:mod:`.teacher`);
3. writes the per-token advantage ``A_t = log p_teacher - log q_student``
   (optionally clipped, optionally plus ``alpha * A_task``) onto each
   transition (:mod:`.losses`).

Optional stages between scoring and the task mix, in order: skip truncated
samples (``skip_truncated``: no distillation signal, task advantage only),
mask the reasoning (``answer_marker``), and normalize the distillation term per
group (``adv_norm="rms"``, :func:`.losses.distill_rms_scale`).

Rollouts, datum building, ``forward_backward(importance_sampling)``,
checkpoints, validation and metrics are the RL loop's, unchanged.
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any, Optional

from training_sessions_cookbook.rl.advantages import compute_grouped_advantages
from training_sessions_cookbook.service.session_watchdog import SessionDeadError

from .context import TeacherContext
from .losses import (DistillStats, distill_rms_scale, mask_stop_tokens, mix_task_advantage,
                     reference_kl_penalty, reverse_kl_advantages)
from .teacher import Teacher

logger = logging.getLogger(__name__)

#: Mean |sampler logprob - compute_logprobs| above which the step-0 check warns.
LOGPROB_CHECK_TOLERANCE = 0.05


#: ``adv_norm`` choices: ``none`` (off) or ``rms`` (see :func:`.losses.distill_rms_scale`).
ADV_NORMS = ("none", "rms")
# Clipping sequence, as an ablation knob:
#   none - no clipping anywhere (the published reference form of OPD: the advantage
#          is the negative reverse KL and nothing else)
#   pre  - clip the reverse-KL advantage only, before any reference-KL subtraction
#   post - subtract the reference KL first, then clip once
#   both - clip, subtract, re-clip (the original behaviour)
CLIP_MODES = ("none", "pre", "post", "both")


def answer_start(tokens, marker) -> Optional[int]:
    """Index just past the last occurrence of ``marker`` in ``tokens``, or ``None``."""
    marker = list(marker)
    m = len(marker)
    if not m:
        return None
    first = marker[0]
    for i in range(len(tokens) - m, -1, -1):
        if tokens[i] == first and list(tokens[i:i + m]) == marker:
            return i + m
    return None


def reasoning_unclosed(tokens, open_marker, close_marker) -> bool:
    """True when the last ``open_marker`` in ``tokens`` has no ``close_marker`` after it.

    ``tokens`` is the whole sequence (prompt + response): Qwen-style templates
    open ``<think>`` in the generation prompt, so the response alone shows only
    the close. A sequence that never opened a reasoning block is not unclosed.
    """
    opened = answer_start(tokens, open_marker)
    if opened is None:
        return False
    closed = answer_start(tokens, close_marker)
    return closed is None or closed < opened


class DistillAdvantageFn:
    """``advantage_fn`` for on-policy distillation (OPD / OPSD / SDPO).

    Args:
        teacher: Scores token sequences (see :func:`.teacher.make_teacher`).
        context: Builds the teacher's prompt for each episode.
        adv_clip: Bound on ``|A_t|`` (``None`` = unclipped).
        teacher_temperature: Temper the teacher by scaling its log-probs by
            ``1/T`` (see :mod:`.losses`); ``1`` = the teacher as served.
        max_seq_len: Skip teacher scoring for queries longer than this many
            tokens; they are left unscored (``distill/num_skipped_long``).
        task_lambda: When set, the SDPO paper's mix
            ``lambda * A_task + (1 - lambda) * A_distill`` (Eq. 3; the paper
            uses 0.9) instead of ``A_distill + alpha_task * A_task``.
        alpha_task: Weight of the GRPO task-reward advantage mixed into every
            token's advantage (``0`` = pure distillation).
        logprob_check_samples: On the first call, re-score this many student
            transitions with the student's own sampler via ``compute_logprobs``
            and compare against the sampled log-probs (``0`` disables). The
            advantage subtracts a sampler log-prob from a ``compute_logprobs``
            one, so the two must be on the same scale; see the recipe README.
        answer_marker: When set, distil only the answer: the distillation
            advantage is zeroed on every token up to and including the last
            occurrence of these token ids (e.g. gpt-oss's
            ``<|channel|>final<|message|>``), and on the whole response if the
            marker is absent (e.g. truncated in the reasoning). The task
            advantage still applies to every token.
        skip_truncated: Give no distillation signal to a transition the
            sampler cut at the token budget (``info["truncated"]``, see
            :func:`rl.rollouts.sample_finish`) or, when ``reasoning_markers``
            is set, whose reasoning block was opened and never closed. Such
            transitions are not sent to the teacher; their advantage is the
            task term alone (``alpha_task * A_task`` /
            ``task_lambda * A_task``). Imitating a teacher that does not
            conclude within the budget otherwise rewards "keep thinking".
        reasoning_markers: ``(open, close)`` token ids of the reasoning block
            for ``skip_truncated`` (Qwen: ``<think>`` / ``</think>``; gpt-oss:
            ``<|channel|>analysis<|message|>`` / ``<|end|>``); ``None`` = only
            the sampler's truncation flag is used.
        adv_norm: ``"none"`` or ``"rms"``: rescale each group's distillation
            advantages to unit per-token RMS over the tokens that carry one,
            before the task mix (:func:`.losses.distill_rms_scale`).
        think_end_marker: Token ids that end the reasoning (the answer
            marker); when set, the mean raw distillation advantage at its last
            occurrence is logged (``distill/adv_at_think_end``). Diagnostic only.
    """

    def __init__(self, *, teacher: Teacher, context: TeacherContext,
                 adv_clip: Optional[float] = None, alpha_task: float = 0.0,
                 teacher_temperature: float = 1.0,
                 logprob_check_samples: int = 8,
                 task_lambda: Optional[float] = None,
                 max_seq_len: Optional[int] = None,
                 answer_marker: Optional[list[int]] = None,
                 skip_truncated: bool = False,
                 reasoning_markers: Optional[tuple] = None,
                 adv_norm: str = "none",
                 stop_token_ids: Optional[Any] = None,
                 reference: Optional[Teacher] = None,
                 ref_kl_coef: float = 0.0,
                 clip_mode: str = "both",
                 token_dump_dir: Optional[str] = None,
                 token_dump_sequences: int = 0,
                 think_end_marker: Optional[list[int]] = None) -> None:
        if task_lambda is not None and not 0.0 <= task_lambda <= 1.0:
            raise ValueError(f"task_lambda must be in [0, 1] (got {task_lambda})")
        if adv_norm not in ADV_NORMS:
            raise ValueError(f"adv_norm must be one of {ADV_NORMS} (got {adv_norm!r})")
        if clip_mode not in CLIP_MODES:
            raise ValueError(f"clip_mode must be one of {CLIP_MODES} (got {clip_mode!r})")
        self.teacher = teacher
        self.context = context
        self.adv_clip = adv_clip
        self.clip_mode = clip_mode
        # Per-token dump. Everything else this class emits is reduced to one scalar per step, so
        # the reverse-KL DISTRIBUTION and where in a sequence the advantage concentrates are
        # unrecoverable after a run. Capped per step because 32x8 sequences x up to 64K tokens is
        # far too much to keep for 100 steps; 1-2 sequences gives distributions and positional
        # structure at negligible cost.
        self.token_dump_dir = token_dump_dir
        self.token_dump_sequences = int(token_dump_sequences)
        self._dumped_this_step = 0
        self.alpha_task = float(alpha_task)
        self.teacher_temperature = float(teacher_temperature)
        self.task_lambda = task_lambda
        self.max_seq_len = max_seq_len
        self.answer_marker = list(answer_marker) if answer_marker else None
        self.skip_truncated = bool(skip_truncated)
        self.reasoning_markers = (
            (list(reasoning_markers[0]), list(reasoning_markers[1]))
            if reasoning_markers else None)
        self.adv_norm = adv_norm
        self.stop_token_ids = frozenset(stop_token_ids) if stop_token_ids else frozenset()
        self.reference = reference
        self.ref_kl_coef = float(ref_kl_coef)
        if self.ref_kl_coef and self.reference is None:
            raise ValueError("ref_kl_coef requires a reference teacher")
        self.think_end_marker = list(think_end_marker) if think_end_marker else None
        self._masked_stop = 0
        self._ref_penalties: list[float] = []
        self._masked_tokens = 0
        self._no_answer = 0
        self._skipped_long = 0
        self._max_seen_len = 0
        self._reset_balance_stats()
        self.logprob_check_samples = int(logprob_check_samples)
        self._stats = DistillStats()
        self._check_metrics: dict = {}
        self._checked = False

    async def __call__(self, groups, *, step: int, sampling_client: Any = None):
        self._dumped_this_step = 0
        self._step = step
        await self.teacher.update(step, sampling_client)
        # GRPO's grouped advantages give the flat transition order the loop
        # expects and, when alpha_task > 0, the per-episode task advantage.
        flat = compute_grouped_advantages(groups)
        task_advantage = {id(t): float(t.advantage) for t in flat}

        if not self._checked:
            self._checked = True
            await self._logprob_check(flat, sampling_client)

        # id(transition) -> (per-token distillation advantage, number of
        # tokens carrying one); unscored / skipped transitions get zeros.
        distill: dict = {}
        jobs = []
        for group in groups:
            for episode in group:
                queries = self.context.queries(episode, group)
                for i, t in enumerate(episode):
                    self._seen += 1
                    zeros = ([0.0] * len(t.act_tokens), 0)
                    if self.skip_truncated and self._skip(t):
                        distill[id(t)] = zeros
                        continue
                    if queries is None or i >= len(queries):
                        self._stats.add_unscored_sequence(len(t.act_tokens))
                        distill[id(t)] = zeros
                        continue
                    q = queries[i]
                    self._max_seen_len = max(self._max_seen_len, len(q.tokens))
                    if self.max_seq_len is not None and len(q.tokens) > self.max_seq_len:
                        self._skipped_long += 1
                        self._stats.add_unscored_sequence(len(t.act_tokens))
                        distill[id(t)] = zeros
                        continue
                    jobs.append((t, q))

        if hasattr(self.teacher, "score_batch"):
            scores = await self._score_batch([q for _, q in jobs])
        else:
            scores = await asyncio.gather(*(self._score(q) for _, q in jobs))
        # The reference is the student's own frozen starting policy, scored on the *same*
        # queries, so it is only meaningful when the teacher context is the student's own
        # (OPD). A privileged context (SDPO) would make the two incomparable.
        ref_scores: list = [None] * len(jobs)
        if self.ref_kl_coef and self.reference is not None:
            ref_scores = await asyncio.gather(*(self._score_reference(q) for _, q in jobs))
        for (t, _), teacher_lp, ref_lp in zip(jobs, scores, ref_scores):
            if teacher_lp is None:
                self._stats.add_unscored_sequence(len(t.act_tokens))
                distill[id(t)] = ([0.0] * len(t.act_tokens), 0)
                continue
            # clip_mode makes the clipping SEQUENCE an experimental variable rather than a fixed
            # order. The published reference form of on-policy distillation has neither the clip
            # nor the reference-KL term: it sets the advantage to the negative reverse KL and
            # stops there. Both are additions of ours, so they belong in an ablation rather than
            # in a silent default - `clip_mode: none` with `ref_kl_coef: 0.0` reproduces the
            # reference form exactly.
            pre_clip = self.adv_clip if self.clip_mode in ("pre", "both") else None
            raw = reverse_kl_advantages(t.act_logprobs, teacher_lp, clip=pre_clip,
                                        teacher_temperature=self.teacher_temperature)
            self._boundary_diagnostics(t, raw)
            scored = [lp is not None and math.isfinite(lp) and math.isfinite(s)
                      for s, lp in zip(t.act_logprobs, teacher_lp)]
            raw_unclipped = list(raw)
            penalty = None
            if ref_lp is not None:
                penalty = reference_kl_penalty(t.act_logprobs, ref_lp, self.ref_kl_coef)
                self._ref_penalties.extend(p for p in penalty if p)
                raw = [a - p for a, p in zip(raw, penalty)]
            # The post-clip keeps the SUM inside the same bound after the penalty is subtracted.
            # With clip_mode=pre it is skipped, so a strong penalty can carry the advantage past
            # +/-adv_clip; that is the point of having the knob.
            if self.adv_clip is not None and self.clip_mode in ("post", "both"):
                raw = [max(-self.adv_clip, min(self.adv_clip, a)) for a in raw]
            start = 0
            if self.answer_marker is not None:
                raw, start = self._mask_reasoning(raw, t.act_tokens)
            active = sum(scored[start:])
            if self.stop_token_ids:
                raw, n_stop = mask_stop_tokens(raw, t.act_tokens, self.stop_token_ids)
                self._masked_stop += n_stop
                # Only the stop tokens that were still carrying signal leave the active count.
                active -= sum(1 for j in range(start, len(raw))
                              if t.act_tokens[j] in self.stop_token_ids and scored[j])
            distill[id(t)] = (raw, max(active, 0))
            self._dump_tokens(t, teacher_lp, raw_unclipped, raw, penalty, scored, start)
            self._stats.add_sequence(t.act_logprobs, teacher_lp, clip=self.adv_clip,
                                     teacher_temperature=self.teacher_temperature)

        # Per group (see distill_rms_scale): scales, then the optional norm.
        for group in groups:
            members = [t for episode in group for t in episode]
            values = [distill[id(t)][0] for t in members]
            active = sum(distill[id(t)][1] for t in members)
            sumsq = sum(a * a for seq in values for a in seq)
            self._distill_sumsq += sumsq
            self._distill_active += active
            self._loss_tokens += sum(len(t.act_tokens) for t in members)
            scale = 1.0
            if self.adv_norm == "rms" and active:
                _, scale = distill_rms_scale(values, active)
                self._norm_scales.append(scale)
                for t in members:
                    distill[id(t)] = ([a * scale for a in distill[id(t)][0]], distill[id(t)][1])
            self._distill_sumsq_normed += sumsq * scale * scale
        for t in flat:
            a_task = task_advantage[id(t)]
            self._task_sumsq += len(t.act_tokens) * a_task * a_task
            t.advantage = self._mix(distill[id(t)][0], a_task, self.alpha_task)
        return flat

    def _skip(self, t) -> bool:
        """``skip_truncated``: whether ``t`` gets no distillation signal (counted)."""
        if (t.info or {}).get("truncated"):
            self._skipped_truncated += 1
            return True
        if self.reasoning_markers is not None and reasoning_unclosed(
                list(t.obs_tokens) + list(t.act_tokens), *self.reasoning_markers):
            self._skipped_unclosed += 1
            return True
        return False

    def _dump_tokens(self, t, teacher_lp, adv_pre, adv_final, penalty, scored, start) -> None:
        """Append one JSONL record per dumped sequence: the aligned per-token arrays.

        Written because every other distillation metric is a per-step scalar, so after a run the
        reverse-KL distribution (beyond p50/p95) and the POSITION of large advantages cannot be
        recovered. ``adv_pre`` is before the reference-KL subtraction and any post-clip,
        ``adv_final`` is what the loss actually sees - keeping both is the only way to see what
        the clip and the penalty each did.

        Best-effort: a dump failure must never take down a training step, so every error is
        swallowed. Capped by ``token_dump_sequences`` per step.
        """
        if not self.token_dump_dir or self._dumped_this_step >= self.token_dump_sequences:
            return
        try:
            import json
            import os
            os.makedirs(self.token_dump_dir, exist_ok=True)
            n = len(t.act_tokens)
            rec = {
                "step": getattr(self, "_step", None),
                "seq_index": self._dumped_this_step,
                "clip_mode": self.clip_mode,
                "adv_clip": self.adv_clip,
                "ref_kl_coef": self.ref_kl_coef,
                "teacher_temperature": self.teacher_temperature,
                "reasoning_mask_start": start,
                "n_prompt_tokens": len(getattr(t, "obs_tokens", []) or []),
                "n_response_tokens": n,
                "reward": float(getattr(t, "reward", float("nan"))),
                "done": bool(getattr(t, "done", False)),
                "tokens": list(t.act_tokens),
                "student_logprob": [None if s is None else float(s) for s in t.act_logprobs],
                "teacher_logprob": [None if x is None else float(x) for x in teacher_lp],
                "adv_pre_penalty": [float(x) for x in adv_pre],
                "adv_final": [float(x) for x in adv_final],
                "ref_penalty": None if penalty is None else [float(x) for x in penalty],
                "scored": [bool(x) for x in scored],
            }
            path = os.path.join(self.token_dump_dir, f"tokens_step{rec['step']:05d}.jsonl")
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            self._dumped_this_step += 1
        except Exception:
            pass

    def _boundary_diagnostics(self, t, raw) -> None:
        """Accumulate the raw advantage at the end of reasoning and at the stop token.

        A teacher that rarely concludes within the budget scores ``</think>``
        and the final stop token below the student: negative values here are
        the length bias, measured directly.
        """
        if self.think_end_marker is not None:
            end = answer_start(t.act_tokens, self.think_end_marker)
            if end is not None:
                self._think_end.append(raw[end - len(self.think_end_marker)])
        info = t.info or {}
        # The last token is the stop token only when the sampler stopped on one.
        if raw and info.get("stop_reason") is not None and not info.get("truncated"):
            self._eos.append(raw[-1])

    def _mask_reasoning(self, distill, act_tokens):
        """``(masked advantages, index of the first unmasked token)``."""
        start = answer_start(act_tokens, self.answer_marker)
        if start is None:
            self._no_answer += 1
            start = len(distill)
        self._masked_tokens += start
        return [0.0] * start + list(distill[start:]), start

    def _mix(self, distill, task_advantage, alpha):
        if self.task_lambda is None:
            return mix_task_advantage(distill, task_advantage, alpha)
        lam = self.task_lambda
        return [(1.0 - lam) * a + lam * float(task_advantage) for a in distill]

    async def _score_batch(self, queries):
        """Batched scoring (training-engine teachers); a failed batch leaves all unscored."""
        if not queries:
            return []
        try:
            return await self.teacher.score_batch([(q.tokens, q.n_tail) for q in queries])
        except SessionDeadError:
            raise
        except Exception as exc:
            logger.warning("teacher batch scoring failed (%d sequences): %r", len(queries), exc)
            return [None] * len(queries)

    async def _score(self, query):
        """Teacher log-probs for ``query``, or ``None`` if the request failed.

        Best-effort like rollouts: one failed request leaves its sequence
        unscored instead of failing the step. A dead session still raises.
        """
        try:
            return await self.teacher.score(query.tokens, query.n_tail)
        except SessionDeadError:
            raise
        except Exception as exc:
            logger.warning("teacher scoring failed (%d tokens): %r", len(query.tokens), exc)
            return None

    async def _score_reference(self, query):
        """Reference (frozen student base) log-probs for ``query``, or ``None`` on failure."""
        try:
            return await self.reference.score(query.tokens, query.n_tail)
        except SessionDeadError:
            raise
        except Exception as exc:
            logger.warning("reference scoring failed (%d tokens): %r", len(query.tokens), exc)
            return None

    async def _logprob_check(self, transitions, sampling_client) -> None:
        """Compare sampler log-probs with ``compute_logprobs`` on the same weights."""
        n = min(self.logprob_check_samples, len(transitions))
        if n <= 0 or sampling_client is None:
            return
        probe = Teacher(sampling_client, name="logprob-check")
        sample = transitions[:n]
        try:
            rescored = await asyncio.gather(*(
                probe.score(list(t.obs_tokens) + list(t.act_tokens), len(t.act_tokens))
                for t in sample
            ))
        except SessionDeadError:
            raise
        except Exception as exc:  # a diagnostic; never fail the run over it
            logger.warning("logprob check skipped: %r", exc)
            return
        diffs = [abs(float(s) - float(r))
                 for t, lp in zip(sample, rescored)
                 for s, r in zip(t.act_logprobs, lp)
                 if r is not None and math.isfinite(r) and math.isfinite(s)]
        if not diffs:
            return
        mean_diff = sum(diffs) / len(diffs)
        self._check_metrics = {"distill/logprob_check_abs_diff": mean_diff}
        if getattr(self.teacher, "engine", None) == "training":
            await self._engine_check(sample)
        if mean_diff > LOGPROB_CHECK_TOLERANCE:
            logger.warning(
                "logprob check: sampler log-probs and compute_logprobs differ by "
                "%.4f nats/token on the same weights (tolerance %.2f). The "
                "distillation advantage subtracts one from the other, so this "
                "offset biases every token. Sample at --temperature 1.0 with "
                "--top_p/--top_k unset so sampled log-probs are unprocessed.",
                mean_diff, LOGPROB_CHECK_TOLERANCE)
        else:
            logger.info("logprob check: sampler vs compute_logprobs agree "
                        "(mean |diff| %.4f nats/token over %d tokens)", mean_diff, len(diffs))

    async def _engine_check(self, sample) -> None:
        """Training-engine teacher vs sampler log-probs on the same tokens.

        At step 0 the student is the base model, so a base-model teacher scoring
        the student's own sequence should reproduce the sampled log-probs; the
        remaining gap is the cross-engine offset added to every advantage.
        """
        try:
            rescored = await self.teacher.score_batch(
                [(list(t.obs_tokens) + list(t.act_tokens), len(t.act_tokens)) for t in sample])
        except SessionDeadError:
            raise
        except Exception as exc:
            logger.warning("teacher engine check skipped: %r", exc)
            return
        diffs = [abs(float(s) - float(r))
                 for t, lp in zip(sample, rescored) for s, r in zip(t.act_logprobs, lp)
                 if r is not None and math.isfinite(r) and math.isfinite(s)]
        if diffs:
            gap = sum(diffs) / len(diffs)
            self._check_metrics["distill/teacher_engine_abs_diff"] = gap
            logger.info("teacher engine check: training forward vs sampler mean |diff| "
                        "%.4f nats/token over %d tokens", gap, len(diffs))

    def _reset_balance_stats(self) -> None:
        self._seen = 0
        self._skipped_truncated = 0
        self._skipped_unclosed = 0
        self._distill_sumsq = 0.0
        self._distill_sumsq_normed = 0.0
        self._distill_active = 0
        self._loss_tokens = 0
        self._task_sumsq = 0.0
        self._norm_scales: list[float] = []
        self._think_end: list[float] = []
        self._eos: list[float] = []

    def _balance_metrics(self) -> dict:
        """Scales of the two advantage terms (the inputs to the mix) and the diagnostics."""
        rms = lambda sumsq, n: math.sqrt(sumsq / n) if n else float("nan")
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        metrics = {
            # Raw (clipped, masked, pre-normalization) distillation advantage
            # over the tokens that carry one; GRPO task advantage over every
            # loss token. Their ratio is what --sdpo_lambda has to balance.
            "distill/adv_rms": rms(self._distill_sumsq, self._distill_active),
            "task/adv_rms": rms(self._task_sumsq, self._loss_tokens),
            "distill/frac_active_tokens": (self._distill_active / self._loss_tokens
                                           if self._loss_tokens else 0.0),
            "distill/adv_at_eos": mean(self._eos),
            "distill/masked_stop_tokens": self._masked_stop,
            "distill/num_eos": len(self._eos),
        }
        if self.ref_kl_coef:
            metrics["distill/ref_kl_penalty_mean"] = mean(self._ref_penalties)
        if self.think_end_marker is not None:
            metrics["distill/adv_at_think_end"] = mean(self._think_end)
            metrics["distill/num_think_end"] = len(self._think_end)
        if self.adv_norm != "none":
            metrics["distill/adv_rms_normalized"] = rms(self._distill_sumsq_normed,
                                                        self._distill_active)
            metrics["distill/adv_norm_scale"] = mean(self._norm_scales)
        if self.skip_truncated:
            skipped = self._skipped_truncated + self._skipped_unclosed
            metrics["distill/frac_truncated_skipped"] = skipped / self._seen if self._seen else 0.0
            metrics["distill/num_truncated_skipped"] = self._skipped_truncated
            metrics["distill/num_unclosed_reasoning_skipped"] = self._skipped_unclosed
        return metrics

    def pop_step_metrics(self) -> dict:
        metrics = {**self._stats.summary(), **self._check_metrics,
                   **self._balance_metrics(),
                   "distill/num_skipped_long": self._skipped_long,
                   "distill/max_teacher_seq_len": self._max_seen_len}
        if self.answer_marker is not None:
            metrics["distill/num_reasoning_masked_tokens"] = self._masked_tokens
            metrics["distill/num_scored_without_answer"] = self._no_answer
            self._masked_tokens = 0
            self._no_answer = 0
        self._reset_balance_stats()
        self._masked_stop = 0
        self._ref_penalties = []
        self._stats.reset()
        self._check_metrics = {}
        self._skipped_long = 0
        self._max_seen_len = 0
        return metrics

    def close(self) -> None:
        self.teacher.close()
