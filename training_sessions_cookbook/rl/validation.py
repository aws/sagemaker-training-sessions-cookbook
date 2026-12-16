"""Held-out validation for the RL loop.

``ValidationRunner`` samples the current policy over a fixed validation set
on a cadence and scores it with the environment's reward function, without
touching training state.

Built-in envs (``gsm8k``, ``code_rl``) keep their dedicated scoring paths. Any
other env is validated generically when the runner is given its
``env_factory``: the prompt comes from a fresh env (``assign_problem`` +
``reset``, as in a training rollout) and each response is scored by the env's
registered ``val_score(row, response_text, args)`` hook, else by the env's own
``step()`` reward (see ``rl.envs.register_env``).

``--val_samples_per_prompt N`` samples N responses per prompt. All N are
scored and written to ``validation_examples.jsonl`` (with a ``sample`` index);
``val/accuracy`` is the mean over every sample (avg@N) and ``val/pass_at_k``
(N > 1 only) the fraction of prompts with at least one correct sample.
Qualitative printing and improvement tracking use each prompt's first sample.
When the rows carry a ``val_group`` (e.g. the year of each AIME problem in a
pooled set), ``val/accuracy/<group>`` (and ``val/pass_at_k/<group>``) are
reported too.
"""

from __future__ import annotations

import asyncio
import json
import logging
import numpy as np
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Callable, Optional

from .backends import TrainingBackend
from .envs.gsm8k import _gsm8k_compute_score, make_gsm8k_observation
from training_sessions_cookbook.service.console import console_print, console_rule

from .prompts import encode_prompt
from .rollouts import sample_finish
from .config import cfg
from training_sessions_cookbook.service.session_watchdog import SessionDeadError


# === Validation utilities ===
#
# Periodic evaluation on a held-out dataset with qualitative example logging.

# Minimal environment for subprocesses that execute model-generated code.
# Never pass the full os.environ through: it may carry cloud credentials
# (AWS_ACCESS_KEY_ID etc.) that generated code could exfiltrate.
_SAFE_ENV_KEYS = {"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL"}

#: Envs with dedicated validation paths below; every other env is validated
#: through its env factory and registry ``val_score`` hook.
_BUILTIN_VAL_ENVS = ("gsm8k", "code_rl")


def compute_validation_accuracy(rewards: list[float]) -> float:
    """Fraction of problems scoring exactly 1.0.

    Returns 0.0 when the rewards list is empty.
    """
    if not rewards:
        return 0.0
    return sum(1 for r in rewards if r == 1.0) / len(rewards)


def compute_pass_at_k(rewards_per_prompt: list[list[float]]) -> float:
    """Fraction of prompts with at least one sample scoring exactly 1.0 (pass@k, k = samples).

    Returns 0.0 when there are no prompts.
    """
    if not rewards_per_prompt:
        return 0.0
    return sum(1 for rs in rewards_per_prompt if any(r == 1.0 for r in rs)) / len(rewards_per_prompt)


def val_groups(val_dataset) -> Optional[list[str]]:
    """Each row's ``val_group`` (e.g. the AIME year of a pooled set), or ``None``.

    ``None`` unless every row is a dict with a ``val_group`` and there are at
    least two distinct groups.
    """
    groups = [item.get("val_group") if isinstance(item, dict) else None for item in val_dataset]
    if not groups or any(g is None for g in groups) or len(set(groups)) < 2:
        return None
    return [str(g) for g in groups]


def group_metrics(val_dataset, rewards_per_prompt: list[list[float]], n_samples: int) -> dict:
    """``val/accuracy/<group>`` (and ``val/pass_at_k/<group>`` when N > 1) per ``val_group``."""
    groups = val_groups(val_dataset)
    if groups is None:
        return {}
    out = {}
    for name in sorted(set(groups)):
        subset = [r for g, r in zip(groups, rewards_per_prompt) if g == name]
        out[f"val/accuracy/{name}"] = compute_validation_accuracy([x for rs in subset for x in rs])
        if n_samples > 1:
            out[f"val/pass_at_k/{name}"] = compute_pass_at_k(subset)
    return out


#: Envs validated by running full multi-turn episodes rather than one sampled response.
EPISODE_VAL_ENVS = ("migrationbench",)


@dataclass
class ValidationExample:
    """One validation problem evaluated at a given step.

    `improved` is set by `ValidationRunner._check_improvements` when this prompt scored 0.0 at the previous validation and 1.0 now. It is used only for qualitative terminal output (the "IMPROVED" label) and is NOT part of the serialized JSONL schema.
    """

    step: int
    prompt: str
    response: str
    expected_answer: str
    reward: float
    improved: bool = False
    #: Sample index within the prompt when --val_samples_per_prompt > 1.
    sample: Optional[int] = None

    def to_record(self) -> dict:
        """Serialize to the validation_examples.jsonl record schema.

        Includes step, prompt, response, expected_answer, reward, and
        ``sample`` only when set (``--val_samples_per_prompt`` > 1).
        """
        record = {
            "step": self.step,
            "prompt": self.prompt,
            "response": self.response,
            "expected_answer": self.expected_answer,
            "reward": self.reward,
        }
        if self.sample is not None:
            record["sample"] = self.sample
        return record


class ValidationRunner:
    """Runs periodic validation and logs qualitative examples.

    Tracks per-prompt reward history to detect improvements (0.0 → 1.0) across validation checkpoints.
    """

    def __init__(
        self,
        val_dataset: list, # list[dict] (GSM8K / toy code jsonl) or list[DeepcoderTask]
        val_examples: int,
        run_folder: str,
        env_type: str,
        env_factory: Optional[Callable] = None,
    ):
        self.val_dataset = val_dataset
        self.val_examples = val_examples
        self.run_folder = run_folder
        self.env_type = env_type
        # Zero-arg env factory; enables the generic path for non-builtin envs.
        self.env_factory = env_factory
        self.history: dict[str, list[tuple[int, float]]] = {}  # prompt_key -> [(step, reward)]

    @property
    def uses_episodes(self) -> bool:
        """Whether each validation sample is a full multi-turn episode (agentic envs)."""
        return self.env_factory is not None and self.env_type in EPISODE_VAL_ENVS

    @property
    def uses_env_hooks(self) -> bool:
        """Whether prompts/scores come from the env (non-builtin env with a factory)."""
        return self.env_type not in _BUILTIN_VAL_ENVS and self.env_factory is not None

    def _env_observation(self, item) -> str:
        """The env's first observation for a validation row (same as a rollout's)."""
        env = self.env_factory()
        env.assign_problem(item["question"], item.get("answer"))
        observation, _ = env.reset()
        return observation

    def _env_score(self, item, response_text: str, args) -> float:
        """Registry ``val_score`` hook, else the env's own ``step()`` reward."""
        from .envs import env_val_score

        val_score = env_val_score(self.env_type)
        if val_score is not None:
            return float(val_score(item, response_text, args))
        env = self.env_factory()
        env.assign_problem(item["question"], item.get("answer"))
        env.reset()
        _, reward, _, _, _ = env.step(response_text)
        return float(reward)

    async def run_validation(
        self,
        step: int,
        sampling_client,
        tokenizer,
        template_fn,
        args,
        backend: "TrainingBackend",
    ) -> dict:
        """Sample responses for val dataset, compute metrics, log examples.

        `backend` shapes the prompt and sampling params (`backend.wrap_prompt` / `backend.make_sampling_params`), so this method stays independent of the concrete SDK.

        Returns validation metrics dict with keys:
          val/reward_mean, val/reward_std, val/accuracy (avg@N over
          --val_samples_per_prompt samples), plus val/pass_at_k when N > 1.
        """
        log = logging.getLogger(__name__)

        # --val_temperature / --val_top_p decouple evaluation sampling from
        # training sampling (e.g. SDPO evaluates at 0.6 / 0.95); unset keeps
        # the training temperature and the run's --top_p.
        val_temperature = cfg(args, "val_temperature")
        val_top_p = cfg(args, "val_top_p")
        param_kwargs = {"top_p": float(val_top_p)} if val_top_p is not None else {}
        sampling_params = backend.make_sampling_params(
            max_tokens=args.max_tokens,
            temperature=args.temperature if val_temperature is None else float(val_temperature),
            **param_kwargs,
        )

        # Validation prompts are evaluated concurrently (same rationale as the training rollouts): sample via the sync `sample()` + `asyncio.to_thread` so the event loop stays free and the service batch-fuses the requests, instead of awaiting each prompt serially. Concurrency is bounded by `--num_rollout_workers`. `asyncio.gather` preserves dataset order, which `_check_improvements` and the example printing below rely on.
        sem = asyncio.Semaphore(cfg(args, "num_rollout_workers"))
        n_samples = max(1, int(cfg(args, "val_samples_per_prompt")))
        # Exact count of generated tokens, accumulated inside _sample_text where
        # sequence.tokens is in hand. Defined here, above the closure that mutates it:
        # ValidationExample keeps only decoded text, so counting afterwards would mean
        # re-tokenising every response or guessing from character length.
        n_gen_tokens = [0]
        # Samples whose GENERATION failed, as opposed to samples that generated a bad
        # answer. The two are indistinguishable in val/reward_mean - a failed sample
        # returns "" below, an empty response scores 0, and the mean absorbs it - so a
        # transport fault reads as a capability regression. On 2026-12-10 that cost a day
        # of analysis: ifrec-q35_9b-opd-64k-think-cispo lost 959 of 2164 samples at step
        # 20 to IncompleteReadError (a second training client had been launched onto the
        # same engine pair and its weight pushes tore down the in-flight requests), and
        # the cell reported 0.5185 while scoring 0.9311 on the samples that came back.
        # Against step 10's 0.9067 that looked exactly like on-policy distillation
        # collapsing at a long budget, which is a claim we were about to put in a writeup.
        n_sample_failed = [0]

        async def _sample_text(obs_tokens, prompt_text: str) -> "tuple[str, bool]":
            async with sem:
                # Sample a response from the model via the backend's non-blocking
                # submit/await-split path, same as the training rollouts.
                try:
                    result = await backend.sample_async(
                        sampling_client,
                        backend.wrap_prompt(obs_tokens),
                        num_samples=1,
                        sampling_params=sampling_params,
                    )
                    sequence = result.sequences[0]
                    # Keep the finish reason: a response cut off at the token budget has no
                    # answer, and no amount of text-sniffing can tell that reliably. Reasoning
                    # templates differ in who emits the <think> tags (Qwen3 the model, Qwen3.5
                    # the prompt), so a truncated completion can carry no tags at all and an
                    # extractor keyed on tags then grades raw chain-of-thought as the answer.
                    stop_reason, truncated = sample_finish(
                        sequence, getattr(sampling_params, "max_tokens", None))
                    # Only when the sampler SAID it stopped on the budget. With no stop_reason
                    # `sample_finish` falls back to "len(tokens) >= max_tokens", which also
                    # fires on a response that merely fills the budget exactly - too weak a
                    # basis for discarding a sample, so such a sample is graded as before.
                    n_gen_tokens[0] += len(list(sequence.tokens))
                    return tokenizer.decode(list(sequence.tokens)), truncated and stop_reason is not None
                except SessionDeadError:
                    raise  # dead session: fail validation loudly, not per-prompt
                except Exception as exc:
                    n_sample_failed[0] += 1
                    log.warning(
                        "validation: sample failure for prompt=%r: %r",
                        prompt_text[:80],
                        exc,
                    )
                    return "", False

        n_truncated = [0]

        async def _evaluate_one(item) -> list[ValidationExample]:
            # A DeepcoderTask (the "true" code-RL val set from --val_code_split)
            # is a dataclass, not a dict; it is graded below with the SAME
            # SandboxFusion harness training uses. Dict items keep the legacy
            # paths: GSM8K, or the toy {prompt,test_code,reference_solution}
            # code jsonl passed via --val_dataset_path.
            is_deepcoder_task = self.env_type == "code_rl" and not isinstance(item, dict)
            test_code = ""
            if self.uses_env_hooks:
                prompt_text = item.get("question", "")
                expected_answer = str(item.get("answer", ""))
                observation = self._env_observation(item)
            elif is_deepcoder_task:
                prompt_text = item.problem
                expected_answer = item.starter_code or ""
                observation = prompt_text
            elif self.env_type == "code_rl":
                prompt_text = item.get("prompt", "")
                expected_answer = item.get("reference_solution", "")
                test_code = item.get("test_code", "")
                observation = prompt_text
            else:
                prompt_text = item.get("question", "")
                expected_answer = item.get("answer", "")
                # Use the shared GSM8K observation builder so the validation path emits the same instruction text as the training env for the chosen `--answer_format`. Without this, val and train would silently diverge when `--answer_format` changes (and val/accuracy would no longer be comparable to rollout/reward_mean).
                observation = make_gsm8k_observation(
                    prompt_text, cfg(args, "answer_format")
                )

            templated_prompt = template_fn(observation)
            obs_tokens = encode_prompt(templated_prompt, tokenizer)

            # N independent single-sample requests (batch-fused by the
            # service like concurrent rollouts); N = 1 is the original path.
            responses = await asyncio.gather(
                *[_sample_text(obs_tokens, prompt_text) for _ in range(n_samples)]
            )
            examples = []
            for i, (response_text, truncated) in enumerate(responses):
                if truncated and cfg(args, "val_truncated_zero"):
                    # The generation never finished, so there is nothing to grade. Scoring it
                    # as 0 is the honest reading; the alternative (grade whatever text exists)
                    # hands the checkers a chain of thought, which quietly earns credit for
                    # every "contains X" constraint it happens to satisfy.
                    reward = 0.0
                    n_truncated[0] += 1
                else:
                    reward = await _score(item, response_text, expected_answer, test_code,
                                          is_deepcoder_task)
                examples.append(ValidationExample(
                    step=step,
                    prompt=prompt_text,
                    response=response_text,
                    expected_answer=expected_answer,
                    reward=float(reward),
                    sample=i if n_samples > 1 else None,
                ))
            return examples

        async def _score(item, response_text, expected_answer, test_code,
                         is_deepcoder_task) -> float:
            # Compute reward.
            if self.uses_env_hooks:
                reward = await asyncio.to_thread(
                    self._env_score, item, response_text, args
                )
            elif is_deepcoder_task:
                # True code-RL validation: extract code, grade against the
                # task's real test cases in SandboxFusion, and score with the
                # same deepcoder_reward as training, so val/reward_mean lines up
                # with rollout/reward_mean and val/accuracy = fraction solved.
                reward = await self._grade_deepcoder(item, response_text, args)
            elif self.env_type == "code_rl":
                # Legacy toy path: local subprocess over the item's test_code.
                # Code grading runs a subprocess, so offload it to a thread to
                # avoid blocking the event loop while other prompts sample.
                reward = await asyncio.to_thread(
                    self._evaluate_code, response_text, test_code, args
                )
            else:
                reward = _gsm8k_compute_score(
                    response_text,
                    expected_answer,
                    format_score=0.0,
                    answer_format=cfg(args, "answer_format"),
                )
            return float(reward)

        async def _evaluate_episodes(item) -> list[ValidationExample]:
            # Agentic envs: a sample is a whole tool-using episode, run exactly as a training
            # rollout (same env, template and turn cap); its score is the terminal reward.
            from .rollouts import rollout_one_code

            async def _episode(i: int) -> ValidationExample:
                async with sem:
                    transitions = await rollout_one_code(
                        prompt=item, env=self.env_factory(), template_fn=template_fn,
                        sampling_client=sampling_client, sampling_params=sampling_params,
                        max_turns=args.max_turns, tokenizer=tokenizer, backend=backend)
                last = transitions[-1] if transitions else None
                info = ((last.info or {}).get("step_info") or {}) if last else {}
                return ValidationExample(
                    step=step,
                    prompt=str(item.get("id", "")),
                    response=tokenizer.decode(list(last.act_tokens)) if last else "",
                    # The episode's outcome (how it ended, turns, grader metrics) in place of a
                    # reference answer, which agentic tasks do not have.
                    expected_answer=json.dumps({"end": info.get("end"), "turns": len(transitions),
                                                "metrics": info.get("metrics")}),
                    reward=float(last.reward) if last is not None and last.done else 0.0,
                    sample=i if n_samples > 1 else None,
                )

            return list(await asyncio.gather(*[_episode(i) for i in range(n_samples)]))

        evaluate = _evaluate_episodes if self.uses_episodes else _evaluate_one
        # Wall-clock around the generation phase only, so val/gen_tokens_per_s measures decode
        # throughput and not scoring, dataset iteration or console work.
        _t0 = time.perf_counter()
        per_prompt: list[list[ValidationExample]] = list(
            await asyncio.gather(*[evaluate(item) for item in self.val_dataset])
        )
        _gen_seconds = time.perf_counter() - _t0
        all_samples = [ex for group in per_prompt for ex in group]
        # Per-prompt sample rewards of the latest pass, for callers that need
        # more than the aggregate metrics (offline eval: CIs, pass@k).
        self.last_rewards_per_prompt = [[ex.reward for ex in group] for group in per_prompt]

        # Check for improvements and tag them (first sample of each prompt).
        results = self._check_improvements(step, [group[0] for group in per_prompt if group])

        # Compute aggregate metrics over every sample: accuracy is avg@N.
        rewards = [r.reward for r in all_samples]
        reward_arr = np.array(rewards) if rewards else np.array([0.0])
        metrics = {
            "val/reward_mean": float(reward_arr.mean()),
            "val/reward_std": float(reward_arr.std()),
            "val/accuracy": compute_validation_accuracy(rewards),
        }
        if n_samples > 1:
            metrics["val/pass_at_k"] = compute_pass_at_k(
                [[ex.reward for ex in group] for group in per_prompt]
            )
        metrics["val/frac_truncated"] = n_truncated[0] / max(1, len(all_samples))

        # GENERATION FAILURES, REPORTED SEPARATELY FROM SCORES.
        # val/reward_mean is left exactly as it was - it is the eval function and must not
        # move between runs - but a reader now gets the two facts needed to interpret it:
        # how many samples never generated, and what the score was over the ones that did.
        # Without the second number there is no way to tell a model that got worse from an
        # engine that stopped answering, because both land as zeros in the same mean.
        metrics["val/num_sample_failed"] = float(n_sample_failed[0])
        metrics["val/frac_sample_failed"] = n_sample_failed[0] / max(1, len(all_samples))
        # Keyed on an empty response rather than on the counter, because the counter is a
        # total and cannot say WHICH samples failed. The two agree whenever the model does
        # not itself return empty text; the counter is emitted above so a divergence is
        # visible instead of assumed away.
        _returned = [r.reward for r in all_samples if (r.response or "").strip()]
        metrics["val/reward_mean_on_returned"] = (
            float(np.mean(_returned)) if _returned else 0.0
        )
        metrics["val/num_returned"] = float(len(_returned))
        if n_sample_failed[0]:
            log.warning(
                "validation: %d/%d samples FAILED TO GENERATE (%.1f%%). "
                "val/reward_mean=%.4f is diluted by their zeros; "
                "val/reward_mean_on_returned=%.4f over the %d that came back. "
                "Treat this step as a transport fault, not a capability change.",
                n_sample_failed[0], len(all_samples),
                100.0 * n_sample_failed[0] / max(1, len(all_samples)),
                metrics["val/reward_mean"],
                metrics["val/reward_mean_on_returned"], len(_returned),
            )

        # THROUGHPUT. The engine's own stats logger is off (grep for "throughput" in a server log
        # returns nothing), so without this there is no recorded tok/s anywhere and the only way to
        # judge speed is to estimate from shard wall-time - which is how we ended up unable to say
        # whether ~200 tok/s per H200 replica for a 9B was expected or a misconfiguration.
        # Counted from the tokenised responses actually produced, over the generation phase only.
        # Exact when the sampling path ran (n_gen_tokens), which is the single-sample
        # validation path. The episode path does not surface token counts, so it reports 0
        # rather than a guess - a wrong throughput number is worse than none.
        _gen_tokens = n_gen_tokens[0]
        metrics["val/gen_seconds"] = float(_gen_seconds)
        metrics["val/gen_tokens"] = float(_gen_tokens)
        metrics["val/gen_tokens_per_s"] = float(_gen_tokens / _gen_seconds) if _gen_seconds > 0 else 0.0
        metrics["val/gen_samples"] = float(len(all_samples))
        metrics["val/gen_concurrency"] = float(cfg(args, "num_rollout_workers"))

        metrics.update(group_metrics(self.val_dataset, self.last_rewards_per_prompt, n_samples))

        # Qualitative examples, framed so they cannot blur into the metrics
        # table (everything flows through the shared console in order).
        examples_to_print = results[: self.val_examples]
        console_rule(f"Validation after {step} steps")
        log.info(
            "val/reward_mean=%.4f  val/reward_std=%.4f  val/accuracy=%.4f%s",
            metrics["val/reward_mean"],
            metrics["val/reward_std"],
            metrics["val/accuracy"],
            f"  val/pass_at_k={metrics['val/pass_at_k']:.4f} (avg@{n_samples}/pass@{n_samples})"
            if n_samples > 1 else "",
        )
        by_group = {k: v for k, v in metrics.items() if k.count("/") == 2}
        if by_group:
            log.info("  ".join(f"{k}={v:.4f}" for k, v in sorted(by_group.items())))
        for i, ex in enumerate(examples_to_print):
            improved_tag = " [IMPROVED]" if ex.improved else ""
            console_print(f"\n  Example {i + 1}{improved_tag}")
            console_print(f"  Prompt:   {ex.prompt[:200]}")
            console_print(f"  Response: {ex.response[:500]}")
            console_print(f"  Expected: {ex.expected_answer[:500]}")
            console_print(f"  Reward:   {ex.reward:.2f}")
        if examples_to_print:
            console_rule(f"end validation after {step} steps")

        # Write all examples (untruncated) to validation_examples.jsonl
        val_jsonl_path = os.path.join(self.run_folder, "validation_examples.jsonl")
        with open(val_jsonl_path, "a") as f:
            for ex in all_samples:
                f.write(json.dumps(ex.to_record()) + "\n")

        return metrics

    def _check_improvements(
        self, step: int, results: list[ValidationExample],
    ) -> list[ValidationExample]:
        """Tag results that improved from 0.0 to 1.0 since last validation."""
        for result in results:
            prompt_key = result.prompt
            reward = result.reward

            # Check if this prompt had a previous reward of 0.0 and now scores 1.0
            if prompt_key in self.history:
                prev_entries = self.history[prompt_key]
                if prev_entries:
                    last_reward = prev_entries[-1][1]
                    if last_reward == 0.0 and reward == 1.0:
                        result.improved = True

            # Update history
            if prompt_key not in self.history:
                self.history[prompt_key] = []
            self.history[prompt_key].append((step, reward))

        return results

    async def _grade_deepcoder(self, task, response: str, args) -> float:
        """Grade a response against a DeepcoderTask's real tests via SandboxFusion.

        This is the true-validation path: it mirrors training's grading exactly
, extract the fenced code block, run it against ``task.tests`` in the
        SandboxFusion LCB harness, then score with ``deepcoder_reward``, so
        ``val/reward_mean`` is directly comparable to ``rollout/reward_mean``
        and ``val/accuracy`` is the fraction of held-out problems fully solved.

        Imports are local so the GSM8K validation path never pulls in
        ``datasets``/``aiohttp``. ``sandbox_check_correctness`` is async, so we
        await it directly rather than offloading to a thread.
        """
        from .envs.code_rl import deepcoder_reward
        from .envs.lcb_utils import extract_code_from_model
        from .envs.sandbox import sandbox_check_correctness

        code = extract_code_from_model(response)
        passed = False
        if code is not None:
            try:
                # Problems with several valid outputs carry a checker.
                passed, _ = await sandbox_check_correctness(
                    task.tests, code, cfg(args, "code_timeout"),
                    checker=getattr(task, "checker", None),
                )
            except Exception as exc:  # grading failure -> treat as not solved
                logging.getLogger(__name__).warning(
                    "validation: sandbox grade failed for prompt=%r: %r",
                    task.problem[:80],
                    exc,
                )
                passed = False

        reward, _ = deepcoder_reward(
            response, bool(passed), cfg(args, "format_coef")
        )
        return float(reward)

    def _evaluate_code(self, response: str, test_code: str, args) -> float:
        """Evaluate a code response by executing it with test code."""
        if not response or not test_code:
            return 0.0
        full_code = response + "\n" + test_code
        timeout = cfg(args, "code_timeout")
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                script_path = os.path.join(tmpdir, "solution.py")
                with open(script_path, "w") as f:
                    f.write(full_code)
                result = subprocess.run(
                    [sys.executable, script_path],
                    capture_output=True,
                    timeout=timeout,
                    cwd=tmpdir,
                    env={k: v for k, v in os.environ.items() if k in _SAFE_ENV_KEYS},
                )
                return 1.0 if result.returncode == 0 else 0.0
        except subprocess.TimeoutExpired:
            return 0.0
        except Exception:
            # Grading must never crash validation, but a harness error (bad
            # tmpdir, interpreter missing) must not silently masquerade as
            # "the model got it wrong" - log it so a systematic failure is
            # visible instead of appearing as a uniformly-zero val score.
            logging.getLogger(__name__).warning(
                "validation: toy-code grader errored; scoring 0.0", exc_info=True
            )
            return 0.0

