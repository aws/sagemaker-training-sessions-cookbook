"""On-policy distillation (OPD / OPSD / SDPO) over the RL training loop.

Distillation reuses the RL loop end to end: the student samples rollouts,
``forward_backward(importance_sampling)`` + ``optim_step`` update it, and
checkpoints, validation and metrics work unchanged. The one difference is the
advantage stage: instead of GRPO's one scalar per episode, every sampled token
gets ``A_t = log p_teacher(y_t) - log q_student(y_t)`` from a teacher that
re-reads the rollout (see :mod:`.losses` for why this is the reverse-KL
gradient). The recipes pick the teacher and what it reads:

=========  ======================  =================================  ===========
method     default ``--teacher``   teacher context                    recipe
=========  ======================  =================================  ===========
``opd``    ``session``             the student's prompt               opd_math
``opsd``   ``base``                prompt + reference solution        opsd_math
``sdpo``   ``base``                prompt + feedback / sibling success sdpo_code
``hybrid`` ``base``                prompt + feedback + reference       sdpo_code
=========  ======================  =================================  ===========

Programmatic use mirrors the RL recipes::

    from training_sessions_cookbook.distill.train import build_parser, parse_with_config, run_async

    args = parse_with_config(build_parser("opd", envs=("gsm8k",)), argv=[...])
    await run_async(args)
"""

from __future__ import annotations

import os

import argparse
import asyncio
import logging
from typing import Optional

from training_sessions_cookbook.rl import train as rl_train
from training_sessions_cookbook.rl.config import cfg

from .advantages import ADV_NORMS, DistillAdvantageFn
from .context import (
    OPSD_TEMPLATE,
    SDPO_TEMPLATE,
    FeedbackContext,
    PrivilegedContext,
    SameContext,
    answer_text_solution,
    code_solution,
    reference_code_solution,
    row_field,
    sandbox_feedback,
    text_solution,
)
from .teacher import TEACHER_SOURCES, make_teacher

logger = logging.getLogger(__name__)

METHODS = ("opd", "opsd", "sdpo", "hybrid")
_DEFAULT_TEACHER = {"opd": "session", "opsd": "base", "sdpo": "base", "hybrid": "base"}


def add_distill_args(parser: argparse.ArgumentParser, method: str) -> None:
    """Add the ``distillation`` flag group, defaulted for ``method``."""
    if method not in METHODS:
        raise ValueError(f"unknown distillation method {method!r}; expected one of {METHODS}")
    g = parser.add_argument_group("distillation")
    g.add_argument("--distill_method", choices=METHODS, default=method,
                   help="Selects the teacher context: 'opd' = the student's prompt; "
                        "'opsd' = prompt + privileged reference solution; 'sdpo' = "
                        "prompt + feedback on the attempt / a successful sibling; "
                        "'hybrid' = sdpo's context with the dataset's reference "
                        "solution as the solution (see --hybrid_reference).")
    g.add_argument("--teacher", choices=TEACHER_SOURCES, default=_DEFAULT_TEACHER[method],
                   help="Where teacher log-probs come from: 'base' = the student's "
                        "frozen base (same session); 'checkpoint' = a saved adapter "
                        "of the student's base (--teacher_model_package_arn); "
                        "'lagged' = the student, re-snapshotted every "
                        "--teacher_refresh_every steps; 'session' = a different base "
                        "model (--teacher_base_model_arn); 'forward' = a never-trained "
                        "session scored with training-engine forward passes (KTO's "
                        "reference pattern; base model by default). All but 'base' "
                        "open a second session.")
    g.add_argument("--teacher_base_model_arn", default=None,
                   help="--teacher session / forward: hub-content ARN of the "
                        "teacher's base model (forward defaults to the student's). "
                        "Must share the student's tokenizer (same family).")
    g.add_argument("--teacher_base_model", default=None,
                   help="--teacher session / checkpoint / forward: Hugging Face id of "
                        "the teacher's base model (default --base_model), used for the "
                        "tokenizer-family check. Must share the student's tokenizer.")
    g.add_argument("--teacher_model_package_arn", default=None,
                   help="--teacher checkpoint: model package ARN of a saved adapter "
                        "of the student's base model.")
    g.add_argument("--teacher_forward_batch_size", type=int, default=16,
                   help="--teacher forward: sequences per forward call.")
    g.add_argument("--teacher_lora_rank", type=int, default=8,
                   help="LoRA rank to open a teacher session with (it is never "
                        "trained). Ignored for --teacher base.")
    g.add_argument("--teacher_refresh_every", type=int, default=10,
                   help="--teacher lagged: steps between teacher snapshots of the "
                        "live policy (1 = the current policy, which SDPO reports "
                        "diverges).")
    g.add_argument("--teacher_max_concurrency", type=int, default=8,
                   help="Max in-flight teacher compute_logprobs requests. The "
                        "conservative default predates this recipe and has not "
                        "been tuned on the service: with --teacher base the "
                        "teacher shares the student's inference engine, so "
                        "scoring requests contend with rollout sampling rather "
                        "than running on a node of their own. Raise it in steps "
                        "and watch rollout throughput and engine health; "
                        "sequences here can be far longer than the ~8k the "
                        "default was chosen against.")
    g.add_argument("--distill_answer_only", action="store_true",
                   help="Distil only the answer: zero the distillation advantage on "
                        "the reasoning (gpt-oss: tokens before the last "
                        "<|channel|>final<|message|>; other models: before the last "
                        "</think>) and on responses with no answer marker (e.g. "
                        "truncated). The task advantage (--alpha_task / "
                        "--sdpo_lambda) still applies to every token.")
    g.add_argument("--distill_mask_stop_tokens", action="store_true",
                   help="Zero the distillation advantage on the student's termination "
                        "tokens. A sampled-token reverse KL punishes a stop token "
                        "whenever the teacher would have ended with a different one, "
                        "which is the base-student / post-trained-teacher EOS mismatch "
                        "(arXiv 2609.20511); summing the teacher's mass over equivalent "
                        "enders would need its top-K, so those positions are dropped "
                        "instead (SimpleOPD, arXiv 2608.14277). Recommended whenever the "
                        "student is a base model and the teacher is post-trained.")
    g.add_argument("--ref_kl_coef", type=float, default=0.0,
                   help="Subtract coef * (log q_old - log q_ref) per token, where q_ref "
                        "is the student's own frozen base scored as a 'forward' teacher. "
                        "This is the advantage-side form of a KL penalty against the "
                        "student's starting policy, the standard brake on the length "
                        "inflation and repetition that pure on-policy distillation runs "
                        "into (StableOPD arXiv 2604.08527). Costs one extra forward pass "
                        "per scored sequence. 0 disables it.")
    g.add_argument("--distill_skip_truncated", action="store_true",
                   help="No distillation signal for a response the sampler cut at "
                        "--max_tokens (stop_reason 'length') or, for thinking models, "
                        "whose reasoning block never closed (<think> without "
                        "</think>; gpt-oss: analysis channel without <|end|>). Those "
                        "responses are not sent to the teacher and keep only the "
                        "task advantage (--alpha_task / --sdpo_lambda); otherwise "
                        "imitating a teacher that rarely concludes within the "
                        "budget rewards not concluding. Logged as "
                        "distill/frac_truncated_skipped.")
    g.add_argument("--distill_adv_norm", choices=ADV_NORMS, default="none",
                   help="'rms': per GRPO group, divide the distillation advantages "
                        "by their RMS over the tokens that carry one (unit "
                        "per-token scale, the scale GRPO's task advantage has by "
                        "construction) before the --sdpo_lambda / --alpha_task mix, "
                        "so lambda is the real relative weight of the two terms. "
                        "'none' (default): unscaled clipped log-prob gaps. "
                        "distill/adv_rms and task/adv_rms are logged either way.")
    g.add_argument("--teacher_max_seq_len", type=int, default=None,
                   help="Skip teacher scoring for sequences longer than this many "
                        "tokens (teacher prompt + response); they get no "
                        "distillation signal and are counted in "
                        "distill/num_skipped_long. Unset = no cap.")
    g.add_argument("--allow_tokenizer_mismatch", action="store_true",
                   help="--teacher session: proceed even if the teacher's tokenizer "
                        "differs from the student's (the signal is then meaningless "
                        "for any token the two encode differently).")
    g.add_argument("--adv_clip", type=float, default=None,
                   help="Clip each per-token advantage to [-c, c]. Unset = unclipped.")
    g.add_argument("--distill_token_dump", type=int, default=0, metavar="N",
                   help="Dump aligned PER-TOKEN arrays for the first N sequences of each step: "
                        "token ids, student and teacher log-probs, the advantage before the "
                        "reference-KL subtraction and after the final clip, the reference "
                        "penalty, and the scored/mask flags. Every other distillation metric is "
                        "a per-step scalar, so without this the reverse-KL distribution and the "
                        "position of large advantages cannot be recovered after a run. Written "
                        "to <run_folder>/token_dump/tokens_stepNNNNN.jsonl. N=2 is enough for "
                        "distributions; N is capped per step because 32x8 sequences x 64K tokens "
                        "is far too much to keep for 100 steps.")
    g.add_argument("--clip_mode", choices=("none", "pre", "post", "both"), default="both",
                   help="WHERE the clip is applied relative to the reference-KL subtraction, "
                        "as an ablation knob. none = never clip, which reproduces Thinking "
                        "Machines' on-policy distillation post exactly (it has neither a clip "
                        "nor a reference-KL term); pre = clip the reverse-KL advantage only; "
                        "post = subtract the reference KL first, then clip once; both = clip, "
                        "subtract, re-clip (the historical default). Only 'pre' vs 'both' "
                        "differ when --ref_kl_coef is unset, since the subtraction is skipped.")
    g.add_argument("--teacher_temperature", type=float, default=1.0,
                   help="Grade against the teacher tempered to T (its log-probs "
                        "scaled by 1/T; the normalizer is a per-position baseline "
                        "and drops out of the expected gradient). T < 1 sharpens "
                        "the teacher, the only signal when the teacher is the "
                        "student's own model on the same prompt. Must be > 0: "
                        "T -> 0 gives -inf to every non-argmax token.")
    g.add_argument("--sdpo_lambda", type=float, default=None,
                   help="Use the SDPO paper's mix lambda*A_task + (1-lambda)*A_distill "
                        "(the paper uses 0.9) instead of --alpha_task. Unset = off.")
    g.add_argument("--alpha_task", type=float, default=0.0,
                   help="Weight of the GRPO task-reward advantage added to every "
                        "token's distillation advantage (0 = pure distillation).")
    g.add_argument("--logprob_check_samples", type=int, default=8,
                   help="On the first step, re-score this many rollouts with the "
                        "student's own sampler via compute_logprobs and report "
                        "distill/logprob_check_abs_diff (should be ~0). 0 disables.")
    # OPSD
    g.add_argument("--privileged_field", default=None,
                   help="opsd / hybrid: dataset-row field holding the privileged "
                        "context. Default: 'reference_solution' for code_rl, else "
                        "'answer' (GSM8K: the worked solution).")
    g.add_argument("--hybrid_reference", choices=["fallback", "always"], default="fallback",
                   help="hybrid: show the reference solution only when no sibling "
                        "passed ('fallback'), or always instead of a sibling.")
    g.add_argument("--privileged_mode", choices=["solution", "final_answer"],
                   default="solution",
                   help="opsd: pass the full field ('solution') or only the text "
                        "after '####' ('final_answer').")
    # SDPO
    g.add_argument("--sdpo_sibling_solutions", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="sdpo: show the teacher a successful sibling rollout's "
                        "solution (needs --responses_per_prompt > 1).")
    g.add_argument("--sdpo_env_feedback", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="sdpo: show the teacher the environment's feedback on a "
                        "failed attempt (code_rl: sandbox test output).")
    g.add_argument("--feedback_max_chars", type=int, default=2000,
                   help="sdpo: truncate environment feedback to this many characters.")
    g.add_argument("--teacher_context_template", default=None,
                   help="Override the teacher prompt template (opsd placeholders: "
                        "{observation}, {privileged}; sdpo: {observation}, "
                        "{solution_section}, {feedback_section}).")


def build_parser(method: str, envs: tuple[str, ...] | None = None) -> argparse.ArgumentParser:
    """The RL parser plus the ``distillation`` group, defaulted for ``method``."""
    parser = rl_train.build_parser(envs=envs)
    parser.description = (f"On-policy distillation ({method.upper()}) on SageMaker "
                          "Training Sessions.")
    add_distill_args(parser, method)
    return parser


def parse_with_config(parser: argparse.ArgumentParser, argv=None):
    """Parse with ``--config`` support, then validate the distillation flags."""
    args = rl_train.parse_with_config(parser, argv)
    validate_distill_args(args, parser)
    return args


def validate_distill_args(args, parser: argparse.ArgumentParser | None = None) -> None:
    """Reject incompatible flag combinations and warn on biased settings."""
    def fail(msg):
        if parser is not None:
            parser.error(msg)
        raise SystemExit(msg)

    if args.teacher == "session" and not args.teacher_base_model_arn:
        fail("--teacher session requires --teacher_base_model_arn")
    if args.teacher == "checkpoint" and not args.teacher_model_package_arn:
        fail("--teacher checkpoint requires --teacher_model_package_arn")
    if args.teacher_temperature <= 0:
        fail("--teacher_temperature must be > 0 (T -> 0 assigns -inf to every "
             "token but the teacher's argmax); use e.g. 0.5 to sharpen")
    # --init_from_checkpoint starts the student from a saved adapter while the
    # ARN-less --teacher base stays the untouched base, so the two differ and
    # T = 1 is a real signal: recovery distillation toward the base (e.g.
    # restoring instruction following after domain SFT; recipes/recover_if).
    untempered_self_opd = (args.distill_method == "opd" and args.teacher in ("base", "lagged")
                           and args.teacher_temperature == 1.0 and args.alpha_task == 0.0)
    if untempered_self_opd and args.teacher == "base" and cfg(args, "init_from_checkpoint"):
        logger.info(
            "OPD with --teacher base and --init_from_checkpoint: the student starts "
            "from the checkpoint and is distilled back toward the untouched base "
            "model (recovery distillation).")
    elif untempered_self_opd:
        logger.warning(
            "OPD with --teacher %s at --teacher_temperature 1.0: the teacher is "
            "the student's own model on the same prompt, so the advantage is ~0 "
            "(no signal beyond a pull back toward the base). Set "
            "--teacher_temperature < 1, --alpha_task > 0, or use a stronger "
            "--teacher checkpoint.", args.teacher)
    if (args.teacher == "session" and args.teacher_base_model_arn
            and args.teacher_base_model_arn == getattr(args, "base_model_arn", None)):
        logger.warning("--teacher session on the student's own base model opens a "
                       "second session for weights --teacher base already serves; "
                       "use --teacher base.")
    if args.advantage_mode != "grouped":
        fail("distillation requires --advantage_mode grouped")
    if args.sdpo_lambda is not None:
        if not 0.0 <= args.sdpo_lambda <= 1.0:
            fail("--sdpo_lambda must be in [0, 1]")
        if args.alpha_task:
            fail("pass either --sdpo_lambda or --alpha_task, not both")
    adv_norm = getattr(args, "distill_adv_norm", "none")
    if adv_norm != "none" and args.sdpo_lambda is None and not args.alpha_task:
        logger.info("--distill_adv_norm %s with pure distillation (no --sdpo_lambda / "
                    "--alpha_task): there is no task term to balance, so it only "
                    "rescales the whole advantage.", adv_norm)
    if (getattr(args, "distill_skip_truncated", False) and args.sdpo_lambda is None
            and not args.alpha_task):
        logger.warning("--distill_skip_truncated with pure distillation: truncated "
                       "responses get no advantage at all. Add --sdpo_lambda / "
                       "--alpha_task (and e.g. --truncation_reward) to push back on them.")
    if args.privileged_field is None:
        args.privileged_field = "reference_solution" if args.env_type == "code_rl" else "answer"
    if (args.distill_method == "sdpo" and args.sdpo_sibling_solutions
            and not args.sdpo_env_feedback and args.responses_per_prompt < 2):
        fail("sdpo with only sibling solutions needs --responses_per_prompt >= 2")
    if args.temperature != 1.0 or cfg(args, "top_p") is not None or cfg(args, "top_k") is not None:
        logger.warning(
            "Distilling with --temperature %s / --top_p %s / --top_k %s: the "
            "advantage uses the sampler's log-probs, which are then those of the "
            "processed (tempered/truncated) distribution, not the student's. "
            "Use --temperature 1.0 with --top_p/--top_k unset for an unbiased "
            "reverse-KL signal.", args.temperature, cfg(args, "top_p"), cfg(args, "top_k"))
    if args.distill_method == "opsd" and args.teacher in ("session", "checkpoint"):
        logger.info("OPSD with --teacher %s: privileged context is shown to a "
                    "non-self teacher (a hybrid of OPD and OPSD).", args.teacher)


def build_context(args, *, tokenizer, template_fn):
    """The teacher context for ``args.distill_method``."""
    method = args.distill_method
    template = args.teacher_context_template
    if method == "opd":
        return SameContext(tokenizer=tokenizer, template_fn=template_fn)
    if method == "opsd":
        return PrivilegedContext(
            tokenizer=tokenizer, template_fn=template_fn,
            field=args.privileged_field, mode=args.privileged_mode,
            template=template or OPSD_TEMPLATE,
        )
    is_code = args.env_type == "code_rl"
    max_chars = args.feedback_max_chars
    reference_fn = None
    if method == "hybrid":
        field = args.privileged_field
        if is_code and field == "reference_solution":
            reference_fn = reference_code_solution
        else:
            def reference_fn(row):
                value = row_field(row, field)
                return str(value).strip() if value is not None and str(value).strip() else None
    return FeedbackContext(
        tokenizer=tokenizer, template_fn=template_fn,
        feedback_fn=lambda info: sandbox_feedback(info, max_chars=max_chars),
        solution_fn=(code_solution if is_code
                     else answer_text_solution if args.env_type == "ifeval"
                     else text_solution),
        use_sibling_solutions=args.sdpo_sibling_solutions,
        use_env_feedback=args.sdpo_env_feedback,
        template=template or SDPO_TEMPLATE,
        reference_fn=reference_fn, reference_mode=args.hybrid_reference,
    )


#: Reasoning / answer boundaries per response format: ``(open reasoning,
#: close reasoning, open answer)``. gpt-oss (harmony) reasons in the analysis
#: channel, ends that message with ``<|end|>`` and answers in the final channel;
#: Qwen-style thinking models wrap the reasoning in ``<think>...</think>``.
_MARKERS = {
    "gpt_oss": ("<|channel|>analysis<|message|>", "<|end|>", "<|channel|>final<|message|>"),
    "think": ("<think>", "</think>", "</think>"),
}


def response_format(args) -> str:
    """``gpt_oss`` for harmony responses (``--template gpt_oss``, or a gpt-oss
    ``--base_model`` rendered with its own chat template, e.g. ``--template hf``),
    else ``think``."""
    from training_sessions_cookbook.rl.envs.tool_render import family_for_model

    if getattr(args, "template", None) == "gpt_oss":
        return "gpt_oss"
    return "gpt_oss" if family_for_model(getattr(args, "base_model", None)) == "gpt_oss" else "think"


def marker_ids(tokenizer, text: str) -> Optional[list[int]]:
    """Token ids of a special-token marker, or ``None`` if ``text`` is not one for this tokenizer."""
    try:
        ids = list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:  # tokenizers without the keyword (test doubles)
        ids = list(tokenizer.encode(text))
    return ids if ids and len(ids) <= 4 else None


def stop_token_ids(args, tokenizer) -> Optional[set]:
    """Termination token ids to mask, for ``--distill_mask_stop_tokens`` (``None`` when off).

    Base and post-trained models in the same family often end a response with
    different tokens, so a sampled-token reverse KL punishes the student for
    stopping correctly (arXiv 2609.20511). Masking those positions is the
    sampled-token-only remedy (SimpleOPD, arXiv 2608.14277).

    The set is the tokenizer's own terminators: ``eos_token_id`` (single or
    list, as some configs carry several) plus any of the family's end markers
    that exist in this vocabulary as a single token.
    """
    if not args.distill_mask_stop_tokens:
        return None
    ids: set = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    elif eos:
        ids.update(int(x) for x in eos)
    for text in ("<|im_end|>", "<|endoftext|>", "<|return|>", "<|end|>", "<end_of_turn>"):
        got = marker_ids(tokenizer, text)
        if got is not None and len(got) == 1:
            ids.add(got[0])
    if not ids:
        raise ValueError("--distill_mask_stop_tokens: no terminator ids found for this tokenizer")
    return ids


def answer_marker_tokens(args, tokenizer) -> Optional[list[int]]:
    """Token ids that open the answer, for ``--distill_answer_only`` (``None`` when off).

    The same for every method (OPD, OPSD, SDPO, hybrid): gpt-oss's
    ``<|channel|>final<|message|>`` (see :func:`response_format`), else ``</think>``.
    """
    if not args.distill_answer_only:
        return None
    text = _MARKERS[response_format(args)][2]
    ids = marker_ids(tokenizer, text)
    if ids is None:
        raise ValueError(f"--distill_answer_only: {text!r} is not a short special-token "
                         f"sequence for this tokenizer")
    return ids


def reasoning_marker_tokens(args, tokenizer) -> Optional[tuple[list[int], list[int]]]:
    """``(open, close)`` reasoning-block ids for ``--distill_skip_truncated``, or ``None``.

    ``None`` (truncation is then judged by the sampler's stop reason alone)
    when the flag is off or the tokenizer has no such special tokens (a
    non-thinking model family).
    """
    if not getattr(args, "distill_skip_truncated", False):
        return None
    open_text, close_text, _ = _MARKERS[response_format(args)]
    opened, closed = marker_ids(tokenizer, open_text), marker_ids(tokenizer, close_text)
    if opened is None or closed is None:
        logger.info("--distill_skip_truncated: %r / %r are not special tokens for this "
                    "tokenizer; skipping on the sampler's stop reason only.",
                    open_text, close_text)
        return None
    return opened, closed


def think_end_marker_tokens(args, tokenizer) -> Optional[list[int]]:
    """Answer-marker ids for the ``distill/adv_at_think_end`` diagnostic (``None`` if absent)."""
    return marker_ids(tokenizer, _MARKERS[response_format(args)][2])


async def make_advantage_fn(*, args, backend, tokenizer, template_fn) -> DistillAdvantageFn:
    """``advantage_fn_factory`` for :func:`rl.train.run_async`: open the teacher, wire the context."""
    if args.distill_method == "opsd" and args.env_type == "gsm8k" and not cfg(args, "dataset_path"):
        logger.warning("OPSD on the builtin GSM8K subset: its 'answer' field is the "
                       "bare number, so the privileged context is only the final "
                       "answer. Use data/gsm8k_train.jsonl (tools/download_gsm8k.py) "
                       "for worked solutions.")
    teacher = await make_teacher(args, backend, tokenizer)
    reference = None
    try:
        context = build_context(args, tokenizer=tokenizer, template_fn=template_fn)
        if args.ref_kl_coef:
            # A never-trained adapter on the student's own base, scored with forward --
            # the same object a "forward" teacher is, so it is the student's starting policy.
            reference = await make_teacher(args, backend, tokenizer, source="forward")
    except BaseException:
        teacher.close()
        if reference is not None:
            reference.close()
        raise
    logger.info("Distillation: method=%s teacher=%s teacher_temperature=%s "
                "adv_clip=%s alpha_task=%s sdpo_lambda=%s answer_only=%s "
                "skip_truncated=%s adv_norm=%s", args.distill_method, teacher.name,
                args.teacher_temperature, args.adv_clip, args.alpha_task,
                args.sdpo_lambda, args.distill_answer_only,
                args.distill_skip_truncated, args.distill_adv_norm)
    return DistillAdvantageFn(
        teacher=teacher, context=context, adv_clip=args.adv_clip,
        clip_mode=args.clip_mode,
        token_dump_dir=(os.path.join(args.log_path, "token_dump")
                        if getattr(args, "log_path", None) and args.distill_token_dump else None),
        token_dump_sequences=args.distill_token_dump,
        alpha_task=args.alpha_task, teacher_temperature=args.teacher_temperature,
        logprob_check_samples=args.logprob_check_samples,
        task_lambda=args.sdpo_lambda,
        max_seq_len=args.teacher_max_seq_len,
        answer_marker=answer_marker_tokens(args, tokenizer),
        skip_truncated=args.distill_skip_truncated,
        reasoning_markers=reasoning_marker_tokens(args, tokenizer),
        adv_norm=args.distill_adv_norm,
        stop_token_ids=stop_token_ids(args, tokenizer),
        reference=reference,
        ref_kl_coef=args.ref_kl_coef,
        think_end_marker=think_end_marker_tokens(args, tokenizer),
    )


async def run_async(args, *, env_factory=None, validation_runner=None) -> None:
    """Drive one distillation run (the RL loop with the teacher-scoring stage)."""
    await rl_train.run_async(
        args, env_factory=env_factory, validation_runner=validation_runner,
        advantage_fn_factory=make_advantage_fn,
    )


def run(args, *, env_factory=None, validation_runner=None) -> None:
    """Synchronous wrapper around :func:`run_async` for scripts and the CLI."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "run() cannot be called from a running event loop (e.g. a Jupyter "
            "notebook). Use `await run_async(...)` instead."
        )
    asyncio.run(run_async(args, env_factory=env_factory, validation_runner=validation_runner))


def main(method: str, envs: tuple[str, ...] | None = None) -> None:
    run(parse_with_config(build_parser(method, envs=envs)))
