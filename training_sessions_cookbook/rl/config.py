"""Single source of truth for training-knob defaults.

Every knob that is BOTH registered as a CLI flag and read back at runtime with
a fallback lives here. The parser registers flags with these values, and
:func:`cfg` reads them back, so the CLI default and the runtime fallback can
never diverge.

Why this module exists: the runtime used to read knobs as
``getattr(args, "name", <hand-typed fallback>)`` at ~40 call sites, and several
fallbacks had silently forked from the argparse defaults (``num_rollout_workers``
was 4 on the CLI but 8 at six runtime sites, ``code_timeout`` 10 vs 6,
``val_at_start`` True vs False, ``max_tokens`` 2048 vs None). Which value a run
actually used depended on which code path read the knob first - the worst kind
of configuration bug, invisible until two paths disagree.

The fallbacks are still needed at all because environment flags are
recipe-gated: ``build_parser(envs=("gsm8k",))`` does not register code_rl's
flags, yet shared helpers (validation, dataset loading) probe code_rl knobs on
whatever namespace they were handed. :func:`cfg` keeps that tolerance while
pinning the fallback to the one canonical default.

This module deliberately has no imports from the rest of the package (a leaf),
so both the parser and every runtime consumer can use it without cycles.
"""

from __future__ import annotations

from typing import Any

# Canonical defaults, alphabetical. The values here ARE the argparse defaults;
# ``build_parser`` registers flags from this table.
DEFAULTS: dict[str, Any] = {
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "adam_epsilon": 1e-8,
    "advantage_mode": "grouped",
    "answer_format": "hash",
    "backend": "service",
    "clip_high_threshold": None,
    "clip_low_threshold": None,
    "code_timeout": 10,
    "context_overflow_reward": -0.1,
    "dataset_path": None,
    "env_type": "gsm8k",
    "format_coef": 0.1,
    "ifeval_constraints": "all",
    "ifeval_reward": "strict",
    "ifeval_train_dataset": "allenai/IF_multi_constraints_upto5",
    "ifeval_val": "none",
    "init_from_checkpoint": None,
    "kl_coef": 0.0,
    "log_every": 10,
    "max_budget_usd": None,
    "max_inflight_rollouts": None,
    "max_prompts": None,
    "max_steps_off_policy": 0,
    "max_tokens": 2048,
    #: Ceiling on ONE forward_backward request's serialized DatumList, in bytes,
    #: so a sub-batch cannot outgrow the service's 11 MB limit as responses
    #: lengthen during training. Kept under the SDK's own 10 MB chunk budget as
    #: well, because that budget is applied to an estimate that runs ~1.25x low
    #: on RL datums (see _split_by_byte_budget in loops.py). 0 disables the
    #: split. Gradient accumulation makes it invisible to the math.
    "max_fb_request_bytes": 8_000_000,
    "max_trajectory_tokens": 32768,
    #: Merge a multi-turn episode's turns into one training sequence when each turn's
    #: observation extends the previous one by appending (see rl_datum_fields_merged).
    #: Off by default: it changes nothing for single-turn envs and everything for agentic ones.
    "merge_turns": False,
    "mlflow_traces_per_step": 0,
    "fb_stream_chunks": 4,
    "pilot_samples": 0,
    # Groups whose advantage stage (OPD teacher scoring) may run at once in the
    # streamed loop. 0 = one at a time (the historical behaviour).
    "advantage_concurrency": 0,
    "num_rollout_workers": 4,
    "record_trajectories": False,
    "region": "us-west-2",
    "rolling_save_every": 10,
    "sampling_seed": None,
    "save_weights_at_end": False,
    "seed": 0,
    "stale_policy": "drop",
    "stop": None,
    "task_offset": 0,
    #: Prompts of the training stream to skip before the first batch. A resumed run passes
    #: (absolute start step x batch_size) so it continues past the prompts it already used.
    "data_start_index": 0,
    #: Reward that replaces the grade of a response the sampler cut at --max_tokens. None = off,
    #: which grades a truncated response on whatever text came back. Honoured by math and ifeval.
    "truncation_reward": None,
    "top_k": None,
    "top_p": None,
    "training_session_name": None,
    "val_at_start": True,
    "val_code_split": "none",
    "val_dataset_path": None,
    "val_max_prompts": None,
    "val_temperature": None,
    "val_top_p": None,
    "val_samples_per_prompt": 1,
    #: Score a validation sample that hit --max_tokens as 0 instead of grading its partial
    #: text. A truncated reasoning response has no answer, and grading it anyway credits
    #: "contains X" constraints the reasoning satisfies by accident (IFEval, 2026-11-19).
    "val_truncated_zero": True,
    "warmup_steps": 0,
}


def cfg(args: Any, name: str) -> Any:
    """Read knob ``name`` from ``args``, falling back to its canonical default.

    The only sanctioned replacement for ``getattr(args, name, <literal>)``:
    the fallback comes from :data:`DEFAULTS`, so it is always the same value
    the CLI would have supplied. Unknown names raise ``KeyError`` immediately -
    a typo in a knob name is a bug, not a knob that happens to be unset.
    """
    if name not in DEFAULTS:
        raise KeyError(
            f"unknown config knob {name!r}; add it to rl.config.DEFAULTS "
            "if it is a real knob"
        )
    return getattr(args, name, DEFAULTS[name])


def default(name: str) -> Any:
    """The canonical default for ``name``, for ``add_argument(default=...)``."""
    if name not in DEFAULTS:
        raise KeyError(f"unknown config knob {name!r}")
    return DEFAULTS[name]
