"""Pluggable RL environment package.

Environments are looked up by name in a registry. The built-ins (GSM8K, code
RL, IFEval) are registered below; add your own with :func:`register_env` and
the whole training loop -- rollouts, advantages, off-by-k, metrics,
checkpointing -- works unchanged::

    from training_sessions_cookbook.rl import envs

    class MyEnv:                      # implements the Env protocol (base.py)
        ...

    envs.register_env("my_task", lambda args: (lambda: MyEnv(args.dataset_path)))
    # now: build_parser(envs=("my_task",)) / --env_type my_task

Held-out validation for a custom env needs no ValidationRunner changes. Two
optional registry hooks plug it in (see :func:`register_env`):

* ``val_dataset_builder(args) -> list[dict] | None``: the validation rows,
  used when ``--val_dataset_path`` is unset (``None`` = no validation);
* ``val_score(row, response_text, args) -> float``: the validation score of
  one sampled response (1.0 = correct; ``val/accuracy`` counts 1.0s).

ValidationRunner builds each validation prompt from a fresh env instance
(``assign_problem(row["question"], row["answer"])`` + ``reset()``, exactly like
a training rollout), samples ``--val_samples_per_prompt`` responses, and scores
each with ``val_score`` (or, when unset, the env's own ``step()`` reward).

Concrete env modules and their heavy dependencies (``datasets``, ``aiohttp``,
...) are imported lazily inside the built-in factory builders, so importing
this package, or building a parser, never pulls in the optional
``code-rl`` extras.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from .base import Env, Message, ToolCall, Transition
from ..config import cfg
from ..runstate import set_shared_dataset, shared_dataset

__all__ = [
    "Env",
    "Message",
    "ToolCall",
    "Transition",
    "get_env_factory",
    "register_env",
    "registered_envs",
    "env_cli_args",
    "env_val_dataset_builder",
    "env_val_score",
]


@dataclass(frozen=True)
class _EnvSpec:
    #: (args) -> zero-arg factory producing fresh Env instances.
    factory_builder: Callable[[object], Callable[[], "Env"]]
    #: Optional (parser) -> None hook adding this env's CLI flags.
    add_cli_args: Optional[Callable] = None
    #: Optional (args) -> list[row] | None building the validation rows.
    val_dataset_builder: Optional[Callable] = None
    #: Optional (row, response_text, args) -> float validation score.
    val_score: Optional[Callable] = None


_REGISTRY: dict[str, _EnvSpec] = {}


def register_env(name: str, factory_builder, add_cli_args=None, *,
                 val_dataset_builder=None, val_score=None) -> None:
    """Register an environment under ``name`` (becomes a valid ``--env_type``).

    Args:
        name: The ``--env_type`` value selecting this environment.
        factory_builder: ``(args) -> factory`` where ``factory()`` returns a
            fresh object implementing the :class:`~.base.Env` protocol. Read
            any flags you need off ``args``.
        add_cli_args: Optional ``(parser) -> None`` adding the environment's
            own CLI flags; included when a parser is built with this env.
        val_dataset_builder: Optional ``(args) -> list[dict] | None``
            returning the held-out validation rows (``{"question", "answer",
            ...}``); used when ``--val_dataset_path`` is unset.
        val_score: Optional ``(row, response_text, args) -> float`` scoring
            one validation response; defaults to the env's ``step()`` reward.
    """
    _REGISTRY[name] = _EnvSpec(factory_builder, add_cli_args,
                               val_dataset_builder, val_score)


def registered_envs() -> tuple[str, ...]:
    """Names of all registered environments (built-ins + custom)."""
    return tuple(_REGISTRY)


def env_cli_args(name: str):
    """The env's CLI hook, or ``None``. Raises ``ValueError`` when unknown."""
    if name not in _REGISTRY:
        raise ValueError(
            f"unknown env_type: {name!r} (registered: {sorted(_REGISTRY)})"
        )
    return _REGISTRY[name].add_cli_args


def env_val_dataset_builder(name: str):
    """The env's ``val_dataset_builder`` hook, or ``None`` (also for unknown names)."""
    spec = _REGISTRY.get(name)
    return spec.val_dataset_builder if spec else None


def env_val_score(name: str):
    """The env's ``val_score`` hook, or ``None`` (also for unknown names)."""
    spec = _REGISTRY.get(name)
    return spec.val_score if spec else None


def get_env_factory(env_type: str, args) -> Callable[[], "Env"]:
    """Resolve an ``env_type`` string to a zero-arg env factory callable.

    Args:
        env_type: The ``--env_type`` value selecting the environment.
        args: The parsed CLI args namespace; env factories read the flags
            they need off of it (e.g. ``args.max_turns``).

    Returns:
        A zero-argument callable that constructs a fresh ``Env`` instance.

    Raises:
        ValueError: If ``env_type`` is not registered.
    """
    if env_type not in _REGISTRY:
        raise ValueError(
            f"unknown env_type: {env_type!r} (registered: {sorted(_REGISTRY)})"
        )
    return _REGISTRY[env_type].factory_builder(args)


def eval_only(args) -> bool:
    """True when this env is being built purely to SCORE pre-supplied prompts.

    ``eval/checkpoints.py`` builds an env factory to reuse the env's grader and its
    observation formatting, but supplies the prompts itself from the validation set
    and never samples the env's own training dataset.  Loading that training split
    anyway is not merely wasteful: it makes evaluation *impossible* wherever the
    training file is absent, which is the normal case on an eval host that only ever
    needed the benchmark.  Three builders did exactly that, and each failed
    differently on the retention suite (2026-12-10):

      * ``math`` -> ``FileNotFoundError: .../math/skywork_or1_math.jsonl not found``
      * ``mcq``  -> ``ValueError: --env_type mcq needs --mcq_train_path``
      * ``sciknoweval`` -> would read the train split for the same non-reason

    ``eval/checkpoints.py`` already signalled the intent by calling
    ``set_shared_dataset(args, [])`` immediately before ``get_env_factory``, but the
    builders overwrote that with the training rows.  An empty shared dataset is not
    a usable signal on its own because it is indistinguishable from "not set yet",
    so the eval path sets this flag explicitly.

    Training is unaffected: nothing on the train path sets ``env_eval_only``, so the
    guarded branches behave exactly as before for every recipe.
    """
    return bool(getattr(args, "env_eval_only", False))


# ---------------------------------------------------------------------------
# Built-ins. Factory builders import their env modules lazily; the CLI hooks
# are defined here (stdlib only) so parser construction stays dependency-light.
# ---------------------------------------------------------------------------


def _gsm8k_factory_builder(args):
    from .gsm8k import GSM8KMultiTurnEnv

    return lambda: GSM8KMultiTurnEnv(
        max_turns=args.max_turns,
        dataset=shared_dataset(args),
        answer_format=cfg(args, "answer_format"),
    )


def _gsm8k_cli_args(parser) -> None:
    g = parser.add_argument_group("gsm8k")
    g.add_argument(
        "--answer_format",
        choices=["hash", "boxed", "tagged", "the_answer_is", "auto"],
        default="hash",
        help="GSM8K answer-format knob (controls both the instruction text "
             "appended to the user prompt and the reward extractor's regex "
             "set). `hash` is the default: "
             '"output the final answer after \\"####\\"" + regex `#### N`. '
             "`boxed`/`tagged`/`the_answer_is` instruct the model to use a "
             "different marker. `auto` drops the format hint from the prompt "
             "and lets the extractor try every known marker. Two runs that "
             "differ only in --answer_format are NOT directly comparable on "
             "reward (different task contract), but accuracy is.",
    )


def _code_rl_factory_builder(args):
    from .code_rl import build_code_rl_env_factory

    return build_code_rl_env_factory(args)


def _code_rl_cli_args(parser) -> None:
    # Consumed by build_code_rl_env_factory via getattr.
    g = parser.add_argument_group("code_rl")
    g.add_argument("--code_timeout", type=int, default=10)
    g.add_argument("--format_coef", type=float, default=0.1)
    g.add_argument("--context_overflow_reward", type=float, default=-0.1)
    g.add_argument("--max_trajectory_tokens", type=int, default=32768)
    g.add_argument("--seed", type=int, default=0)


# Instruction following (rl/envs/ifeval.py): IFTrain prompts, IFEval-checked.
def _ifeval_factory_builder(args):
    from .ifeval import build_ifeval_env_factory

    return build_ifeval_env_factory(args)


def _ifeval_val_dataset(args):
    from .ifeval import build_ifeval_val_dataset

    return build_ifeval_val_dataset(args)


def _ifeval_val_score(row, response_text, args):
    from .ifeval import ifeval_val_reward

    return ifeval_val_reward(row, response_text, args)


def _ifeval_cli_args(parser) -> None:
    from ..config import default as default_knob

    g = parser.add_argument_group("ifeval")
    g.add_argument("--ifeval_train_dataset", default=default_knob("ifeval_train_dataset"),
                   help="HF dataset of instruction-following training prompts "
                        "(IFTrain shape: messages + ground_truth). Ignored when "
                        "--dataset_path is set (a local IFTrain / IFEval-shaped file).")
    g.add_argument("--ifeval_reward", choices=["strict", "fraction"],
                   default=default_knob("ifeval_reward"),
                   help="'strict': 1 when every constraint is satisfied, else 0. "
                        "'fraction': the fraction of constraints satisfied.")
    g.add_argument("--ifeval_constraints", choices=["all", "any"],
                   default=default_knob("ifeval_constraints"),
                   help="Keep training rows whose constraints are 'all' IFEval "
                        "types (checkable), or 'any': rows with at least one, "
                        "scored on the checkable ones only.")
    g.add_argument("--ifeval_val", choices=["none", "ifeval"],
                   default=default_knob("ifeval_val"),
                   help="Validation rows when --val_dataset_path is unset: "
                        "'ifeval' = google/IFEval (541 prompts; val/accuracy = "
                        "prompt-level strict accuracy), or 'none'.")


register_env("gsm8k", _gsm8k_factory_builder, _gsm8k_cli_args)
register_env("ifeval", _ifeval_factory_builder, _ifeval_cli_args,
             val_dataset_builder=_ifeval_val_dataset,
             val_score=_ifeval_val_score)
register_env("code_rl", _code_rl_factory_builder, _code_rl_cli_args)


# Competition math (rl/envs/competition_math.py): Skywork-OR1 train,
# AIME 2024-2026 validation, read from local files (tools/download_math_data.py).
def _math_factory_builder(args):
    from .competition_math import MathEnv, train_rows_from_args

    # Like sciknoweval: replace the shared dataset (the builtin GSM8K subset
    # when --dataset_path is unset) with the math training rows; a
    # --dataset_path file (e.g. a pass-rate-filtered subset) is normalised.
    set_shared_dataset(args, train_rows_from_args(args, shared_dataset(args)))
    dataset = shared_dataset(args)
    from ..config import cfg

    return lambda: MathEnv(dataset=dataset, grader=args.math_grader,
                           format_penalty=args.math_format_penalty,
                           truncation_reward=cfg(args, "truncation_reward"))


def _math_val_dataset(args):
    from .competition_math import val_rows_from_args

    return val_rows_from_args(args)


def _math_val_score(row, response_text, args):
    from .competition_math import math_val_score

    return math_val_score(row, response_text, args)


def _math_cli_args(parser) -> None:
    g = parser.add_argument_group("math")
    g.add_argument("--math_data_dir", default=None,
                   help="Directory of the normalised math files written by "
                        "tools/download_math_data.py (default: $MATH_DATA_DIR, else "
                        "~/.cache/math_data).")
    g.add_argument("--math_train_set", choices=["skywork"], default="skywork",
                   help="Training problems when --dataset_path is unset: 'skywork' = "
                        "Skywork-OR1-RL-Data math (LaTeX answers, STILL-3 rows dropped), "
                        "deduplicated.")
    g.add_argument("--math_val", default="aime24,aime25,aime26",
                   help="Comma-separated validation sets when --val_dataset_path is "
                        "unset (aime24, aime25, aime26; pooled, with per-set "
                        "val/accuracy/<set>), or 'none'. AIME 2026 I-1 is excluded.")
    g.add_argument("--math_grader", choices=["auto", "builtin", "math_verify"],
                   default="auto",
                   help="Answer check (rl/envs/math_grader.py). 'auto': exact numeric "
                        "comparison for numeric gold answers (AIME), math_verify "
                        "for LaTeX answers when it is installed; 'builtin': never "
                        "math_verify; 'math_verify': always (must be installed).")
    g.add_argument("--math_format_penalty", type=float, default=0.0,
                   help="Reward for a response with no extractable final answer is "
                        "-penalty (default 0: same as a wrong answer).")
    # --truncation_reward lives in train.py's shared "rollout" group: more than one env honours it
    # now (math and ifeval), and a second definition here would be a duplicate-option error for
    # any entry point that selects both.


register_env("math", _math_factory_builder, _math_cli_args,
             val_dataset_builder=_math_val_dataset,
             val_score=_math_val_score)
