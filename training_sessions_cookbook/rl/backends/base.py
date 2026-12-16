"""The :class:`TrainingBackend` contract behind the service backend.

The training loop (``run_training`` in ``rl/train.py``) is written once against
this protocol so it stays ignorant of the concrete SDK. Everything specific to
the "SageMaker Training Sessions service" is expressed as a method here:

* **prompt / params shaping**: ``wrap_prompt`` and ``make_sampling_params``
  turn plain ``list[int]`` tokens and scalar knobs into whatever the backend's
  sampling client expects. The loop's rollout coroutines stay ignorant of the
  concrete SDK types.
* **sampler refresh**: ``refresh_sampler(step)`` snapshots the current policy
  weights and returns the ``sampling_client`` rollouts should use. The service
  saves a (non-merged) checkpoint, EXPLICITLY binds it to the session's
  sampling path, and returns a client whose requests carry the checkpoint ARN
  (an ARN-less request samples the base model - relying on implicit binding
  silently froze the sampler at base weights; see ServiceBackend.refresh_sampler).
* **datum construction**: ``build_datum`` produces the backend-native training
  datum from a rollout ``Transition``.
* **optimization**: ``train_step`` runs the pipelined forward/backward +
  optimizer step and returns the trainer metrics for the step.
* **checkpoint clients + deploy**: ``training_client`` / ``service_client`` feed the loop's checkpoint manager;

The sampling-result contract the loop relies on: the loop calls
``await backend.sample_async(sampling_client, prompt, num_samples=, sampling_params=)``
and the returned result must expose ``.sequences[i].tokens`` and
``.sequences[i].logprobs``. ``sample_async`` submits without blocking the event
loop and awaits the result off-loop so many rollouts stay in-flight at once
(the service backend uses the SDK's ``sample_async`` submit/await split).
"""

from __future__ import annotations

import os
from typing import Any, Optional, Protocol, runtime_checkable

from ..config import cfg


def resolve_sampling_extras(args: Any) -> dict:
    """Resolve the optional top_p / top_k / stop sampling knobs off ``args``.

    Returns a dict with only the keys the user explicitly set (``--top_p``,
    ``--top_k``, ``--stop``); an unset flag is omitted entirely so the backend
    keeps its historical behavior byte-for-byte (service omits them and inherits
    the server default). ``--stop`` is a comma-separated string on the CLI and
    is split into a ``list[str]`` here; empty segments are dropped.
    """
    extras: dict = {}
    top_p = cfg(args, "top_p")
    if top_p is not None:
        extras["top_p"] = float(top_p)
    top_k = cfg(args, "top_k")
    if top_k is not None:
        extras["top_k"] = int(top_k)
    stop = cfg(args, "stop")
    if stop is not None:
        seqs = [s for s in str(stop).split(",") if s]
        if seqs:
            extras["stop"] = seqs
    return extras


def build_loss_fn_config(args: Any) -> Optional[dict]:
    """Build the SDK ``loss_fn_config`` dict from CLI clip-threshold args.

    Reads ``--clip_low_threshold`` / ``--clip_high_threshold`` off ``args`` and
    returns the dict the SDK loss expects (keys ``clip_low_threshold`` /
    ``clip_high_threshold``, absolute IS ratio bounds converted to the
    server's own epsilon parameters). Returns ``None`` when NEITHER is set, so the backend
    passes ``loss_fn_config=None`` and reproduces the historical default-clip
    behavior byte-for-byte, the plumbing is inert unless a threshold is
    explicitly provided. Only the keys that are set are included, so you can pin
    just one bound. Applies to ``ppo`` and ``cispo``; ignored by
    ``importance_sampling`` (unclipped) on the SDK side.
    """
    low = cfg(args, "clip_low_threshold")
    high = cfg(args, "clip_high_threshold")
    if low is None and high is None:
        return None
    config: dict = {}
    if low is not None:
        config["clip_low_threshold"] = float(low)
    if high is not None:
        config["clip_high_threshold"] = float(high)
    return config


def rl_datum_fields(transition: Any) -> dict:
    """The shifted per-token training fields for one rollout transition.

    Slicing: ``tokens = obs + act``, ``input = tokens[:-1]``,
    ``target = tokens[1:]``, with per-token ``weights`` / ``logprobs`` /
    ``advantages`` zero over the ``obs_n - 1`` prompt positions and active over
    the response. ``transition.advantage`` is either a scalar (broadcast over
    the response) or a per-token list aligned with ``act_tokens``. Returns a
    dict with keys ``input_tokens``, ``target_tokens``, ``weights``,
    ``logprobs``, ``advantages`` (all the same length); each backend wraps
    them in its own datum type.
    """
    obs_n = len(transition.obs_tokens)
    act_n = len(transition.act_tokens)
    assert act_n > 0, "empty action segment cannot be trained on"

    ob_len_m1 = obs_n - 1
    tokens = transition.obs_tokens + transition.act_tokens
    input_tokens = tokens[:-1]
    target_tokens = tokens[1:]

    resp_n = len(input_tokens) - ob_len_m1
    logprobs_seq = [0.0] * ob_len_m1 + list(transition.act_logprobs)
    # A scalar advantage is broadcast over the response (RL); a per-token
    # list (on-policy distillation) is placed position-for-position.
    if isinstance(transition.advantage, (list, tuple)):
        assert len(transition.advantage) == act_n, (
            f"per-token advantage has {len(transition.advantage)} values "
            f"for {act_n} action tokens"
        )
        response_advantages = [float(a) for a in transition.advantage]
    else:
        response_advantages = [transition.advantage] * resp_n
    advantages_seq = [0.0] * ob_len_m1 + response_advantages
    weights = [0.0] * ob_len_m1 + [1.0] * resp_n

    seq_len = len(input_tokens)
    assert (
        len(target_tokens) == len(logprobs_seq) == len(advantages_seq)
        == len(weights) == seq_len
    )
    return {
        "input_tokens": input_tokens,
        "target_tokens": target_tokens,
        "weights": weights,
        "logprobs": logprobs_seq,
        "advantages": advantages_seq,
    }


def _is_prefix(seq: list, candidate: list) -> bool:
    """Whether ``seq`` is a prefix of ``candidate``."""
    return len(seq) <= len(candidate) and seq == candidate[: len(seq)]


def rl_datum_fields_merged(episode: "list[Any]", max_sequence_length: int) -> "list[dict]":
    """One episode -> as few training sequences as the extension property allows.

    A multi-turn rollout produces one transition per turn, and turn *n*'s observation
    *contains* turns 1..n-1 as a prefix: the conversation grows by appending. Training each
    transition separately therefore re-runs forward and backward over every earlier prefix, so
    prompt compute grows with the square of the episode length while the training signal grows
    linearly. Measured on MigrationBench (39 turns/episode): 57.4M tokens through the trainer per
    step to place a loss on 568K action tokens - a 100:1 ratio, against ~1:1 for a single-turn
    run, and ~50 minutes per step.

    Merging exploits that prefix structure. Each turn contributes only its newly revealed
    observation suffix plus its action tokens, so the whole episode becomes ONE sequence whose
    per-token ``weights`` are ``0.0`` on observation positions (initial prompt, tool results)
    and ``1.0`` on model-action positions. The loss denominator counts only action positions, so
    the gradient is unchanged; what changes is that the prefix is encoded once.

    Two cases need care, and both are handled:

    * **The extension property breaks.** Context compaction or thinking-stripping can make turn
      *n*'s observation NOT a continuation of what came before. Merging blindly would train on a
      sequence the model never saw, so the accumulator is flushed and a fresh one started.
    * **The budget would be exceeded.** If appending a turn would push the accumulator past
      ``max_sequence_length``, flush first and restart with that turn's full observation - so a
      turn's action tokens always land in some datum rather than being silently cut from the
      tail.

    Returns a list of field dicts shaped exactly like :func:`rl_datum_fields`, so a backend wraps
    them with the same code. A sequence with no trainable position is dropped.
    """
    out: list[dict] = []
    seq: list[int] = []
    lp: list[float] = []
    adv: list[float] = []
    wt: list[float] = []

    def flush() -> None:
        nonlocal seq, lp, adv, wt
        # Need two tokens to form one next-token pair, and at least one trainable position.
        if len(seq) >= 2 and any(wt[1:]):
            fields = {
                "input_tokens": seq[:-1],
                "target_tokens": seq[1:],
                "weights": wt[1:],
                "logprobs": lp[1:],
                "advantages": adv[1:],
            }
            if len(fields["input_tokens"]) > max_sequence_length:
                # Keep the tail: the most recent turns carry the action tokens.
                for k in fields:
                    fields[k] = fields[k][-max_sequence_length:]
            n = len(fields["input_tokens"])
            assert all(len(v) == n for v in fields.values())
            if any(fields["weights"]):
                out.append(fields)
        seq, lp, adv, wt = [], [], [], []

    for tr in episode:
        obs, act = list(tr.obs_tokens), list(tr.act_tokens)
        assert len(act) == len(tr.act_logprobs), (
            f"action/logprob mismatch: {len(act)} tokens vs {len(tr.act_logprobs)} logprobs")
        if not act:
            continue
        if not seq:
            delta = obs
        elif _is_prefix(seq, obs):
            delta = obs[len(seq):]
        else:
            flush()            # extension property broke
            delta = obs
        if seq and len(seq) + len(delta) + len(act) > max_sequence_length:
            flush()            # would overflow the budget
            delta = obs
        if isinstance(tr.advantage, (list, tuple)):
            assert len(tr.advantage) == len(act), (
                f"per-token advantage has {len(tr.advantage)} values for {len(act)} action tokens")
            act_adv = [float(a) for a in tr.advantage]
        else:
            act_adv = [float(tr.advantage)] * len(act)
        seq.extend(delta); lp.extend([0.0] * len(delta))
        adv.extend([0.0] * len(delta)); wt.extend([0.0] * len(delta))
        seq.extend(act); lp.extend(list(tr.act_logprobs))
        adv.extend(act_adv); wt.extend([1.0] * len(act))
    flush()
    return out


def _resolve_op_timeout(env_var: str = "OP_TIMEOUT_SECONDS") -> float | None:
    """Read the per-operation wait ceiling from the environment.

    ``None`` (the default) means wait for the service. That is deliberate: the
    service already bounds the work, and a client ceiling below the service's own
    envelope turns *slow* into *dead* without reclaiming anything.

    * A training operation is bounded per attempt by the session manager
      (10 minutes for ``forward_backward``, 5 for ``optim_step`` and
      ``save_weights``) and retried a few times, so a genuinely stuck operation
      comes back ``Failed`` on its own. Giving up sooner is strictly worse:
      operations execute in sequence order, so the only thing a client-side
      expiry can do is end the session, and the abandoned operation keeps
      running on the engine regardless.
    * A sample request has no per-request service ceiling; the session's own
      lifetime is the outer bound. Waiting therefore trades a fast local signal
      for not discarding a rollout that is merely queued behind other tenants.

    Set ``OP_TIMEOUT_SECONDS`` to a positive number of seconds to restore a
    ceiling (useful when a run should fail rather than sit in a queue); ``0``,
    an empty value, or ``none`` keep the wait unbounded.
    """
    raw = os.environ.get(env_var, "").strip()
    if not raw or raw.lower() == "none":
        return None
    value = float(raw)
    return value if value > 0 else None


def _resolve_class_timeout(env_var: str) -> float | None:
    """Per-class ceiling: the class-specific env var wins, else the shared one.

    Training operations and sample requests have different waiting economics
    (see :func:`_resolve_op_timeout`): training ops are bounded per attempt by
    the session manager so a client ceiling mostly turns *slow* into *dead*,
    while sample requests can legitimately queue behind other tenants for a
    long time. ``TRAIN_OP_TIMEOUT_SECONDS`` / ``SAMPLE_OP_TIMEOUT_SECONDS``
    override per class; ``OP_TIMEOUT_SECONDS`` is the shared fallback for both.

    Called at BACKEND CONSTRUCTION, not at import: resolving env at import
    froze the values for the process lifetime (an env change after import
    silently did nothing) and forced tests to reload the module to exercise
    different settings.
    """
    if os.environ.get(env_var, "").strip():
        return _resolve_op_timeout(env_var)
    return _resolve_op_timeout("OP_TIMEOUT_SECONDS")


#: Sentinel distinguishing "not passed" from an explicit ``None``. ``None`` is
#: a meaningful timeout value (unbounded), so it cannot double as "use the env
#: default": a caller must be able to request unbounded waits even when
#: ``OP_TIMEOUT_SECONDS`` is set in the environment.
_UNSET: object = object()


@runtime_checkable
class TrainingBackend(Protocol):
    """Backend-specific operations behind the shared RL training loop.

    Concrete implementation: :class:`backends.service.ServiceBackend`. Construct
    via :func:`backends.make_backend`, which calls the class's ``create(args)``
    factory.
    """

    #: The tokenizer fetched from the training client. Must expose
    #: ``.encode(str) -> list[int]`` and ``.decode(list[int]) -> str``.
    tokenizer: Any

    # --- prompt / sampling-params shaping ---------------------------------

    def wrap_prompt(self, tokens: list[int]) -> Any:
        """Wrap raw token IDs into the sampling client's prompt type.

        Service: the token list is passed through (the PySDK sampling wrapper
        accepts a bare list).
        """
        ...

    def make_sampling_params(
        self, *, max_tokens: int, temperature: float, seed: Optional[int] = None
    ) -> Any:
        """Build the backend-native ``SamplingParams`` for a rollout.

        ``seed`` (when not None) requests reproducible generation for this
        request; the wire API documents it as ``samplingParams.seed``. Callers that
        want distinct-but-deterministic rollouts (e.g. GRPO's K responses per
        prompt) must pass a DIFFERENT seed per rollout; a shared seed would
        collapse a group to K identical responses. Backends pass the field
        defensively (dropped with a warning on SDK builds that lack it).
        """
        ...

    async def sample_async(
        self,
        sampling_client: Any,
        prompt: Any,
        *,
        num_samples: int = 1,
        sampling_params: Any,
    ) -> Any:
        """Sample from ``sampling_client`` without blocking the event loop.

        The backend implements this with its most concurrent-friendly path so
        ``--num_rollout_workers`` requests can be genuinely in-flight at once.
        The service backend submits via the SDK's ``sample_async`` (fires the
        request on the loop, cheaply) then awaits the operation's blocking
        The returned result must expose ``.sequences[i].tokens`` and
        ``.sequences[i].logprobs``. Implementations must not block the event
        loop: submission and waiting go through the SDK's async API, with the
        wait governed by the backend's train-class ceiling (unbounded by
        default for the service backend).
        """
        ...

    # --- sampler lifecycle -------------------------------------------------

    def refresh_sampler(self, step: int) -> Any:
        """Snapshot current weights and return the sampling client to use now.

        Called by the loop on every ``--refresh_every`` step (and at
        ``--val_at_start``). The returned object is what rollout coroutines
        call ``.sample(...)`` on. The service backend returns a client bound to
        the freshly saved checkpoint (save + explicit bind); callers must use
        the RETURNED client, not a cached one.
        """
        ...

    async def refresh_sampler_async(self, step: int) -> Any:
        """Non-blocking twin of :meth:`refresh_sampler` for the off-by-k loop.

        Identical result to :meth:`refresh_sampler` (snapshot the current
        weights, return the sampling client to roll out against), but the
        blocking work, the sampler weight-save, goes through the SDK's async
        API so the event loop stays free and concurrent rollout workers keep
        generating during a refresh. The strict serial loop
        (``run_training``) still calls the sync :meth:`refresh_sampler`; only
        the overlapped ``run_training_async`` (``--max_steps_off_policy > 0``)
        awaits this. The default Protocol-level implementation just offloads the
        sync method, which is correct for any backend whose refresh is
        thread-safe to run off-loop; backends may override for a finer split.
        """
        ...

    # --- training ----------------------------------------------------------

    def build_datum(self, transition: Any, *, temperature: float) -> Any:
        """Build one backend-native training datum from a rollout transition."""
        ...

    # --- optional streaming protocol (--fb_stream_chunks) -------------------
    #
    # Backends MAY additionally implement:
    #
    #   async def submit_forward_backward(self, datums, *, loss_name) -> op
    #   async def finish_train_step(self, fb_ops, *, learning_rate, beta1,
    #                               beta2, eps) -> result   # same shape as train_step
    #
    # When both exist, the on-policy loop with --fb_stream_chunks N submits
    # forward_backward sub-batches while rollouts are still generating
    # (fire-and-forget) and settles them + optim once per step via
    # finish_train_step - overlapping training compute with sampling at
    # unchanged semantics (gradients accumulate server-side until optim).
    # The loop feature-detects via hasattr: backends without these methods
    # always get the monolithic train_step, flag or no flag.

    async def train_step(
        self,
        datums: list[Any],
        *,
        loss_name: str,
        learning_rate: float,
        beta1: float,
        beta2: float,
        eps: float,
    ) -> Any:
        """Run the forward/backward + optimizer step for one training step.

        Coroutine (``await backend.train_step(...)``). Both operations are
        submitted back-to-back (pipelined on the session) and awaited in
        submission order without blocking the event loop; every wait is
        governed by the backend's sample-class ceiling (unbounded by default for the
        service backend).

        Returns an object exposing ``.metrics`` (a ``dict[str, float]``, with
        the optim step's metrics merged over the fwd/bwd metrics), matching what
        the loop namespaces under ``train/``. Weight saves happen in
        :meth:`refresh_sampler`, never here.
        """
        ...

    # --- checkpoint / deploy ----------------------------------------------
    # Durable checkpoints are the training loop's concern (it drives a
    # ``service.checkpoint_utils.CheckpointManager``); the backend only
    # exposes the SDK clients the manager needs and records the deployable
    # package recorded on the run log.

    @property
    def build_datums_for_episode(self, episode: "list[Any]", *, temperature: float,
                                 max_sequence_length: int) -> "list[Any]":
        """Training datums for one whole episode, merging turns that extend by appending.

        Default implementation: :func:`rl_datum_fields_merged` then the backend's own wrapper.
        One sequence per episode instead of one per turn, which is what makes a long agentic
        rollout affordable - see that function for the measured 100:1 compute-to-signal ratio.
        """
        ...

    def training_client(self):
        """The SDK ``TrainingClient`` behind this backend."""
        ...

    @property
    def service_client(self):
        """The SDK ``ServiceClient`` behind this backend."""
        ...

    def note_deployable_checkpoint(self, model_package_arn) -> None:
        """Record the final deployable adapter model package for the run log."""
        ...

    def delete_session(self) -> None:
        """Delete the session (success-path teardown; stops it first if active)."""
        ...

    def close(self) -> None:
        """Release backend resources (stop/delete the session, etc.)."""
        ...
