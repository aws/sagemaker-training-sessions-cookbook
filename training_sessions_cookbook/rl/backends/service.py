"""SageMaker Training Sessions backend for the RL training loop.

Drives training through the ``sagemaker-train`` SDK
(``sagemaker.train.training_session``) against a managed training session.

Design notes:

* **Endpoints.** The SDK auto-resolves its control-plane and runtime
  endpoints; override via ``SAGEMAKER_TRAINING_SESSION_ENDPOINT`` /
  ``SAGEMAKER_TRAINING_SESSION_RUNTIME_ENDPOINT`` if needed.

* **Region consistency.** Everything (``ServiceClient(region=)``, the S3
  bucket, the model package group, and the ``base_model_arn``) must be the
  same region (default ``us-west-2``). ``create()`` validates presence of the
  required ARNs and logs the resolved region.

* **Async-native.** Training operations submit instantly (the SDK runs
  submission on a background thread) and are awaited via their futures;
  sampling uses the SDK's coroutine API directly. Waits are unbounded by
  default: the service bounds and retries the work itself, so a client-side
  ceiling would end a session that is merely queued. Set
  ``OP_TIMEOUT_SECONDS`` to restore one.

* **Sampler refresh.** ``save_weights_and_get_sampling_client`` publishes a
  non-merged adapter checkpoint, explicitly binds it to the session's sampling
  path, and returns an ARN-bound client; the loop swaps to the returned client
  each refresh (an ARN-less request samples the BASE model). The save
  happens inside :meth:`refresh_sampler` (gated by the loop's
  ``--refresh_every``) so the on/off-policy timeline follows that cadence.

* **Datum shape.** The SDK wants per-token loss inputs aligned with the
  shifted input sequence: ``tokens = obs + act``; ``input = tokens[:-1]``;
  ``target = tokens[1:]``; per-token ``weights`` / ``logprobs`` /
  ``advantages`` zero over the prompt and active over the response.

* **Deploy -> invoke.** Durable checkpoints are the training loop's concern
  (``service/checkpoint_utils.py``); the loop records the final deployable
  adapter package here via :meth:`note_deployable_checkpoint` for
  the run log records the final deployable adapter package for SageMaker
  endpoint with the trained LoRA adapter as an inference component.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import Future
from typing import Any, Optional

from sagemaker.train.training_session import AdamParams, LossFunction, SamplingParams

from training_sessions_cookbook.service import make_datum, open_session

# The timeout helpers live in base.py, so any backend can share them;
# re-exported here because callers and tests import them from this module.
from .base import (  # noqa: F401
    _UNSET,
    _resolve_class_timeout,
    _resolve_op_timeout,
    build_loss_fn_config,
    resolve_sampling_extras,
    rl_datum_fields,
    rl_datum_fields_merged,
)
from training_sessions_cookbook.service.session_watchdog import SessionWatchdog, result_with_liveness
from ..config import cfg

logger = logging.getLogger(__name__)


def _in_daemon_thread(fn, *fn_args, name: str, **fn_kwargs) -> "Future":
    """Run a BLOCKING SDK call off-thread, returning a pollable future.

    Lets :func:`result_with_liveness` guard an SDK call the service exposes
    only synchronously: the returned ``concurrent.futures.Future`` supports
    ``result(timeout=...)`` and raises a timeout-shaped error, which is all the
    watchdog needs to interleave DescribeTrainingSession polls.

    Deliberately a daemon thread rather than a ``ThreadPoolExecutor``: pool
    workers are non-daemon and joined at interpreter exit, so a call wedged
    against a dead session would stop the process from exiting *after* the
    watchdog already gave up and stopped the session. A daemon thread is left
    behind instead.
    """
    future: "Future" = Future()

    def _target() -> None:
        try:
            future.set_result(fn(*fn_args, **fn_kwargs))
        except BaseException as exc:  # noqa: BLE001 - surfaced via the future
            future.set_exception(exc)

    threading.Thread(target=_target, name=name, daemon=True).start()
    return future


class _ServiceTrainStepResult:
    """Train-step result exposing ``.metrics`` (fwd/bwd merged with optim).

    Emits the ``train/*`` metric schema the training loop namespaces (optim
    metrics merged over the fwd/bwd metrics). ``.raw`` keeps the original
    fwd/bwd result for anything else.
    """

    def __init__(self, raw: Any, metrics: dict) -> None:
        self.raw = raw
        self.metrics = metrics


class ServiceBackend:
    """:class:`~backends.base.TrainingBackend` over SageMaker Training Sessions.

    Construct via :meth:`create` (called by :func:`backends.make_backend`).
    """

    def __init__(
        self,
        *,
        args,
        svc,
        tc,
        sampling_client,
        tokenizer,
        types,
        train_op_timeout: "float | None | object" = _UNSET,
        sample_op_timeout: "float | None | object" = _UNSET,
    ) -> None:
        # Per-op-class wait ceilings, injectable for programmatic callers and
        # tests. Left unset, they resolve from the environment NOW (not at
        # import); an explicit ``None`` means unbounded regardless of the env.
        self._train_op_timeout = (
            _resolve_class_timeout("TRAIN_OP_TIMEOUT_SECONDS")
            if train_op_timeout is _UNSET
            else train_op_timeout
        )
        self._sample_op_timeout = (
            _resolve_class_timeout("SAMPLE_OP_TIMEOUT_SECONDS")
            if sample_op_timeout is _UNSET
            else sample_op_timeout
        )
        self._args = args
        self._svc = svc  # ServiceClient (control plane)
        self._tc = tc  # TrainingClient
        self._sampling_client = sampling_client  # single reused SamplingClient
        self.tokenizer = tokenizer
        self._t = types  # {SamplingParams, AdamParams, LossFunction}
        self._last_weights_model_package = None  # set via note_deployable_checkpoint
        self._session_deleted = False  # set by delete_session (makes close a no-op)
        # session-liveness watchdog (constructed lazily; see service/session_watchdog.py)
        self._watchdog = None

    # --- construction ------------------------------------------------------

    @classmethod
    def create(
        cls,
        args,
        *,
        train_op_timeout: "float | None | object" = _UNSET,
        sample_op_timeout: "float | None | object" = _UNSET,
    ) -> "ServiceBackend":
        """Open a training session and create the reused sampling client.

        Validates the required service inputs, creates a LoRA training client
        (blocks until the session is Running), fetches the tokenizer, saves
        initial sampler weights (so the session binds a sample path), and
        creates the single ``SamplingClient`` reused for the run.
        """
        cls._validate_args(args)

        types = {
            "SamplingParams": SamplingParams,
            "AdamParams": AdamParams,
            "LossFunction": LossFunction,
        }

        region = cfg(args, "region")
        session_name = (
            cfg(args, "training_session_name")
            or f"{args.run_name}-{int(time.time())}"
        )

        svc, tc, tokenizer = open_session(
            session_name=session_name,
            base_model_arn=args.base_model_arn,
            model_package_group_arn=args.model_package_group_arn,
            role_arn=args.role_arn,
            output_s3_path=args.output_s3_path,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            region=region,
            user_metadata={"run_name": str(args.run_name)},
            init_weights_arn=cfg(args, "init_from_checkpoint"),
        )

        # Resolve the train-class ceiling once, before the setup call, so the
        # initial save honours the same value (injected or env) the instance
        # will use for every later training operation.
        resolved_train_timeout = (
            _resolve_class_timeout("TRAIN_OP_TIMEOUT_SECONDS")
            if train_op_timeout is _UNSET
            else train_op_timeout
        )
        # The two paths need DIFFERENT setup calls, and must not both run.
        # `save_weights_and_get_sampling_client` performs its OWN
        # save_weights_for_sampler internally (SDK training_client.py:896), so
        # calling the standalone save first on the checkpoint path saved the
        # identical weights twice: one run registered two model package
        # versions ("initial" and "initial-bound") 13s apart, two 692 MB
        # artifacts, plus a wasted ExecuteTrainingOperation and sequence
        # number. The non-checkpoint path correctly produces one ("initial").
        #
        # If any of this fails, stop the session before re-raising: it was
        # opened above, and no backend object exists yet for the caller's
        # teardown to close, so without this the session would keep running
        # unattended.
        try:
            if cfg(args, "init_from_checkpoint"):
                # A run initialized from a checkpoint does NOT start at the base
                # model, so its step-0 client must be bound to the loaded
                # weights. This single call saves, issues the
                # loadWeightsForSampling bind, and returns the bound client.
                #
                # It is BLOCKING in the SDK (no APIFuture twin): it saves, then
                # polls GetSamplingOperationResult every 2s until the bind
                # completes, normally in a few seconds. One run appeared to take
                # 1,873s because the client machine suspended right after the
                # first poll, so the loop's own time.sleep spanned a 31-minute
                # sleep. Do not run long sessions from a machine that can
                # suspend: the session bills throughout.
                #
                # Unguarded, a session that dies inside this wait hangs create()
                # forever WHILE BILLING (no exception means the stop-on-failure
                # below never fires). Push it onto a thread so the wait can be
                # polled with DescribeTrainingSession in between. That guard
                # cannot help with a suspended client - it is suspended too -
                # but it does catch a server-side death. Note it also means
                # TRAIN_OP_TIMEOUT_SECONDS bounds this call, so leave that unset
                # (the default) unless a run should fail rather than wait.
                _t0 = time.monotonic()
                sampling_client = result_with_liveness(
                    _in_daemon_thread(tc.save_weights_and_get_sampling_client,
                                      "initial-bound", name="initial-bind"),
                    svc,
                    session_name,
                    timeout=resolved_train_timeout,
                )
                logger.info(
                    "Setup: initial save + loadWeightsForSampling bind took "
                    "%.1fs (checkpoint path)", time.monotonic() - _t0)
            else:
                # Save initial sampler weights so the session binds a sample
                # path, then create the single SamplingClient reused for the
                # whole run. Subsequent saves update the bound path and the same
                # client reflects the new policy on its next request.
                #
                # The liveness-aware wait is for the same hang-while-billing
                # reason as above. No event loop exists yet, so this polls the
                # future in slices and describes in between.
                _t0 = time.monotonic()
                result_with_liveness(
                    tc.save_weights_for_sampler("initial"),
                    svc,
                    session_name,
                    timeout=resolved_train_timeout,
                )
                logger.info("Setup: initial save_weights_for_sampler took %.1fs",
                            time.monotonic() - _t0)
                # ARN-less client = base model, which IS the correct step-0
                # policy (LoRA starts at zero delta). Every later refresh
                # returns a NEW client bound to the fresh checkpoint (see
                # refresh_sampler); this initial client is only ever used for
                # step-0 rollouts and the optional val-at-start baseline.
                sampling_client = tc.create_sampling_client()
        except BaseException:
            try:
                tc.stop()
                logger.info("Session stopped after setup failure: %s", session_name)
            except Exception as exc:
                logger.warning("Could not stop session %s after setup failure: %r",
                               session_name, exc)
            raise

        backend = cls(
            args=args,
            svc=svc,
            tc=tc,
            sampling_client=sampling_client,
            tokenizer=tokenizer,
            types=types,
            train_op_timeout=resolved_train_timeout,
            sample_op_timeout=sample_op_timeout,
        )
        backend._session_name = session_name
        return backend

    @staticmethod
    def _validate_args(args) -> None:
        required = [
            "base_model_arn",
            "role_arn",
            "model_package_group_arn",
            "output_s3_path",
        ]
        missing = [k for k in required if not getattr(args, k, None)]
        if missing:
            raise SystemExit(
                "--backend service requires: "
                + ", ".join(f"--{m}" for m in missing)
                + ".\nPass them explicitly (or via a --config JSON)."
            )

    # --- prompt / sampling-params shaping ---------------------------------

    def wrap_prompt(self, tokens: list[int]) -> Any:
        # The SDK sampling client accepts a bare token list as the prompt.
        return list(tokens)

    def make_sampling_params(
        self, *, max_tokens: int, temperature: float, seed: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> Any:
        SamplingParams = self._t["SamplingParams"]
        # Optional top_p / top_k / stop knobs. SamplingParams leaves these
        # None by default and omits them from the wire payload, so an unpinned
        # run inherits the inference server's own defaults. Pinning them (and
        # the seed) makes sampling fully reproducible.
        extras = resolve_sampling_extras(self._args)
        if top_p is not None:  # per-call override (validation sampling)
            extras["top_p"] = float(top_p)
        if seed is not None:
            extras["seed"] = seed
        return SamplingParams(max_tokens=max_tokens, temperature=temperature, **extras)

    async def sample_async(
        self,
        sampling_client: Any,
        prompt: Any,
        *,
        num_samples: int = 1,
        sampling_params: Any,
    ) -> Any:
        """Sample one rollout via the SDK's coroutine API.

        ``sample_async`` submits without blocking the event loop, so all
        concurrent rollouts reach the server and batch-fuse. The wait honours
        the sample-class ceiling (``SAMPLE_OP_TIMEOUT_SECONDS`` / ``OP_TIMEOUT_SECONDS``), unbounded by default: a sample request
        has no per-request service ceiling, so a rollout queued behind other
        tenants is waited out rather than discarded. With a ceiling configured,
        expiry raises ``TimeoutError``, which the caller treats as a failed
        rollout and drops.
        """
        return await self._await_guarded(
            asyncio.wait_for(
                sampling_client.sample_async(
                    prompt=prompt,
                    num_samples=num_samples,
                    sampling_params=sampling_params,
                ),
                self._sample_op_timeout,
            ),
            what="sample request",
        )

    # --- session liveness watchdog ------------------------------------------
    #
    # Shared implementation in service/session_watchdog.py: polls
    # DescribeTrainingSession and fails every guarded wait with the service's
    # FailureReason when the session leaves the live states, instead of
    # hanging forever on results that can never arrive.

    @property
    def watchdog(self):
        """The session-liveness watchdog (created lazily; None before first use
        or on backends without a session name, e.g. direct construction)."""
        self._ensure_watchdog()
        return self._watchdog

    def _ensure_watchdog(self) -> None:
        if self._watchdog is None:
            # Only backends opened via create() know their session name; a
            # directly-constructed backend (tests, programmatic embedding)
            # cannot poll and degrades to unguarded waits rather than crashing.
            name = getattr(self, "_session_name", None)
            if name:
                self._watchdog = SessionWatchdog(self._svc, name)

    async def _await_guarded(self, awaitable: Any, what: str) -> Any:
        self._ensure_watchdog()
        if self._watchdog is None:
            return await awaitable
        return await self._watchdog.guard(awaitable, what=what)

    # --- sampler lifecycle -------------------------------------------------

    def refresh_sampler(self, step: int) -> Any:
        """Save weights, BIND them to the sampling path, and return a bound client.

        The bind is explicit and load-bearing. ``save_weights_for_sampler``
        alone only registers a checkpoint; it does not touch the sampling
        path, and a sample request without a ``modelPackageArn`` samples the
        BASE model (the SDK's documented contract). The previous
        implementation relied on the service auto-binding each save to the
        session's sample path - the pre-GA behavior - so after the service
        change every rollout sampled frozen base weights for the whole run:
        reward pinned at the base model's level with PPO clipping against a
        never-moving behavior policy (measured: 40 flat steps on the service,
        2026-08-24). ``save_weights_and_get_sampling_client`` performs the
        save, issues the explicit ``loadWeightsForSampling`` bind, and returns
        a client whose requests carry the checkpoint ARN.

        On step 0 the initial client from :meth:`create` is returned as-is
        (sampling the base model IS the correct step-0 policy).
        """
        if step > 0:
            self._sampling_client = self._tc.save_weights_and_get_sampling_client(
                f"refresh-{step:06d}"
            )
        return self._sampling_client

    async def refresh_sampler_async(self, step: int) -> Any:
        """Non-blocking twin of :meth:`refresh_sampler` (overlapped loop).

        Same explicit save + bind + bound-client sequence (see
        :meth:`refresh_sampler` for why the bind is load-bearing); the SDK's
        async twin runs the blocking sequence on a worker thread so the event
        loop stays free and rollout workers keep sampling during the save.
        """
        if step > 0:
            self._sampling_client = await self._await_guarded(
                self._tc.save_weights_and_get_sampling_client_async(
                    f"refresh-{step:06d}"
                ),
                what=f"sampler refresh (step {step})",
            )
        return self._sampling_client

    # --- training ----------------------------------------------------------

    def build_datum(self, transition: Any, *, temperature: float) -> Any:
        """Build the SDK datum dict for one rollout transition.

        Slicing: ``tokens = obs + act``, ``input = tokens[:-1]``,
        ``target = tokens[1:]``, with per-token ``weights`` / ``logprobs`` /
        ``advantages`` zero over the ``obs_n - 1`` prompt positions and active
        over the response. ``transition.advantage`` is either a scalar
        (broadcast over the response) or a per-token list aligned with
        ``act_tokens``. ``temperature`` is accepted for signature parity and
        not sent; the recipes sample at the recommended temperature 1.0.
        """
        return self._datum_from_fields(rl_datum_fields(transition))

    def _datum_from_fields(self, f: dict) -> Any:
        """A service ``Datum`` from pre-sliced per-token fields."""
        return make_datum(
            f["input_tokens"],
            f["target_tokens"],
            f["weights"],
            logprobs=f["logprobs"],
            advantages=f["advantages"],
        )

    def build_datums_for_episode(self, episode: "list[Any]", *, temperature: float,
                                 max_sequence_length: int) -> "list[Any]":
        """Datums for a whole episode, merging turns that extend by appending.

        See :func:`base.rl_datum_fields_merged`.
        """
        return [self._datum_from_fields(f)
                for f in rl_datum_fields_merged(episode, max_sequence_length)]

    def _loss_fn(self, loss_name: str) -> Any:
        LossFunction = self._t["LossFunction"]
        mapping = {
            "ppo": LossFunction.PPO,
            "importance_sampling": LossFunction.IMPORTANCE_SAMPLING,
            "cispo": getattr(LossFunction, "CISPO", None),
        }
        fn = mapping.get(loss_name)
        if fn is None:
            raise NotImplementedError(f"loss {loss_name!r} not supported by the service backend")
        return fn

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
        """Forward/backward + optimizer step, pipelined.

        Both operations are submitted back-to-back (the SDK assigns sequence
        numbers, so they run in order on the same session) and then awaited in
        submission order, each wait honouring the train-class ceiling (unbounded
        by default; the service bounds and retries these operations itself, and
        a client-side expiry can only end the session because operations execute
        in sequence order).

        Returns a result exposing ``.metrics``, with the optimizer step's
        metrics merged over the fwd/bwd metrics (the schema the training loop
        namespaces under ``train/*``). Weight-save happens in
        :meth:`refresh_sampler`, not here, so the sampler refresh cadence
        follows ``--refresh_every``.
        """
        AdamParams = self._t["AdamParams"]
        adam_params = AdamParams(
            learning_rate=learning_rate, beta1=beta1, beta2=beta2, eps=eps,
        )
        # ppo/cispo IS-ratio clip thresholds when the user set them; None
        # otherwise (server-side defaults apply).
        loss_fn_config = build_loss_fn_config(self._args)

        # Submit through the async twins (mirroring the sampling path) so
        # even datum serialization never blocks the event loop; both futures
        # come back immediately and the ops are pipelined on the session.
        fwd_bwd_op = await self._tc.forward_backward_async(
            datums, loss_fn=self._loss_fn(loss_name), loss_fn_config=loss_fn_config
        )
        optim_op = await self._tc.optim_step_async(adam_params)
        fb_result = await self._await_guarded(
            asyncio.wait_for(fwd_bwd_op.result_async(), self._train_op_timeout),
            what="forward_backward",
        )
        opt_result = await self._await_guarded(
            asyncio.wait_for(optim_op.result_async(), self._train_op_timeout),
            what="optim_step",
        )

        # Merge optim metrics over fwd/bwd metrics so the train/* schema
        # carries both.
        metrics = dict(getattr(fb_result, "metrics", None) or {})
        metrics.update(getattr(opt_result, "metrics", None) or {})
        return _ServiceTrainStepResult(raw=fb_result, metrics=metrics)

    # --- streamed training (--fb_stream_chunks) -----------------------------
    #
    # The streaming protocol: the loop submits forward_backward sub-batches as
    # rollout groups complete (fire-and-forget), then settles everything once
    # via finish_train_step. Fire-and-forget matters: awaiting each sub-batch
    # serially re-pays the dispatch round-trip per op (measured 4x256 datums:
    # 47s awaited serially vs 23s submitted back-to-back), and would stall the
    # rollout collector. Optional protocol - loops feature-detect via hasattr,
    # so custom backends without it fall back to the monolithic train_step.

    async def submit_forward_backward(self, datums: list[Any], *, loss_name: str) -> Any:
        """Submit one forward_backward sub-batch; return its op WITHOUT waiting.

        Gradients accumulate server-side across consecutive forward_backward
        ops until optim_step applies them - the same mechanism the SDK's own
        payload chunking relies on, and verified weight-equivalent to a single
        monolithic call (chunked-vs-monolithic max weight delta 7.0e-5 vs a
        6.7e-5 rerun-to-rerun noise floor).
        """
        loss_fn_config = build_loss_fn_config(self._args)
        return await self._tc.forward_backward_async(
            datums, loss_fn=self._loss_fn(loss_name), loss_fn_config=loss_fn_config
        )

    async def finish_train_step(
        self,
        fb_ops: list[Any],
        *,
        learning_rate: float,
        beta1: float,
        beta2: float,
        eps: float,
    ) -> Any:
        """Submit optim_step after all streamed sub-batches, then await everything.

        The single settle point of a streamed step: optim is sequenced AFTER
        every submitted forward_backward (SDK sequence numbers preserve
        submission order on the session), so the weight update sees the full
        accumulated gradient - the on-policy barrier is unchanged.

        Returns the same ``.metrics``-bearing result shape as
        :meth:`train_step`; ``global_token_num`` is summed across sub-batches
        (each op reports only its own tokens), other fb metrics are taken from
        the last sub-batch, and optim metrics are merged over the top, exactly
        as in the monolithic path.
        """
        assert fb_ops, "finish_train_step requires at least one submitted forward_backward"
        AdamParams = self._t["AdamParams"]
        adam_params = AdamParams(
            learning_rate=learning_rate, beta1=beta1, beta2=beta2, eps=eps,
        )
        optim_op = await self._tc.optim_step_async(adam_params)

        fb_results = []
        for i, op in enumerate(fb_ops):
            fb_results.append(await self._await_guarded(
                asyncio.wait_for(op.result_async(), self._train_op_timeout),
                what=f"forward_backward (streamed {i + 1}/{len(fb_ops)})",
            ))
        opt_result = await self._await_guarded(
            asyncio.wait_for(optim_op.result_async(), self._train_op_timeout),
            what="optim_step",
        )

        metrics = dict(getattr(fb_results[-1], "metrics", None) or {})
        token_sum = 0.0
        saw_tokens = False
        for r in fb_results:
            m = getattr(r, "metrics", None) or {}
            if "global_token_num" in m:
                token_sum += float(m["global_token_num"])
                saw_tokens = True
        if saw_tokens:
            metrics["global_token_num"] = token_sum
        metrics.update(getattr(opt_result, "metrics", None) or {})
        return _ServiceTrainStepResult(raw=fb_results[-1], metrics=metrics)

    # --- checkpoint / deploy ----------------------------------------------

    @property
    def training_client(self):
        """The underlying SDK ``TrainingClient`` (checkpoint manager wiring)."""
        return self._tc

    @property
    def service_client(self):
        """The underlying SDK ``ServiceClient`` (checkpoint manager wiring)."""
        return self._svc

    def note_deployable_checkpoint(self, model_package_arn) -> None:
        """Record the final deployable adapter model package for the run log."""
        self._last_weights_model_package = model_package_arn

    def delete_session(self) -> None:
        """Delete the training session (stopping it first if still active).

        Called on the success path after the final checkpoint is saved, so
        repeated runs don't accumulate stopped session records. Checkpoints
        are model packages (independent resources) and are unaffected.
        On failure paths this is NOT called: :meth:`close` only stops, keeping
        the session record for debugging.
        """
        self._svc.delete_session(self._session_name, stop_if_active=True)
        self._session_deleted = True
        logger.info("Session deleted: %s", self._session_name)

    def close(self) -> None:
        """Stop the training session so it stops consuming compute resources.

        No-op when :meth:`delete_session` already ran (the success path).
        """
        watchdog = getattr(self, "_watchdog", None)
        if watchdog is not None:
            watchdog.stop()
        if self._session_deleted:
            return
        try:
            self._tc.stop()
            logger.info("Session stopped: %s", getattr(self, "_session_name", "?"))
        except Exception as exc:  # best-effort teardown
            logger.warning("ServiceBackend.close: failed to stop session: %r", exc)
