"""Opening a SageMaker Training Session and resolving its tokenizer.

Both training paths open a session the same way: create a ``ServiceClient``
carrying the account-level configuration (role, model package group, output
S3 path), create a LoRA training client (which blocks until the session is
running), and fetch the service-resolved tokenizer. Doing this in one place
keeps the two paths from diverging on session setup or tokenizer resolution.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

#: What the service accepts for ``trainingSessionName``: letters and digits,
#: hyphens only *between* them, 63 characters at most. No dots, underscores or
#: slashes - which a ``--run_name`` carrying a model version ("qwen3.5-9b")
#: quietly produces, because the session name is "{run_name}-{unix time}".
_SESSION_NAME_RE = re.compile(r"^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}$")


def validate_session_name(name: str) -> str:
    """Return ``name``, or raise ``ValueError`` if the service would reject it.

    Checked client-side so a bad name fails in milliseconds, before the dataset
    is loaded and a session is billed. Without this the run dies several
    seconds in with a bare ``ValidationException`` naming a regex, and the
    actual culprit - usually a dot in ``--run_name`` - is left to the reader.
    """
    if not isinstance(name, str) or not _SESSION_NAME_RE.match(name):
        bad = sorted({c for c in str(name) if not (c.isalnum() or c == "-")})
        detail = f" Offending character(s): {' '.join(repr(c) for c in bad)}." if bad else ""
        raise ValueError(
            f"training session name {name!r} is not valid.{detail} The service requires "
            "letters and digits with hyphens only between them, at most 63 characters "
            "(pattern [a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}). The name is built as "
            "'{run_name}-{unix time}', so a --run_name with a dot in a model version "
            "(e.g. 'recover-if-opd-qwen3.5-9b') cannot work: write it 'qwen3-5-9b'."
        )
    return name


def open_session(
    *,
    session_name: str,
    base_model_arn: str,
    model_package_group_arn: str,
    role_arn: str,
    output_s3_path: str,
    lora_rank: int,
    lora_alpha: int,
    region: str = "us-west-2",
    user_metadata: dict[str, str] | None = None,
    load_state_arn: str | None = None,
    init_weights_arn: str | None = None,
):
    """Open a LoRA training session and return ``(svc, training_client, tokenizer)``.

    ``svc`` is the control-plane ``ServiceClient`` (used later to stop/delete
    the session and manage model packages); ``training_client`` drives
    forward/backward, optimizer steps, sampling, and checkpointing;
    ``tokenizer`` is the one the service resolved for the base model, so
    client-side and service-side tokenization cannot diverge. The SDK
    auto-resolves its endpoints (override via
    ``SAGEMAKER_TRAINING_SESSION_ENDPOINT`` / ``_RUNTIME_ENDPOINT``).

    ``user_metadata`` (optional string map) is attached to the session for
    provenance, e.g. the run name and cookbook version.

    ``load_state_arn`` resumes from a saved checkpoint: the fresh session
    loads the given model package (weights + optimizer state) before this
    function returns.

    ``init_weights_arn`` starts a NEW run from a saved checkpoint's weights
    with a fresh optimizer (chained recipes, e.g. SFT then RL). Mutually
    exclusive with ``load_state_arn``.
    """
    if load_state_arn and init_weights_arn:
        raise ValueError("pass at most one of load_state_arn / init_weights_arn")
    validate_session_name(session_name)
    # Lazy import so merely importing the ``service`` package (e.g. for the
    # read_jsonl / metrics helpers, or during test collection) never requires
    # the ``sagemaker-train`` SDK to be installed. The SDK is only
    # needed when a session is actually opened.
    from sagemaker.train.training_session import ServiceClient

    logger.info(
        "Opening training session: region=%s session=%s base_model_arn=%s",
        region, session_name, base_model_arn,
    )
    svc = ServiceClient(
        region=region,
        role_arn=role_arn,
        model_package_group_arn=model_package_group_arn,
        s3_output_path=output_s3_path,
    )
    create_kwargs = dict(
        rank=lora_rank,
        alpha=lora_alpha,
        training_session_name=session_name,
        user_metadata=user_metadata,
    )
    if load_state_arn:
        logger.info("Resuming session from checkpoint: %s", load_state_arn)
        training_client = svc.create_training_client_from_state_with_optimizer(
            model_package_arn=load_state_arn, base_model=base_model_arn, **create_kwargs
        )
    elif init_weights_arn:
        logger.info("Initializing weights from checkpoint (fresh optimizer): %s",
                    init_weights_arn)
        training_client = svc.create_training_client_from_state(
            model_package_arn=init_weights_arn, base_model=base_model_arn, **create_kwargs
        )
    else:
        training_client = svc.create_lora_training_client(base_model_arn, **create_kwargs)
    logger.info("Session running: %s", training_client.training_session_name)

    tokenizer = training_client.get_tokenizer()
    return svc, training_client, tokenizer


def bind_sampling_weights(training_client, model_package_arn: str):
    """Point the session's sampling path at a saved checkpoint and block until done.

    sagemaker-train 1.19.0+training.session.1 exposes this only as the private
    ``_load_weights_for_sampling`` (the public name is gone), so calling
    ``load_weights_for_sampling`` fails with ``AttributeError`` on a real
    session even though test fakes define it. Use the public method when the
    SDK has one, else the private one.
    """
    load = getattr(training_client, "load_weights_for_sampling", None)
    if load is None:
        load = training_client._load_weights_for_sampling
    return load(model_package_arn)
