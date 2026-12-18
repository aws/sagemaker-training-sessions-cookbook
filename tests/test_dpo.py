"""DPO correctness: packing, drop rules, the trainer reference, config, and the loop.

The service is never contacted. The pure helpers
(:mod:`training_sessions_cookbook.preference.dpo`) are asserted directly, and
packed datums are checked against :func:`_service_refusal`, a restatement of the
request rules the service applies to ``loss_fn="dpo_sigmoid"`` (the service's
own validator can't be imported here). One step, one eval pass and a short run
use mock clients, so the call order and datum shapes are pinned without the SDK.
"""

import asyncio
import json
import math
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training_sessions_cookbook.preference import dpo
from training_sessions_cookbook.preference import dpo_data
from training_sessions_cookbook.preference import dpo_train
from training_sessions_cookbook.preference import data as kto_data
from training_sessions_cookbook.service import logprobs
from training_sessions_cookbook.service.session_watchdog import NullWatchdog

LN2 = math.log(2.0)

# The worked example: prompt 1 2 3, chosen reply 11 12, rejected reply 21 22 23.
PROMPT, CHOSEN, REJECTED = [1, 2, 3], [11, 12], [21, 22, 23]


def _sides(prompt=PROMPT, chosen=CHOSEN, rejected=REJECTED):
    return dpo.side_slice(prompt, chosen), dpo.side_slice(prompt, rejected)


# === The service's request rules, restated as a fixture ===============
#
# Every rule's message starts with "Invalid DPO request:", as the service's do.
# The rules follow the service's DPO request checks as of December 2026.

ALLOWED_CONFIG_KEYS = {"beta", "label_smoothing", "reference_free", "sft_weight"}
FLOAT32_MAX = 3.4028234663852886e38
MAX_HALF_WEIGHT_SUM = 1e6   # each side's weights sum to at most this
MAX_REF_LOG_PROB = 1e-4     # a reference log-prob above this at a weighted position is refused


def _service_refusal(datums, config, row_token_limit=None):
    """The first rule ``datums`` / ``config`` break, or ``None`` if the service accepts them."""
    def fail(msg):
        return f"Invalid DPO request: {msg}"

    extra = set(config) - ALLOWED_CONFIG_KEYS
    if extra:
        return fail(f"unknown loss_fn_config keys {sorted(extra)}")
    beta = config.get("beta", 0.1)
    if isinstance(beta, bool) or not (math.isfinite(beta) and beta > 0):
        return fail("beta")
    if not 0 <= config.get("label_smoothing", 0.0) < 0.5:
        return fail("label_smoothing")
    rf = config.get("reference_free", False)
    if not (isinstance(rf, bool) or rf in (0, 1)):
        return fail("reference_free")
    sft = config.get("sft_weight", 0.0)
    if isinstance(sft, bool) or not (math.isfinite(sft) and sft >= 0):
        return fail("sft_weight")
    if not datums:
        return fail("no data")
    has_ref = ["ref_log_prob" in d["lossFnInputs"] for d in datums]
    if any(has_ref) and not all(has_ref):
        return fail("ref_log_prob all-or-none")
    if not rf and not all(has_ref):
        return fail("ref_log_prob missing")
    for i, d in enumerate(datums):
        tokens = [t for c in d["modelInput"]["chunks"] for t in c["tokens"]]
        if any(c.get("type", "encoded_text") != "encoded_text" for c in d["modelInput"]["chunks"]):
            return fail(f"Datum {i} multimodal")
        n = len(tokens)
        inputs = d["lossFnInputs"]
        if row_token_limit is not None and n + 1 > row_token_limit:
            return fail(f"Datum {i} packed row length")
        for key in ("target_tokens", "weights"):
            if key not in inputs or len(inputs[key]["data"]) != n:
                return fail(f"Datum {i} {key} length")
        bo = inputs.get("dpo_boundary_offset")
        if bo is None or len(bo["data"]) != 1:
            return fail(f"Datum {i} dpo_boundary_offset shape")
        if bo.get("dtype") != "int64" or float(bo["data"][0]) != int(bo["data"][0]):
            return fail(f"Datum {i} dpo_boundary_offset dtype")
        b = int(bo["data"][0])
        if not 0 < b < n:
            return fail(f"Datum {i} dpo_boundary_offset range")
        if has_ref[i] and len(inputs["ref_log_prob"]["data"]) != n:
            return fail(f"Datum {i} ref_log_prob length")
        w = [float(x) for x in inputs["weights"]["data"]]
        if any(not math.isfinite(x) or x < 0 for x in w):
            return fail(f"Datum {i} weights value")
        cw = next((j for j, x in enumerate(w[:b]) if x != 0), None)
        rw = next((j for j, x in enumerate(w[b:]) if x != 0), None)
        if cw is None:
            return fail(f"Datum {i} empty chosen half")
        if rw is None:
            return fail(f"Datum {i} empty rejected half")
        if tokens[: cw + 1] != tokens[b : b + rw + 1]:
            return fail(f"Datum {i} prompt mismatch")
        targets = [int(t) for t in inputs["target_tokens"]["data"]]
        if targets[: b - 1] != tokens[1:b] or targets[b:-1] != tokens[b + 1:]:
            return fail(f"Datum {i} target shift")
        for key in ("weights", "ref_log_prob") if has_ref[i] else ("weights",):
            if inputs[key].get("dtype", "float32") != "float32":
                return fail(f"Datum {i} {key} dtype")
        if any(x > FLOAT32_MAX for x in w):
            return fail(f"Datum {i} weights value")
        if sum(w[:b]) > MAX_HALF_WEIGHT_SUM or sum(w[b:]) > MAX_HALF_WEIGHT_SUM:
            return fail(f"Datum {i} weights sum")
        if has_ref[i] and not rf:
            ref = inputs["ref_log_prob"]["data"]
            if any(x != 0 and not math.isfinite(r) for r, x in zip(ref, w)):
                return fail(f"Datum {i} ref_log_prob value")
            if any(x != 0 and r > MAX_REF_LOG_PROB for r, x in zip(ref, w)):
                return fail(f"Datum {i} ref_log_prob sign")
    return None


CONFIG = dpo.loss_fn_config(0.1, 0.0, False, 0.0)


# === Packing ==========================================================


def test_pack_pair_matches_the_worked_example():
    chosen, rejected = _sides()
    c_ref = [-0.1, -0.2, -0.3, -0.4]
    r_ref = [-0.5, -0.6, -0.7, -0.8, -0.9]
    d = dpo.pack_pair(chosen, rejected, c_ref, r_ref)
    inputs = d["lossFnInputs"]
    assert d["modelInput"]["chunks"][0]["tokens"] == [1, 2, 3, 11, 1, 2, 3, 21, 22]
    assert d["modelInput"]["chunks"][0]["type"] == "encoded_text"
    assert inputs["target_tokens"]["data"] == [2, 3, 11, 12, 2, 3, 21, 22, 23]
    assert inputs["weights"]["data"] == [0, 0, 1, 1, 0, 0, 1, 1, 1]
    assert inputs["dpo_boundary_offset"] == {"data": [4], "dtype": "int64", "shape": [1]}
    assert inputs["target_tokens"]["dtype"] == "int64"
    assert inputs["weights"]["dtype"] == "float32"
    assert inputs["ref_log_prob"]["dtype"] == "float32"
    assert inputs["ref_log_prob"]["data"] == c_ref + r_ref
    assert all(isinstance(v, int) and not isinstance(v, bool)
               for v in inputs["target_tokens"]["data"] + inputs["dpo_boundary_offset"]["data"])
    assert _service_refusal([d], CONFIG) is None


def test_pack_pair_reference_free_leaves_out_ref_log_prob():
    d = dpo.pack_pair(*_sides())
    assert "ref_log_prob" not in d["lossFnInputs"]
    assert _service_refusal([d], dpo.loss_fn_config(0.1, 0.0, True, 0.0)) is None
    # Without reference_free the service needs the reference values.
    assert "ref_log_prob missing" in _service_refusal([d], CONFIG)


def test_pack_pair_refuses_one_reference_or_wrong_lengths():
    chosen, rejected = _sides()
    with pytest.raises(ValueError):
        dpo.pack_pair(chosen, rejected, [0.0] * 4, None)
    with pytest.raises(ValueError):
        dpo.pack_pair(chosen, rejected, [0.0] * 3, [0.0] * 5)


def test_side_slice_and_packed_row_tokens():
    side = dpo.side_slice(PROMPT, CHOSEN)
    assert side.tokens == [1, 2, 3, 11]
    assert side.targets == [2, 3, 11, 12]
    assert side.weights == [0.0, 0.0, 1.0, 1.0]
    assert dpo.packed_row_tokens(*_sides()) == 10
    with pytest.raises(ValueError):
        dpo.side_slice([], [1])


# === Drop rules =======================================================


def test_pair_drop_reason_accepts_the_worked_example():
    assert dpo.pair_drop_reason(*_sides()) is None
    assert dpo.pair_drop_reason(*_sides(), row_token_limit=10) is None


def _with_weights(side, weights):
    return dpo.Side(side.tokens, side.targets, weights)


@pytest.mark.parametrize("make, reason", [
    (lambda c, r: (_with_weights(c, [0, 0, 1, float("nan")]), r), "bad_weight"),
    (lambda c, r: (c, _with_weights(r, [0, 0, 1, -1, 1])), "bad_weight"),
    (lambda c, r: (_with_weights(c, [0, 0, 0, 0]), r), "no_trained_chosen_token"),
    (lambda c, r: (c, _with_weights(r, [0, 0, 0, 0, 0])), "no_trained_rejected_token"),
    (lambda c, r: (c, dpo.side_slice([1, 2, 4], REJECTED)), "prompt_mismatch"),
])
def test_each_drop_rule_matches_a_service_refusal(make, reason):
    chosen, rejected = make(*_sides())
    assert dpo.pair_drop_reason(chosen, rejected) == reason
    # The service would refuse the same pair, so dropping it is what saves the request.
    packed = dpo.pack_pair(chosen, rejected)
    assert _service_refusal([packed], dpo.loss_fn_config(0.1, 0.0, True, 0.0)) is not None


def test_row_too_long_matches_the_packed_row_rule():
    chosen, rejected = _sides()
    assert dpo.pair_drop_reason(chosen, rejected, row_token_limit=9) == "row_too_long"
    packed = dpo.pack_pair(chosen, rejected)
    assert "packed row length" in _service_refusal(
        [packed], dpo.loss_fn_config(0.1, 0.0, True, 0.0), row_token_limit=9)


def _mutated(change):
    datum = dpo.pack_pair(*_sides(), [0, 0, -0.11, -0.12], [0, 0, -0.21, -0.22, -0.23])
    change(datum["lossFnInputs"])
    return datum


def _set(key, index, value):
    def change(inputs):
        inputs[key]["data"][index] = value
    return change


def _set_dtype(key, dtype):
    def change(inputs):
        inputs[key]["dtype"] = dtype
    return change


@pytest.mark.parametrize("change, rule", [
    (_set("target_tokens", 0, 9), "target shift"),
    (_set_dtype("weights", "int64"), "weights dtype"),
    (_set_dtype("ref_log_prob", "float64"), "ref_log_prob dtype"),
    (_set("weights", 2, 1e39), "weights value"),
    (_set("weights", 2, 2e6), "weights sum"),
    (_set("ref_log_prob", 2, 0.5), "ref_log_prob sign"),
])
def test_the_service_rule_fixture_refuses_each_rule(change, rule):
    assert _service_refusal([_mutated(lambda inputs: None)], CONFIG) is None
    assert rule in _service_refusal([_mutated(change)], CONFIG)


def test_a_positive_reference_value_at_a_trained_position_stops_the_run():
    chosen, rejected = _sides()
    row = [0.5, -0.1, -0.11, -0.12, -0.3, -0.4, -0.21, -0.22, -0.23]
    # A prompt value isn't read by the loss, so a positive one there is fine.
    assert dpo.pair_reference(row, chosen, rejected) is not None
    row[3] = 0.5  # the chosen reply's second token
    with pytest.raises(RuntimeError, match="a log-prob is at most 0"):
        dpo.pair_reference(row, chosen, rejected)

def test_filter_pairs_counts_by_reason():
    good = _sides()
    bad = (good[0], dpo.side_slice([9, 9, 9], REJECTED))
    kept, dropped = dpo.filter_pairs([good, bad, good])
    assert kept == [good, good]
    assert dict(dropped) == {"prompt_mismatch": 1}


# === Splitting a forward result into per-pair references ==============
#
# The service's forward returns one flat log-prob array: per datum, in request
# order, len(model_input) + 1 values, the last one padding. PAD marks that value
# in these tests so a split that keeps it shows up.

PAD = 99.0


def _lp(token):
    """The mock trainer's log-prob of a target token: tells every position apart."""
    return -float(token) / 100


def _row(datum, bad_targets=()):
    targets = datum["lossFnInputs"]["target_tokens"]["data"]
    return [float("nan") if t in bad_targets else _lp(t) for t in targets] + [PAD]


def test_forward_logprob_rows_keeps_request_order_and_drops_each_rows_last_value():
    flat = [-1.0, -2.0, PAD, -3.0, -4.0, -5.0, PAD]
    rows = logprobs.forward_logprob_rows([{"logprobs": flat}], [2, 3])
    assert rows == [[-1.0, -2.0], [-3.0, -4.0, -5.0]]


def test_forward_logprob_rows_joins_a_chunked_result_before_splitting():
    # The SDK split the call into two requests: one entry per request, in order.
    # The second entry uses the tensor form ({"data": ...}).
    chunked = [{"logprobs": [-1.0, -2.0, PAD, -3.0]},
               {"logprobs": {"data": [-4.0, -5.0, PAD, -6.0, PAD], "dtype": "float32"}}]
    rows = logprobs.forward_logprob_rows(chunked, [2, 3, 1])
    assert rows == [[-1.0, -2.0], [-3.0, -4.0, -5.0], [-6.0]]
    # One mapping instead of a list reads the same as a one-entry list.
    assert logprobs.forward_logprob_rows({"logprobs": [-1.0, PAD]}, [1]) == [[-1.0]]


@pytest.mark.parametrize("outputs, match", [
    ([{"logprobs": [-1.0, -2.0, PAD, -3.0, PAD, -9.0, PAD]}], "returned 7 log-probs"),  # a pad row
    ([{"logprobs": [-1.0, -2.0, PAD]}], "returned 3 log-probs"),                       # rows short
    ([{"loss": [0.1]}], "no per-token 'logprobs'"),
    (None, "returned 0 log-probs"),
])
def test_forward_logprob_rows_refuses_a_result_it_cant_place(outputs, match):
    with pytest.raises(RuntimeError, match=match):
        logprobs.forward_logprob_rows(outputs, [2, 1])


def test_pair_reference_splits_at_the_boundary_and_keeps_reply_positions():
    chosen, rejected = _sides()
    datum = dpo.pack_pair(chosen, rejected)
    (row,) = logprobs.forward_logprob_rows([{"logprobs": _row(datum)}], [9])
    c, r = dpo.pair_reference(row, chosen, rejected)
    # Chosen reply 11 12 and rejected reply 21 22 23: each side from its first trained target.
    assert c == [-0.11, -0.12] and r == [-0.21, -0.22, -0.23]
    assert dpo.expand_reference(chosen, c) == [0.0, 0.0, -0.11, -0.12]
    assert dpo.expand_reference(rejected, r) == [0.0, 0.0, -0.21, -0.22, -0.23]


def test_pair_reference_zeroes_bad_values_at_prompt_positions():
    chosen, rejected = _sides(prompt=[1, 2, 3, 4])
    row = [float("nan"), None, -0.4, -0.11, -0.12] + [float("inf"), -0.3, -0.4, -0.21, -0.22, -0.23]
    c, r = dpo.pair_reference(row, chosen, rejected)
    assert c == [-0.11, -0.12] and r == [-0.21, -0.22, -0.23]


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), True, "x", 1e39])
def test_pair_reference_refuses_a_bad_value_at_a_reply_position(bad):
    chosen, rejected = _sides()
    row = [-0.1, -0.1, -0.11, -0.12, -0.1, -0.1, -0.21, bad, -0.23]
    assert dpo.pair_reference(row, chosen, rejected) is None


def test_pair_reference_checks_the_row_length():
    with pytest.raises(ValueError):
        dpo.pair_reference([-1.0] * 8, *_sides())


# === Loss config ======================================================


def test_loss_fn_config_keys_and_types():
    cfg = dpo.loss_fn_config(0.2, 0.1, 1, 0)
    assert set(cfg) == ALLOWED_CONFIG_KEYS
    assert cfg == {"beta": 0.2, "label_smoothing": 0.1, "reference_free": True, "sft_weight": 0.0}
    assert type(cfg["beta"]) is float and type(cfg["label_smoothing"]) is float
    assert type(cfg["sft_weight"]) is float and type(cfg["reference_free"]) is bool
    assert _service_refusal([dpo.pack_pair(*_sides())], cfg) is None
    # The exact dict survives a JSON round trip unchanged (bool stays bool).
    assert json.loads(json.dumps(cfg)) == cfg


@pytest.mark.parametrize("beta, ls, sft", [
    (0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (float("nan"), 0.0, 0.0),
    (0.1, 0.5, 0.0), (0.1, -0.1, 0.0), (0.1, 0.0, -1.0), (0.1, 0.0, float("inf")),
])
def test_validate_loss_settings_refuses_out_of_range_values(beta, ls, sft):
    with pytest.raises(ValueError):
        dpo.validate_loss_settings(beta, ls, sft)
    assert _service_refusal([dpo.pack_pair(*_sides())],
                            {"beta": beta, "label_smoothing": ls, "reference_free": True,
                             "sft_weight": sft}) is not None


def test_validate_loss_settings_accepts_the_defaults():
    dpo.validate_loss_settings(0.1, 0.0, 0.0)
    dpo.validate_loss_settings(0.5, 0.49, 1.0)


# === Metrics and step-0 checks ========================================


def test_dpo_metrics_and_other_metrics_split_the_keys():
    raw = {"dpo/loss": 0.6, "dpo/accuracy": 0.5, "actor/grad_norm": 1.0, "mfu": 0.3,
           "dpo/bad": float("nan"), "note": "text"}
    assert dpo.dpo_metrics(raw) == {"dpo/loss": 0.6, "dpo/accuracy": 0.5}
    assert dpo.other_metrics(raw) == {"actor/grad_norm": 1.0, "mfu": 0.3}


def test_weighted_mean_metrics_weights_by_pairs_and_sums_num_pairs():
    out = dpo.weighted_mean_metrics([
        ({"dpo/loss": 0.6, "dpo/num_pairs": 3.0}, 3),
        ({"dpo/loss": 0.2, "dpo/num_pairs": 1.0}, 1),
    ])
    assert out["dpo/loss"] == pytest.approx(0.5)
    assert out["dpo/num_pairs"] == 4.0
    assert dpo.weighted_mean_metrics([]) == {}


def test_initial_loss_check():
    assert dpo.expects_ln2_at_start(reference_free=False, sft_weight=0.0)
    assert not dpo.expects_ln2_at_start(reference_free=True, sft_weight=0.0)
    assert not dpo.expects_ln2_at_start(reference_free=False, sft_weight=0.1)
    assert dpo.check_initial_loss(LN2 + 0.01, 0.05) is None
    msg = dpo.check_initial_loss(LN2 + 0.2, 0.05)
    assert msg and "ln 2" in msg and "--initial_loss_tolerance" in msg
    assert dpo.initial_loss_gap(LN2 - 0.03) == pytest.approx(0.03)


def test_first_step_improvement_check():
    assert dpo.check_first_step_improvement(0.69, 0.60, 1e-4) is None
    assert "First-step check" in dpo.check_first_step_improvement(0.69, 0.69, 1e-4)


# === One step and one eval against a mock training client =============


class _FakeAdamParams:
    def __init__(self, **kw):
        self.kw = kw


class _FakeSdk:
    dpo_loss = "DPO_SIGMOID"
    AdamParams = _FakeAdamParams


class _Result:
    def __init__(self, metrics=None, loss_fn_outputs=None):
        self.metrics = metrics or {}
        self.loss_fn_outputs = loss_fn_outputs


REFERENCE_CONFIG = {"beta": 0.1, "reference_free": True}


class _Op:
    def __init__(self, log, name, result):
        self._log, self._name, self._result = log, name, result

    async def result_async(self):
        self._log.append(("await", self._name))
        return self._result

    def __await__(self):  # SDK futures are awaitable; the checkpoint helpers await them
        return self.result_async().__await__()


class _MockTrainingClient:
    """Records every call in order; forward/forward_backward return DPO metrics.

    A ``forward`` with the reference config is the reference pass: it returns
    the flat log-prob array the service returns (:func:`_row` per datum, in
    request order), split into entries of ``chunk`` datums as the SDK does
    for a call it sends as several requests. It doesn't consume ``losses``.
    """

    def __init__(self, losses=(LN2,), log=None, chunk=None, bad_targets=()):
        self.log = log if log is not None else []
        self.losses = list(losses)
        self.chunk = chunk
        self.bad_targets = set(bad_targets)
        self.fb_calls = []
        self.fwd_calls = []
        self.ref_calls = []
        self.optim_calls = []
        self.training_session_name = "mock-session"

    def _metrics(self, datums):
        loss = self.losses.pop(0) if len(self.losses) > 1 else self.losses[0]
        return {"dpo/loss": loss, "dpo/accuracy": 0.5, "dpo/chosen_reward": 0.0,
                "dpo/rejected_reward": 0.0, "dpo/reward_margin": 0.0,
                "dpo/num_pairs": float(len(datums)), "mfu": 0.1}

    async def forward_backward_async(self, datums, loss_fn=None, loss_fn_config=None):
        self.log.append(("forward_backward", loss_fn))
        self.fb_calls.append((datums, loss_fn, loss_fn_config))
        return _Op(self.log, "forward_backward", _Result(self._metrics(datums)))

    async def optim_step_async(self, adam_params):
        self.log.append(("optim_step", adam_params.kw["learning_rate"]))
        self.optim_calls.append(adam_params)
        return _Op(self.log, "optim_step", _Result({"actor/grad_norm": 0.5}))

    async def forward_async(self, datums, loss_fn=None, loss_fn_config=None):
        if loss_fn_config == REFERENCE_CONFIG:
            self.log.append(("reference_forward", len(datums)))
            self.ref_calls.append((datums, loss_fn, loss_fn_config))
            step = self.chunk or len(datums)
            outputs = [{"logprobs": [v for d in datums[i:i + step] for v in _row(d, self.bad_targets)]}
                       for i in range(0, len(datums), step)]
            return _Op(self.log, "reference_forward", _Result({"dpo/loss": LN2}, outputs))
        self.log.append(("forward", loss_fn))
        self.fwd_calls.append((datums, loss_fn, loss_fn_config))
        return _Op(self.log, "forward", _Result(self._metrics(datums)))

    async def save_state_async(self, name, ttl_seconds=None):
        self.log.append(("save_state", name))
        return _Op(self.log, "save_state", types.SimpleNamespace(model_package_arn=f"arn:state/{name}"))

    async def save_weights_for_sampler_async(self, name, ttl_seconds=None):
        self.log.append(("save_weights_for_sampler", name))
        return _Op(self.log, "save_sampler", types.SimpleNamespace(model_package_arn=f"arn:sampler/{name}"))

    def stop(self):
        self.log.append(("stop", None))


def _pair(prompt=PROMPT, chosen=CHOSEN, rejected=REJECTED):
    return dpo_data.DpoPair(list(prompt), list(chosen), list(rejected))


def _reference(batch, client=None):
    return asyncio.run(dpo_train.reference_for_batch(
        client or _MockTrainingClient(), batch, beta=0.1, sdk=_FakeSdk(), watchdog=NullWatchdog()))


def _packed_batch():
    batch = [_pair(), _pair(chosen=[13, 14, 15])]
    return dpo_train.pack_batch(batch, _reference(batch))[0]


# === The reference pass on the trainer ================================


def test_reference_is_one_reference_free_dpo_forward_per_batch_and_packs_valid_datums():
    client = _MockTrainingClient()
    refs = _reference([_pair()], client)
    (sent, loss_fn, cfg), = client.ref_calls
    # The DPO forward scores each side on its own; a cross_entropy forward would not.
    assert loss_fn == "DPO_SIGMOID" and cfg == {"beta": 0.1, "reference_free": True}
    assert "ref_log_prob" not in sent[0]["lossFnInputs"]
    assert _service_refusal(sent, cfg) is None
    c, r = refs[0]
    assert c.dtype == np.float32 and c.tolist() == pytest.approx([-0.11, -0.12])
    assert r.tolist() == pytest.approx([-0.21, -0.22, -0.23])

    datums, counts = dpo_train.pack_batch([_pair()], refs)
    assert datums[0]["lossFnInputs"]["ref_log_prob"]["data"] == pytest.approx(
        [0, 0, -0.11, -0.12, 0, 0, -0.21, -0.22, -0.23])
    assert counts["data/num_pairs"] == 1
    assert counts["data/longest_packed_row"] == 10
    assert counts["data/num_tokens"] == 9
    assert _service_refusal(datums, CONFIG) is None


def test_reference_keeps_request_order_across_a_chunked_result():
    batch = [_pair(), _pair(chosen=[13, 14, 15]), _pair(rejected=[24]), _pair(chosen=[16])]
    refs = _reference(batch, _MockTrainingClient(chunk=3))  # entries of 3 datums and 1 datum
    chosen = [[-0.11, -0.12], [-0.13, -0.14, -0.15], [-0.11, -0.12], [-0.16]]
    rejected = [[-0.21, -0.22, -0.23], [-0.21, -0.22, -0.23], [-0.24], [-0.21, -0.22, -0.23]]
    for (c, r), want_c, want_r in zip(refs, chosen, rejected):
        assert c.tolist() == pytest.approx(want_c) and r.tolist() == pytest.approx(want_r)


def test_a_pair_with_a_bad_reference_reply_value_is_left_out():
    batch = [_pair(), _pair(rejected=[31, 32])]
    refs = _reference(batch, _MockTrainingClient(bad_targets={23}))  # the first pair's last rejected token
    assert refs[0] is None and refs[1] is not None
    datums, counts = dpo_train.pack_batch(batch, refs)
    assert len(datums) == 1
    assert counts["data/num_dropped_no_finite_reference"] == 1


def _identity(base="arn:base", tok="tok-a"):
    args = types.SimpleNamespace(base_model_arn=base)
    return dpo_train.reference_identity(args, types.SimpleNamespace(name_or_path=tok))


def test_reference_cache_round_trips_and_is_refused_when_its_key_doesnt_match(tmp_path):
    batches = [[_pair(), _pair(chosen=[13])], [_pair(rejected=[24])]]
    refs = [[(np.array([-1.0, -2.0], np.float32), np.array([-3.0, -4.0, -5.0], np.float32)), None],
            [(np.array([-6.0, -7.0], np.float32), np.array([-8.0], np.float32))]]
    key = dpo_train.reference_cache_key(batches, _identity())
    path = str(tmp_path / "dpo_reference.npz")
    dpo_train.save_reference_cache(path, {"train": (key, refs), "eval": ("x", [])})
    assert sorted(os.listdir(tmp_path)) == ["dpo_reference.npz"]  # no temporary file left
    loaded = dpo_train.load_reference_cache(path, "train", key)
    assert [len(b) for b in loaded] == [2, 1]
    assert loaded[0][1] is None
    assert loaded[0][0][0].tolist() == [-1.0, -2.0] and loaded[0][0][1].tolist() == [-3.0, -4.0, -5.0]
    assert loaded[1][0][1].tolist() == [-8.0]
    assert dpo_train.load_reference_cache(path, "eval", "x") == []
    # Other pairs, model or tokenizer: the key changes and the cache is refused.
    for other in (dpo_train.reference_cache_key(batches[:1], _identity()),
                  dpo_train.reference_cache_key(batches, _identity(base="arn:other")),
                  dpo_train.reference_cache_key(batches, _identity(tok="tok-b"))):
        assert other != key
        with pytest.raises(dpo_train.ReferenceCacheError, match="don't match"):
            dpo_train.load_reference_cache(path, "train", other)
    with pytest.raises(dpo_train.ReferenceCacheError, match="is missing"):
        dpo_train.load_reference_cache(str(tmp_path / "missing.npz"), "train", key)


def test_dpo_step_sends_the_loss_config_and_pipelines_optim_step():
    client = _MockTrainingClient(losses=[0.65])
    datums = _packed_batch()
    metrics = asyncio.run(dpo_train._dpo_step(
        client, [datums], loss_cfg=CONFIG, adam_params=_FakeAdamParams(learning_rate=1e-6),
        sdk=_FakeSdk(), watchdog=NullWatchdog()))

    sent, loss_fn, cfg = client.fb_calls[0]
    assert loss_fn == "DPO_SIGMOID"
    assert cfg == CONFIG
    assert sent is datums and _service_refusal(sent, cfg) is None
    for d in sent:
        inputs = d["lossFnInputs"]
        assert inputs["dpo_boundary_offset"]["shape"] == [1]
        assert inputs["dpo_boundary_offset"]["dtype"] == "int64"
        assert inputs["ref_log_prob"]["dtype"] == "float32"
    # Both ops are submitted before either result is awaited.
    assert [e[0] for e in client.log] == ["forward_backward", "optim_step", "await", "await"]
    assert metrics["dpo/loss"] == 0.65
    assert metrics["train/mfu"] == 0.1 and metrics["train/actor/grad_norm"] == 0.5
    assert "dpo/num_pairs" in metrics


def test_dpo_step_fails_clearly_without_dpo_metrics():
    class _NoDpo(_MockTrainingClient):
        def _metrics(self, datums):
            return {"actor/loss": 0.1}

    with pytest.raises(RuntimeError, match="no 'dpo/loss'"):
        asyncio.run(dpo_train._dpo_step(
            _NoDpo(), [_packed_batch()], loss_cfg=CONFIG,
            adam_params=_FakeAdamParams(learning_rate=1e-6), sdk=_FakeSdk(), watchdog=NullWatchdog()))


def test_evaluate_is_forward_only_and_pair_weighted():
    client = _MockTrainingClient(losses=[0.6, 0.2])
    eval_batches = [[_pair(), _pair(chosen=[13]), _pair(chosen=[14])], [_pair(rejected=[25])]]
    eval_refs = [_reference(b) for b in eval_batches]
    metrics = asyncio.run(dpo_train._evaluate(client, eval_batches, eval_refs, loss_cfg=CONFIG,
                                              sdk=_FakeSdk(), watchdog=NullWatchdog()))
    assert [len(d) for d, _, _ in client.fwd_calls] == [3, 1]
    assert all(fn == "DPO_SIGMOID" and cfg == CONFIG for _, fn, cfg in client.fwd_calls)
    assert client.fb_calls == [] and client.optim_calls == []
    assert metrics["dpo/eval_loss"] == pytest.approx((0.6 * 3 + 0.2) / 4)
    assert metrics["dpo/eval_num_pairs"] == 4.0
    assert "dpo/eval_accuracy" in metrics and "dpo/loss" not in metrics


# === A short run against mock clients =================================


def _args(tmp_path, *extra):
    return dpo_train.build_parser().parse_args([
        "--base_model_arn", "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/huggingface-vlm-qwen3-6-27b/1.0.0",
        "--model_package_group_arn", "arn:group", "--role_arn", "arn:role",
        "--output_s3_path", "s3://bucket/x", "--log_path", str(tmp_path),
        "--save_every", "0", "--eval_every", "1", "--log_every", "0", *extra,
    ])


class _MockSvc:
    def __init__(self, log):
        self.log = log

    def delete_session(self, name, stop_if_active=False):
        self.log.append(("delete_session", name))


def _run_train(tmp_path, client, args, train_batches, eval_batches, resume_record=None):
    from training_sessions_cookbook.service.runlog import RunLog

    with RunLog.open("test", config={}, output_dir=str(tmp_path)) as runlog:
        asyncio.run(dpo_train._train(
            args, runlog, _MockSvc(client.log), client, tokenizer=None, sdk=_FakeSdk(),
            resume_record=resume_record, train_batches=train_batches,
            eval_batches=eval_batches))
    return [json.loads(line) for line in open(tmp_path / "metrics.jsonl")]


TRAIN = [[_pair(), _pair(chosen=[13])], [_pair(rejected=[24])]]
EVALS = [[_pair(chosen=[16])]]


def test_run_scores_the_reference_on_the_trainer_before_any_update(tmp_path):
    client = _MockTrainingClient(losses=[LN2 + 0.001])
    records = _run_train(tmp_path, client, _args(tmp_path), TRAIN, EVALS)

    kinds = [e[0] for e in client.log]
    first_update = kinds.index("optim_step")
    # One reference forward per batch, train then eval, each the size of that batch's training call.
    assert [e for e in client.log if e[0] == "reference_forward"] == [
        ("reference_forward", 2), ("reference_forward", 1), ("reference_forward", 1)]
    last_reference = max(i for i, k in enumerate(kinds) if k == "reference_forward")
    # Every reference call, and its result, comes before the first training call and optim_step.
    assert last_reference < kinds.index("forward_backward") < first_update
    assert kinds[last_reference + 1] == "await"
    assert all(fn == "DPO_SIGMOID" and cfg == REFERENCE_CONFIG for _, fn, cfg in client.ref_calls)
    # Nothing is saved before the first update.
    assert not any(k.startswith("save") for k in kinds[:first_update])
    assert kinds[-1] == "delete_session"
    assert (tmp_path / "dpo_reference.npz").exists()

    # Each training datum carries the reference of its own pair (the second pair's chosen reply is 13).
    sent = client.fb_calls[0][0]
    assert sent[1]["lossFnInputs"]["ref_log_prob"]["data"] == pytest.approx(
        [0, 0, -0.13, 0, 0, -0.21, -0.22, -0.23])
    # The baseline eval record comes first; the in-loop eval at step 0 is then skipped.
    baseline, step0, step1 = records
    assert baseline["phase"] == "pre_training_baseline" and baseline["step"] == 0
    assert "dpo/eval_loss" in baseline and "data/num_pairs" not in baseline
    assert [r["step"] for r in (step0, step1)] == [0, 1]
    assert step0["check/initial_loss_gap_from_ln2"] == pytest.approx(0.001)
    assert step0["data/num_pairs"] == 2 and step1["data/num_pairs"] == 1
    assert "dpo/eval_loss" not in step0 and "dpo/eval_loss" in step1


def _checkpoint(step, final=None):
    return types.SimpleNamespace(step=step, name=f"step-{step}", state_path=f"arn:state/step-{step}",
                                 final=final)


def test_resume_reads_the_cache_and_makes_no_reference_call(tmp_path):
    _run_train(tmp_path, _MockTrainingClient(), _args(tmp_path), TRAIN, EVALS)

    resumed = _MockTrainingClient()
    records = _run_train(tmp_path, resumed, _args(tmp_path), TRAIN, EVALS, resume_record=_checkpoint(0))
    assert resumed.ref_calls == []
    # Step 1 trains batch 1 with the reference scored before step 0.
    assert records[-1]["step"] == 1
    (datum,) = resumed.fb_calls[0][0]
    fresh = dpo_train.pack_batch(TRAIN[1], _reference(TRAIN[1]))[0][0]
    assert datum["lossFnInputs"]["ref_log_prob"]["data"] == fresh["lossFnInputs"]["ref_log_prob"]["data"]


def test_resume_without_a_cache_is_refused(tmp_path):
    client = _MockTrainingClient()
    with pytest.raises(SystemExit, match="is missing") as exc:
        _run_train(tmp_path, client, _args(tmp_path), TRAIN, EVALS, resume_record=_checkpoint(0))
    assert "no longer the reference model" in str(exc.value)
    assert client.ref_calls == [] and client.fb_calls == [] and client.optim_calls == []


def test_resume_with_a_cache_for_other_pairs_is_refused(tmp_path):
    _run_train(tmp_path, _MockTrainingClient(), _args(tmp_path), TRAIN, EVALS)
    client = _MockTrainingClient()
    changed = [[_pair(), _pair(chosen=[13])], [_pair(rejected=[25])]]
    with pytest.raises(SystemExit, match="don't match this run's train pairs"):
        _run_train(tmp_path, client, _args(tmp_path), changed, EVALS, resume_record=_checkpoint(0))
    assert client.ref_calls == [] and client.fb_calls == []


def test_reference_free_run_skips_the_reference_pass(tmp_path):
    client = _MockTrainingClient(losses=[0.9])
    records = _run_train(tmp_path, client, _args(tmp_path, "--reference_free", "--eval_every", "0"),
                         [[_pair()]], [])
    assert client.ref_calls == []
    assert not (tmp_path / "dpo_reference.npz").exists()
    assert "ref_log_prob" not in client.fb_calls[0][0][0]["lossFnInputs"]
    assert client.fb_calls[0][2]["reference_free"] is True
    assert "check/initial_loss_gap_from_ln2" not in records[0]


def test_step0_check_warns_by_default_and_strict_checks_stop_the_run(tmp_path):
    client = _MockTrainingClient(losses=[1.5])
    records = _run_train(tmp_path / "warn", client, _args(tmp_path / "warn", "--eval_every", "0"),
                         [[_pair()], [_pair()]], [])
    assert len(records) == 2  # warned, kept going
    assert records[0]["check/initial_loss_gap_from_ln2"] == pytest.approx(1.5 - LN2)

    strict = _MockTrainingClient(losses=[1.5])
    with pytest.raises(SystemExit, match="First trained step check"):
        _run_train(tmp_path / "strict", strict,
                   _args(tmp_path / "strict", "--eval_every", "0", "--strict_checks"),
                   [[_pair()], [_pair()]], [])
    assert len(strict.fb_calls) == 1


def test_first_step_check_reruns_step_0_forward_only(tmp_path):
    client = _MockTrainingClient(losses=[LN2, 0.6, 0.5])
    records = _run_train(tmp_path, client, _args(tmp_path, "--eval_every", "0", "--check_first_step"),
                         [[_pair()], [_pair()]], [])
    assert records[0]["check/first_step_loss_after_update"] == pytest.approx(0.6)
    assert records[0]["check/first_step_improvement"] == pytest.approx(LN2 - 0.6)
    assert len(client.fwd_calls) == 1



def test_baseline_eval_runs_before_the_first_update(tmp_path):
    client = _MockTrainingClient(losses=[LN2])
    records = _run_train(tmp_path, client, _args(tmp_path), TRAIN, EVALS)
    kinds = [e[0] for e in client.log]
    # The baseline is a plain forward with the training config, after the reference pass
    # and before the first forward_backward.
    first_forward = kinds.index("forward")
    assert max(i for i, k in enumerate(kinds) if k == "reference_forward") < first_forward
    assert first_forward < kinds.index("forward_backward")
    assert client.fwd_calls[0][2] != REFERENCE_CONFIG
    assert records[0]["phase"] == "pre_training_baseline"
    assert records[0]["check/initial_eval_loss_gap_from_ln2"] == pytest.approx(0.0)


def test_baseline_check_stops_a_strict_run_before_any_update(tmp_path):
    client = _MockTrainingClient(losses=[LN2 + 0.01])
    with pytest.raises(SystemExit, match="Baseline check: dpo/eval_loss"):
        _run_train(tmp_path, client, _args(tmp_path, "--strict_checks"), TRAIN, EVALS)
    assert client.fb_calls == [] and client.optim_calls == []


def test_no_eval_at_start_keeps_the_in_loop_step_0_eval(tmp_path):
    client = _MockTrainingClient()
    records = _run_train(tmp_path, client, _args(tmp_path, "--no-eval_at_start"), TRAIN, EVALS)
    assert [r["step"] for r in records] == [0, 1]
    assert "phase" not in records[0] and "dpo/eval_loss" in records[0]


def test_resume_logs_no_baseline(tmp_path):
    _run_train(tmp_path, _MockTrainingClient(), _args(tmp_path), TRAIN, EVALS)
    resumed = _MockTrainingClient()
    records = _run_train(tmp_path, resumed, _args(tmp_path), TRAIN, EVALS, resume_record=_checkpoint(0))
    new = records[3:]  # the first run wrote baseline, step 0 and step 1
    assert [r.get("phase") for r in new] == [None] and new[0]["step"] == 1
    assert "check/initial_loss_gap_from_ln2" not in new[0]


def test_step0_checks_run_on_the_first_step_that_trains(tmp_path):
    # Every pair of batch 0 has a non-finite reference value, so batch 0 is skipped.
    train = [[_pair(chosen=[77])], [_pair()]]
    client = _MockTrainingClient(losses=[1.5], bad_targets={77})
    with pytest.raises(SystemExit, match="First trained step check"):
        _run_train(tmp_path, client, _args(tmp_path, "--eval_every", "0", "--strict_checks"),
                   train, [])
    assert len(client.fb_calls) == 1  # the step that trained batch 1, then the stop

    warn = _MockTrainingClient(losses=[LN2 + 0.002], bad_targets={77})
    records = _run_train(tmp_path / "warn", warn, _args(tmp_path / "warn", "--eval_every", "0"),
                         train, [])
    assert [r["step"] for r in records] == [1]
    assert records[0]["check/initial_loss_gap_from_ln2"] == pytest.approx(0.002)


class _FailingEvalReferenceClient(_MockTrainingClient):
    """Fails the reference forward of the eval batch (the only one-datum batch scored last)."""

    def __init__(self, fail_on_call, **kw):
        super().__init__(**kw)
        self.fail_on_call = fail_on_call

    async def forward_async(self, datums, loss_fn=None, loss_fn_config=None):
        if loss_fn_config == REFERENCE_CONFIG and len(self.ref_calls) + 1 == self.fail_on_call:
            self.ref_calls.append((datums, loss_fn, loss_fn_config))
            raise RuntimeError("eval reference call failed")
        return await super().forward_async(datums, loss_fn=loss_fn, loss_fn_config=loss_fn_config)


def test_train_reference_is_saved_before_the_eval_pass_and_reused(tmp_path):
    failing = _FailingEvalReferenceClient(fail_on_call=3)  # train batches are calls 1 and 2
    with pytest.raises(RuntimeError, match="eval reference call failed"):
        _run_train(tmp_path, failing, _args(tmp_path), TRAIN, EVALS)
    assert failing.fb_calls == []
    with np.load(tmp_path / "dpo_reference.npz") as data:
        assert "train_key" in data and "eval_key" not in data

    # A new attempt in the same folder scores only the eval batch, then trains as usual.
    again = _MockTrainingClient()
    records = _run_train(tmp_path, again, _args(tmp_path), TRAIN, EVALS)
    assert [e for e in again.log if e[0] == "reference_forward"] == [("reference_forward", 1)]
    assert [r["step"] for r in records if r.get("phase") is None] == [0, 1]
    sent = again.fb_calls[0][0]
    assert sent[1]["lossFnInputs"]["ref_log_prob"]["data"] == pytest.approx(
        [0, 0, -0.13, 0, 0, -0.21, -0.22, -0.23])
    with np.load(tmp_path / "dpo_reference.npz") as data:
        assert "train_key" in data and "eval_key" in data


def test_an_unreadable_cache_is_scored_again_by_a_new_run(tmp_path):
    (tmp_path / "dpo_reference.npz").write_bytes(b"not an npz file")
    client = _MockTrainingClient()
    records = _run_train(tmp_path, client, _args(tmp_path), TRAIN, EVALS)
    assert len(client.ref_calls) == 3 and [r["step"] for r in records][-2:] == [0, 1]


def test_a_cache_for_other_pairs_is_not_reused_by_a_new_run(tmp_path):
    _run_train(tmp_path, _MockTrainingClient(), _args(tmp_path), TRAIN, EVALS)
    other = [[_pair(rejected=[25])]]
    client = _MockTrainingClient()
    _run_train(tmp_path, client, _args(tmp_path), other, EVALS)
    # The train split's key differs, so it is scored again; the eval split matches and is reused.
    assert [e for e in client.log if e[0] == "reference_forward"] == [("reference_forward", 1)]
    assert client.ref_calls[0][0][0]["lossFnInputs"]["target_tokens"]["data"][-1] == 25


# === Request groups ===================================================


def test_estimate_of_a_reference_datum_equals_its_training_datum():
    # The SDK's estimate is 10 bytes per token or value; the reference datum lacks only ref_log_prob.
    chosen, rejected = _sides()
    reference_datum = dpo.pack_pair(chosen, rejected)
    training_datum = dpo.pack_pair(chosen, rejected, [0, 0, -0.11, -0.12], [0, 0, -0.21, -0.22, -0.23])
    sdk_rule = 10 * (9 + sum(len(v["data"]) for v in training_datum["lossFnInputs"].values()))
    assert dpo_train._estimated_bytes(training_datum, with_reference=True) == sdk_rule == 370
    assert dpo_train._estimated_bytes(reference_datum, with_reference=True) == sdk_rule
    assert dpo_train._estimated_bytes(reference_datum, with_reference=False) == 280


def test_every_call_of_a_batch_uses_the_same_request_groups(tmp_path, monkeypatch):
    # Estimates with ref_log_prob: 370, 330 and 290 bytes, so an 800-byte limit groups them
    # [0, 1], [2]. Without it (a reference-free run): 280, 250 and 220, one group.
    monkeypatch.setattr(dpo_train, "MAX_REQUEST_ESTIMATED_BYTES", 800)
    batch = [_pair(), _pair(chosen=[13]), _pair(rejected=[24])]
    assert dpo_train.request_groups(batch, with_reference=True) == [[0, 1], [2]]
    assert dpo_train.request_groups(batch, with_reference=False) == [[0, 1, 2]]

    client = _MockTrainingClient(losses=[LN2, LN2, 0.6, 0.3])
    records = _run_train(tmp_path, client, _args(tmp_path, "--max_steps", "1"), [batch],
                         [batch])
    target = lambda d: d["lossFnInputs"]["target_tokens"]["data"]
    ref_groups = [[target(d) for d in datums] for datums, _, _ in client.ref_calls]
    fb_groups = [[target(d) for d in datums] for datums, _, _ in client.fb_calls]
    eval_groups = [[target(d) for d in datums] for datums, _, _ in client.fwd_calls]
    # Reference pass: train batch, then eval batch. Then the baseline eval, then training.
    assert ref_groups == fb_groups + fb_groups
    assert eval_groups == fb_groups
    assert [len(g) for g in fb_groups] == [2, 1]
    # Both forward_backward calls are submitted before optim_step, then all are awaited.
    kinds = [e[0] for e in client.log]
    first = kinds.index("forward_backward")
    assert kinds[first:first + 6] == ["forward_backward", "forward_backward", "optim_step",
                                      "await", "await", "await"]
    step = records[-1]
    assert step["data/num_requests"] == 2 and step["data/num_pairs"] == 3
    assert step["dpo/num_pairs"] == 3.0
    assert step["dpo/loss"] == pytest.approx((0.6 * 2 + 0.3 * 1) / 3)


def test_combine_request_metrics_weights_by_pairs():
    parts = [({"dpo/loss": 0.6, "dpo/num_pairs": 2.0, "mfu": 0.2, "global_token_num": 100.0,
               "actor/grad_norm": 9.0}, 2),
             ({"dpo/loss": 0.3, "dpo/num_pairs": 1.0, "mfu": 0.5, "global_token_num": 40.0,
               "actor/grad_norm": 1.0}, 1)]
    dpo_part, others = dpo.combine_request_metrics(parts)
    assert dpo_part["dpo/loss"] == pytest.approx(0.5) and dpo_part["dpo/num_pairs"] == 3.0
    assert others["mfu"] == pytest.approx(0.3)
    assert others["global_token_num"] == 140.0
    assert others["actor/grad_norm"] == 1.0
    # One request is returned as the service reported it.
    one = dpo.combine_request_metrics(parts[:1])
    assert one == ({"dpo/loss": 0.6, "dpo/num_pairs": 2.0},
                   {"mfu": 0.2, "global_token_num": 100.0, "actor/grad_norm": 9.0})


def test_a_request_group_holds_at_most_max_request_pairs(monkeypatch):
    monkeypatch.setattr(dpo_train, "MAX_REQUEST_PAIRS", 2)
    batch = [_pair(), _pair(chosen=[13]), _pair(rejected=[24]), _pair(chosen=[16]), _pair()]
    assert dpo_train.request_groups(batch, with_reference=True) == [[0, 1], [2, 3], [4]]


class _SecondForwardWithoutLossClient(_MockTrainingClient):
    """A service whose second plain forward returns no dpo/loss."""

    async def forward_async(self, datums, loss_fn=None, loss_fn_config=None):
        op = await super().forward_async(datums, loss_fn=loss_fn, loss_fn_config=loss_fn_config)
        if loss_fn_config != REFERENCE_CONFIG and len(self.fwd_calls) == 2:
            op._result = _Result({"mfu": 0.1})
        return op


def test_forward_metrics_are_empty_when_one_request_returns_no_loss():
    # A loss over only the requests that returned one would describe part of the batch.
    datums = _packed_batch()
    client = _SecondForwardWithoutLossClient()
    metrics = asyncio.run(dpo_train._forward_metrics(
        client, [datums[:1], datums[1:]], loss_cfg=CONFIG, sdk=_FakeSdk(), watchdog=NullWatchdog(),
        what="eval forward"))
    assert len(client.fwd_calls) == 2 and metrics == {}


def test_reference_cache_key_changes_with_the_request_limits(monkeypatch):
    # The limits decide the request groups, so a cache scored under other limits isn't reused.
    batches = [[_pair(), _pair(chosen=[13])]]
    key = dpo_train.reference_cache_key(batches, _identity())
    monkeypatch.setattr(dpo_train, "MAX_REQUEST_ESTIMATED_BYTES", 4_000_000)
    assert dpo_train.reference_cache_key(batches, _identity()) != key


# === Baseline and resume edge cases ===================================


class _NoEvalMetricsClient(_MockTrainingClient):
    """A service whose plain forward returns no dpo/* metrics."""

    async def forward_async(self, datums, loss_fn=None, loss_fn_config=None):
        if loss_fn_config == REFERENCE_CONFIG:
            return await super().forward_async(datums, loss_fn=loss_fn, loss_fn_config=loss_fn_config)
        self.log.append(("forward", loss_fn))
        self.fwd_calls.append((datums, loss_fn, loss_fn_config))
        return _Op(self.log, "forward", _Result({"mfu": 0.1}))


def test_a_baseline_without_eval_loss_fails_the_check(tmp_path):
    client = _NoEvalMetricsClient()
    with pytest.raises(SystemExit, match="Baseline check: no dpo/eval_loss"):
        _run_train(tmp_path, client, _args(tmp_path, "--strict_checks"), TRAIN, EVALS)
    assert client.fb_calls == []

    warn = _NoEvalMetricsClient()
    records = _run_train(tmp_path / "warn", warn, _args(tmp_path / "warn"), TRAIN, EVALS)
    assert records[0]["phase"] == "pre_training_baseline"
    assert len(warn.fb_calls) == 2


def _record(**kw):
    defaults = {"step": 0, "name": "x", "state_path": "arn:state/x", "final": None}
    return types.SimpleNamespace(**{**defaults, **kw})


def test_resume_of_a_finished_run_trains_and_saves_nothing(tmp_path):
    _run_train(tmp_path, _MockTrainingClient(), _args(tmp_path), TRAIN, EVALS)

    resumed = _MockTrainingClient()
    _run_train(tmp_path, resumed, _args(tmp_path), TRAIN,
               lambda tokenizer: pytest.fail("a finished run loaded the eval split"),
               resume_record=_checkpoint(1, final=True))
    assert resumed.ref_calls == [] and resumed.fb_calls == [] and resumed.fwd_calls == []
    assert [e[0] for e in resumed.log] == ["delete_session"]  # no second final checkpoint


def test_resume_of_a_finished_run_with_more_epochs_continues(tmp_path):
    _run_train(tmp_path, _MockTrainingClient(), _args(tmp_path), TRAIN, EVALS)

    resumed = _MockTrainingClient()
    records = _run_train(tmp_path, resumed, _args(tmp_path, "--num_epochs", "2"), TRAIN, EVALS,
                         resume_record=_checkpoint(1, final=True))
    assert resumed.ref_calls == []
    assert [r["step"] for r in records if "phase" not in r][-2:] == [2, 3]
    assert len(resumed.fb_calls) == 2


def test_resume_without_a_cache_is_refused_before_a_session_opens(monkeypatch, tmp_path):
    _fake_sdk_module(monkeypatch, with_dpo=True)
    opened = []
    monkeypatch.setattr(dpo_train, "open_session", lambda **kw: opened.append(kw))
    monkeypatch.setattr(dpo_train.checkpoint_utils, "get_last_checkpoint",
                        lambda folder: _record(step=99, name="000099"))
    with pytest.raises(SystemExit, match="is missing"):
        asyncio.run(dpo_train.run_async(_args(tmp_path, "--resume")))
    assert opened == []


UNVERSIONED = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/huggingface-vlm-qwen3-6-27b"


def test_pins_model_version():
    assert dpo_train._pins_model_version(UNVERSIONED + "/1.23.0")
    assert not dpo_train._pins_model_version(UNVERSIONED)


def test_a_new_run_with_an_unversioned_model_scores_the_reference_again(tmp_path):
    _run_train(tmp_path, _MockTrainingClient(), _args(tmp_path, "--base_model_arn", UNVERSIONED),
               TRAIN, EVALS)
    again = _MockTrainingClient()
    _run_train(tmp_path, again, _args(tmp_path, "--base_model_arn", UNVERSIONED), TRAIN, EVALS)
    assert len(again.ref_calls) == 3


def test_baseline_check_is_skipped_when_ln2_isnt_expected(tmp_path):
    for extra in (("--sft_weight", "0.1"), ("--reference_free",)):
        folder = tmp_path / extra[0].strip("-")
        client = _MockTrainingClient(losses=[1.5])
        records = _run_train(folder, client, _args(folder, *extra, "--strict_checks"), TRAIN, EVALS)
        assert records[0]["phase"] == "pre_training_baseline"
        assert "check/initial_eval_loss_gap_from_ln2" not in records[0]

# === SDK feature detection ============================================


def _fake_sdk_module(monkeypatch, with_dpo):
    members = {"CROSS_ENTROPY": "cross_entropy"}
    if with_dpo:
        members["DPO_SIGMOID"] = "dpo_sigmoid"
    mod = types.ModuleType("sagemaker.train.training_session")
    mod.LossFunction = types.SimpleNamespace(**members)
    mod.AdamParams = _FakeAdamParams
    for name in ("sagemaker", "sagemaker.train"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sagemaker.train.training_session", mod)


def test_missing_sdk_support_fails_with_an_upgrade_message(monkeypatch):
    _fake_sdk_module(monkeypatch, with_dpo=False)
    with pytest.raises(SystemExit) as exc:
        dpo_train._resolve_sdk()
    message = str(exc.value)
    assert "LossFunction.DPO_SIGMOID" in message
    assert "sagemaker-train" in message and "dpo_sigmoid" in message


def test_sdk_with_dpo_sigmoid_resolves(monkeypatch):
    _fake_sdk_module(monkeypatch, with_dpo=True)
    sdk = dpo_train._resolve_sdk()
    assert sdk.dpo_loss == "dpo_sigmoid"
    assert sdk.AdamParams is _FakeAdamParams


def test_run_async_checks_the_sdk_before_opening_a_session(monkeypatch, tmp_path):
    _fake_sdk_module(monkeypatch, with_dpo=False)
    opened = []
    monkeypatch.setattr(dpo_train, "open_session", lambda **kw: opened.append(kw))
    with pytest.raises(SystemExit):
        asyncio.run(dpo_train.run_async(_args(tmp_path)))
    assert opened == []


# === Data loading =====================================================


class _ChatTokenizer:
    """Toy tokenizer: one token per character."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


def test_row_to_pair_reads_every_supported_shape():
    uf = {"prompt": "Hi", "chosen": [{"role": "user", "content": "Hi"},
                                     {"role": "assistant", "content": "Hello!"}],
          "rejected": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Go away."}]}
    assert dpo_data.row_to_pair(uf) == ([{"role": "user", "content": "Hi"}], "Hello!", "Go away.")

    flat = {"prompt": "What is 2+2?", "chosen": "4", "rejected": "5"}
    assert dpo_data.row_to_pair(flat) == ([{"role": "user", "content": "What is 2+2?"}], "4", "5")

    hh = {"chosen": "\n\nHuman: Hi\n\nAssistant: Hello\n\nHuman: Joke?\n\nAssistant: Sure.",
          "rejected": "\n\nHuman: Hi\n\nAssistant: Hello\n\nHuman: Joke?\n\nAssistant: No."}
    prompt, chosen, rejected = dpo_data.row_to_pair(hh)
    assert [m["role"] for m in prompt] == ["user", "assistant", "user"]
    assert prompt[2]["content"] == "Joke?" and (chosen, rejected) == ("Sure.", "No.")


@pytest.mark.parametrize("row", [
    {"prompt": "x", "chosen": "a"},
    {"chosen": [{"role": "user", "content": "a"}], "rejected": [{"role": "user", "content": "b"}]},
    {"chosen": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "1"}],
     "rejected": [{"role": "user", "content": "B"}, {"role": "assistant", "content": "2"}]},
])
def test_row_to_pair_refuses_rows_without_a_usable_pair(row):
    with pytest.raises(ValueError):
        dpo_data.row_to_pair(row)


def test_build_dpo_pairs_shares_the_prompt_and_counts_drops():
    rows = [
        {"prompt": "Q", "chosen": "good", "rejected": "bad"},
        {"prompt": "Q", "chosen": "x" * 500, "rejected": "bad"},   # side too long
        {"prompt": "Q", "chosen": " ", "rejected": "bad"},          # empty reply
        {"prompt": "Q", "chosen": "only"},                          # bad row
        {"prompt": "Q", "chosen": "same", "rejected": "same"},      # identical replies
    ]
    pairs, dropped = dpo_data.build_dpo_pairs(rows, _ChatTokenizer(), max_length=200)
    assert len(pairs) == 1
    assert dict(dropped) == {"side_too_long": 1, "empty_reply": 1, "bad_row": 1,
                             "identical_replies": 1}
    tok = _ChatTokenizer()
    p = pairs[0]
    assert tok.decode(p.prompt_tokens) == (
        "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert tok.decode(p.chosen_tokens) == "good<|im_end|>"
    assert tok.decode(p.rejected_tokens) == "bad<|im_end|>"
    assert dpo.pair_drop_reason(*p.sides()) is None


def test_render_pair_uses_ktos_chat_layout():
    prompt = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
              {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "Joke?"}]
    tok = _ChatTokenizer()
    pt, ct, rt = dpo_data.render_pair(prompt, "Sure.", "No.", tok)
    assert (pt, ct) == kto_data.render_prompt_completion(
        prompt, [{"role": "assistant", "content": "Sure."}], tok)
    assert tok.decode(rt) == "No.<|im_end|>"


def test_build_dpo_pairs_applies_the_packed_row_limit():
    rows = [{"prompt": "Q", "chosen": "good", "rejected": "bad"}]
    pairs, dropped = dpo_data.build_dpo_pairs(rows, _ChatTokenizer(), max_length=4096,
                                              row_token_limit=50)
    assert pairs == [] and dict(dropped) == {"row_too_long": 1}


def test_dataset_revision_reaches_load_dataset(monkeypatch):
    calls = []

    class _DatasetDict(dict):
        pass

    def load_dataset(path, revision=None):
        calls.append((path, revision))
        return _DatasetDict(train=[{"prompt": "Q", "chosen": "a", "rejected": "b"}])

    monkeypatch.setitem(sys.modules, "datasets",
                        types.SimpleNamespace(load_dataset=load_dataset, DatasetDict=_DatasetDict))
    monkeypatch.setattr(dpo_data, "_pick_hf_split", lambda ds, split, **kw: ds["train"])
    rows = dpo_data.load_pair_rows("org/prefs", "train", revision="abc123")
    assert calls == [("org/prefs", "abc123")] and len(rows) == 1


def test_the_preset_pins_the_dataset_revision():
    path = os.path.join(os.path.dirname(dpo_train.__file__), os.pardir, "recipes",
                        "preference_dpo", "configs", "dpo_ultrafeedback.json")
    args = dpo_train.parse_args(["--config", path])
    assert args.dataset_path == "HuggingFaceH4/ultrafeedback_binarized"
    assert args.dataset_revision == "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85"


def test_dataset_revision_reaches_load_pair_rows_from_the_run(tmp_path, monkeypatch):
    from training_sessions_cookbook.service.runlog import RunLog

    seen = []

    def fake_load(path, split, **kw):
        seen.append((split, kw.get("revision")))
        return [{"prompt": "Q", "chosen": "a", "rejected": "b"}]

    monkeypatch.setattr(dpo_data, "load_pair_rows", fake_load)
    args = _args(tmp_path, "--dataset_revision", "abc123", "--max_steps", "1")
    client = _MockTrainingClient()
    with RunLog.open("test", config={}, output_dir=str(tmp_path)) as runlog:
        asyncio.run(dpo_train._train(args, runlog, _MockSvc(client.log), client,
                                     tokenizer=_ChatTokenizer(), sdk=_FakeSdk()))
    assert seen == [("train", "abc123"), ("eval", "abc123")]


def test_dataset_revision_is_ignored_for_a_local_path(tmp_path, monkeypatch, caplog):
    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps({"prompt": "Q", "chosen": "a", "rejected": "b"}) + "\n")
    with caplog.at_level("WARNING"):
        rows = dpo_data.load_pair_rows(str(path), "all", revision="abc123")
    assert len(rows) == 1 and "ignored for the local path" in caplog.text

    # A local dataset folder is read by datasets.load_dataset, with no revision.
    calls = []

    class _DatasetDict(dict):
        pass

    def load_dataset(p, revision=None):
        calls.append(revision)
        return _DatasetDict(train=[{"prompt": "Q", "chosen": "a", "rejected": "b"}])

    monkeypatch.setitem(sys.modules, "datasets",
                        types.SimpleNamespace(load_dataset=load_dataset, DatasetDict=_DatasetDict))
    monkeypatch.setattr(dpo_data, "_pick_hf_split", lambda ds, split, **kw: ds["train"])
    dpo_data.load_pair_rows(str(tmp_path), "train", revision="abc123")
    assert calls == [None]


def test_a_dataset_with_no_train_split_needs_train_split():
    ds = {"test_prefs": [], "train_prefs": []}
    with pytest.raises(ValueError, match="no 'train' split; pass --train_split"):
        dpo_data._pick_hf_split(ds, "train", train_split=None, eval_split=None, eval_size=None,
                                eval_ratio=0.1)

def test_load_pair_rows_carves_disjoint_jsonl_splits(tmp_path):
    rows = [{"prompt": f"q{i}", "chosen": "a", "rejected": "b"} for i in range(20)]
    path = tmp_path / "prefs.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    train = dpo_data.load_pair_rows(str(path), "train", eval_size=5)
    evals = dpo_data.load_pair_rows(str(path), "eval", eval_size=5)
    assert len(train) == 15 and len(evals) == 5
    assert not {r["prompt"] for r in train} & {r["prompt"] for r in evals}
    assert len(dpo_data.load_pair_rows(str(path), "all")) == 20


def test_build_dpo_batches_from_jsonl(tmp_path):
    rows = [{"prompt": f"q{i}", "chosen": "yes", "rejected": "no"} for i in range(5)]
    path = tmp_path / "prefs.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    batches, dropped = dpo_data.build_dpo_batches(
        str(path), _ChatTokenizer(), batch_size=2, max_length=4096, split="all")
    assert [len(b) for b in batches] == [2, 2, 1]
    assert not dropped
    datums = [dpo.pack_pair(*p.sides()) for b in batches for p in b]
    assert _service_refusal(datums, dpo.loss_fn_config(0.1, 0.0, True, 0.0)) is None
