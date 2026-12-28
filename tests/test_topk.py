"""Prompt top-K helpers: N and N-1 row layouts align to N, entries normalize, K is bounded."""

import asyncio
import math
from types import SimpleNamespace

import pytest

from training_sessions_cookbook.distill.topk import (
    MAX_TOPK,
    align_rows,
    check_k,
    entry,
    parse_prompt_topk,
    prompt_topk_async,
    reverse_kl_over_student_topk,
    topk_mass,
    topk_overlap,
)

TOKENS = [10, 11, 12, 13]
LP = [-0.1, -0.2, -0.3]                       # positions 1..3
TOPK = [[(11, -0.1), (99, -2.5)], [(12, -0.2), (98, -1.9)], [(97, -0.05), (13, -0.3)]]


def response_n_rows():  # N rows, None at position 0, (id, logprob) pairs
    return SimpleNamespace(prompt_logprobs=[None] + LP, topk_prompt_logprobs=[None] + TOPK)


def response_n_minus_1_rows():  # the sample response: position 0 omitted, TokenLogprob-like objects
    tl = lambda t, l: SimpleNamespace(token_id=t, logprob=l)
    return SimpleNamespace(prompt_logprobs=list(LP),
                           topk_prompt_logprobs=[[tl(t, l) for t, l in row] for row in TOPK])


@pytest.mark.parametrize("make", [response_n_rows, response_n_minus_1_rows])
def test_both_layouts_align_to_n_rows(make):
    res = parse_prompt_topk(make(), len(TOKENS), k=2)
    assert len(res.logprobs) == len(res.topk) == len(TOKENS)
    assert res.logprobs[0] is None and res.topk[0] is None
    assert res.logprobs[1:] == LP
    assert res.topk[3] == [(97, -0.05), (13, -0.3)]          # sorted, highest first
    # the actual token's log-prob equals its own top-K entry
    for i in range(1, len(TOKENS)):
        assert math.isclose(dict(res.topk[i])[TOKENS[i]], res.logprobs[i])


def test_wrong_length_and_missing_topk_raise():
    with pytest.raises(ValueError, match="expected N or N-1"):
        align_rows([1, 2], 5, field="x")
    with pytest.raises(ValueError, match="include_prompt_logprobs"):
        parse_prompt_topk(SimpleNamespace(prompt_logprobs=LP, topk_prompt_logprobs=None), len(TOKENS), k=2)


def test_entry_shapes():
    assert entry((5, -1.0)) == (5, -1.0)
    assert entry({"tokenId": 5, "logprob": -1.0}) == (5, -1.0)
    assert entry(SimpleNamespace(token_id=5, logprob=-1.0)) == (5, -1.0)


def test_k_bounds():
    assert check_k(MAX_TOPK) == MAX_TOPK
    for bad in (0, MAX_TOPK + 1):
        with pytest.raises(ValueError):
            check_k(bad)


def test_prompt_topk_async_sends_both_flags():
    seen = {}

    class Client:
        async def sample_async(self, **kw):
            seen.update(kw)
            return response_n_minus_1_rows()

    res = asyncio.run(prompt_topk_async(Client(), TOKENS, len(TOKENS), 2, "PARAMS"))
    assert seen["include_prompt_logprobs"] is True and seen["topk_prompt_logprobs"] == 2
    assert seen["prompt"] == TOKENS and seen["sampling_params"] == "PARAMS" and seen["num_samples"] == 1
    assert res.topk[1][0] == (11, -0.1)


def test_out_of_range_k_is_refused_before_any_request():
    class Client:
        def sample_async(self, **kw):
            raise AssertionError("no request should be sent")

    with pytest.raises(ValueError):
        asyncio.run(prompt_topk_async(Client(), TOKENS, len(TOKENS), MAX_TOPK + 1, None))


def test_mass_overlap_and_kl():
    a = [(1, math.log(0.6)), (2, math.log(0.3))]
    assert math.isclose(topk_mass(a), 0.9)
    assert topk_overlap(a, [(2, -1.0), (3, -2.0)]) == 0.5
    assert math.isclose(reverse_kl_over_student_topk(a, a), 0.0, abs_tol=1e-12)
    # a student candidate missing from the teacher's top-K takes the teacher's K-th log-prob
    t = [(1, math.log(0.5)), (3, math.log(0.2))]
    expect = 0.6 * (math.log(0.6) - math.log(0.5)) + 0.3 * (math.log(0.3) - math.log(0.2))
    assert math.isclose(reverse_kl_over_student_topk(a, t), expect)
    assert reverse_kl_over_student_topk(None, t) is None


def test_placeholder_scores_become_unscored_not_zero_probability():
    # an engine that could not score a position returns -9999 instead of None
    resp = SimpleNamespace(prompt_logprobs=[-0.1, -9999.0, -0.3],
                           topk_prompt_logprobs=[TOPK[0], [(12, -9999.0), (98, -9999.0)], [(97, -0.05), (13, -9999.0)]])
    res = parse_prompt_topk(resp, len(TOKENS), k=2)
    assert res.logprobs[2] is None and res.topk[2] is None      # fully unscored position
    assert res.topk[3] == [(97, -0.05)]                         # the placeholder entry is dropped
    assert res.unscored == 1
    assert parse_prompt_topk(response_n_rows(), len(TOKENS), k=2).unscored == 0


def test_docstring_example():
    A, B, C, X, Y = 1, 2, 3, 8, 9
    resp = SimpleNamespace(prompt_logprobs=[-0.1, -9999.0],
                           topk_prompt_logprobs=[[(B, -0.1), (X, -2.5)], [(C, -9999.0), (Y, -9999.0)]])
    res = parse_prompt_topk(resp, 3, k=2)
    assert res.logprobs == [None, -0.1, None]
    assert res.topk == [None, [(B, -0.1), (X, -2.5)], None]
    assert res.unscored == 1
