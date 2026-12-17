"""Tests for multi-turn sequence merging (rl/backends/base.py::rl_datum_fields_merged).

A multi-turn episode's turn *n* observation contains turns 1..n-1 as a prefix, so training each
transition separately re-runs forward/backward over every earlier prefix. Merging encodes the
prefix once and masks the loss to action positions, which must leave the gradient unchanged.
"""

from types import SimpleNamespace

import pytest

from training_sessions_cookbook.rl.backends.base import (
    rl_datum_fields,
    rl_datum_fields_merged,
)


def tr(obs, act, advantage=1.0, logprobs=None):
    return SimpleNamespace(obs_tokens=list(obs), act_tokens=list(act),
                           act_logprobs=list(logprobs if logprobs is not None else [-0.5] * len(act)),
                           advantage=advantage)


def growing_episode(n_turns=4, prompt=3, act=2, obs_growth=5):
    """An episode where each turn's observation = everything so far + a tool result."""
    eps, obs = [], list(range(100, 100 + prompt))
    for i in range(n_turns):
        a = [200 + i * 10 + k for k in range(act)]
        eps.append(tr(obs, a, advantage=float(i + 1)))
        obs = obs + a + [300 + i * 10 + k for k in range(obs_growth)]  # tool result appended
    return eps


def test_a_growing_episode_becomes_one_sequence():
    ep = growing_episode(n_turns=4)
    merged = rl_datum_fields_merged(ep, max_sequence_length=10_000)
    assert len(merged) == 1
    # Every action token of every turn is trainable, and nothing else is.
    f = merged[0]
    assert sum(f["weights"]) == sum(len(t.act_tokens) for t in ep)


def test_merging_preserves_every_action_token_and_its_advantage():
    ep = growing_episode(n_turns=3)
    f = rl_datum_fields_merged(ep, max_sequence_length=10_000)[0]
    trainable = [(tok, adv, lp) for tok, w, adv, lp
                 in zip(f["target_tokens"], f["weights"], f["advantages"], f["logprobs"]) if w]
    expected = [(tok, t.advantage, lp)
                for t in ep for tok, lp in zip(t.act_tokens, t.act_logprobs)]
    assert trainable == expected


def test_observation_positions_carry_no_gradient():
    f = rl_datum_fields_merged(growing_episode(), max_sequence_length=10_000)[0]
    for w, adv, lp in zip(f["weights"], f["advantages"], f["logprobs"]):
        if w == 0.0:
            assert adv == 0.0 and lp == 0.0


def test_merging_is_cheaper_than_per_turn_but_trains_the_same_tokens():
    """The point of the whole exercise: fewer input tokens, identical trainable positions."""
    ep = growing_episode(n_turns=8, prompt=4, act=3, obs_growth=20)
    per_turn = [rl_datum_fields(t) for t in ep]
    merged = rl_datum_fields_merged(ep, max_sequence_length=10_000)
    assert len(merged) == 1
    per_turn_tokens = sum(len(f["input_tokens"]) for f in per_turn)
    merged_tokens = sum(len(f["input_tokens"]) for f in merged)
    assert merged_tokens < per_turn_tokens / 2, (merged_tokens, per_turn_tokens)
    assert sum(sum(f["weights"]) for f in merged) == sum(sum(f["weights"]) for f in per_turn)


def test_a_broken_extension_property_starts_a_new_sequence():
    """Context compaction makes turn n+1 not a continuation; merging blindly would be wrong."""
    ep = growing_episode(n_turns=2)
    ep.append(tr([9001, 9002], [9100, 9101], advantage=7.0))  # unrelated prompt
    merged = rl_datum_fields_merged(ep, max_sequence_length=10_000)
    assert len(merged) == 2
    assert 9100 in merged[1]["target_tokens"] and 9100 not in merged[0]["target_tokens"]


def test_the_budget_flushes_instead_of_dropping_a_turns_actions():
    ep = growing_episode(n_turns=6, prompt=2, act=2, obs_growth=10)
    merged = rl_datum_fields_merged(ep, max_sequence_length=40)
    assert len(merged) > 1
    assert all(len(f["input_tokens"]) <= 40 for f in merged)
    # No turn's action tokens are lost across the flush boundaries.
    trained = {tok for f in merged
               for tok, w in zip(f["target_tokens"], f["weights"]) if w}
    assert trained == {tok for t in ep for tok in t.act_tokens}


def test_per_token_advantages_survive_merging():
    """On-policy distillation gives one advantage per action token, not a scalar."""
    ep = [tr([1, 2, 3], [10, 11], advantage=[0.25, 0.75])]
    ep.append(tr([1, 2, 3, 10, 11, 4], [12, 13], advantage=[1.5, 2.5]))
    f = rl_datum_fields_merged(ep, max_sequence_length=10_000)[0]
    got = [adv for adv, w in zip(f["advantages"], f["weights"]) if w]
    assert got == [0.25, 0.75, 1.5, 2.5]


def test_a_single_turn_episode_matches_the_unmerged_builder():
    """Single-turn envs must be unaffected by the flag."""
    t = tr([1, 2, 3, 4], [50, 51, 52], advantage=0.5)
    merged = rl_datum_fields_merged([t], max_sequence_length=10_000)
    assert len(merged) == 1
    assert merged[0] == rl_datum_fields(t)


def test_turns_with_no_action_tokens_are_skipped():
    ep = [tr([1, 2], [], advantage=1.0), tr([1, 2], [30], advantage=1.0)]
    merged = rl_datum_fields_merged(ep, max_sequence_length=10_000)
    assert sum(sum(f["weights"]) for f in merged) == 1


def test_an_all_observation_sequence_produces_nothing():
    assert rl_datum_fields_merged([tr([1, 2, 3], [])], max_sequence_length=100) == []


def test_mismatched_logprobs_are_rejected():
    bad = tr([1, 2], [10, 11], logprobs=[-0.1])
    with pytest.raises(AssertionError, match="action/logprob mismatch"):
        rl_datum_fields_merged([bad], max_sequence_length=100)
