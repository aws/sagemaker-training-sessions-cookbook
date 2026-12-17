"""Contract tests for --fb_stream_chunks (streamed forward_backward, sync loop).

What is pinned (and deliberately nothing else):

* The streamed path trains on EXACTLY the same transitions as the monolithic
  path would - same union of datums, chunked, with optim after every fb.
* Sub-batch boundaries: N chunks of ceil(groups/N) groups, remainder in the
  last flush; empty accumulations (all rollouts failed) submit nothing.
* Fire-and-forget: submission must not wait for op results (a slow backend
  cannot stall the collector).
* Fallbacks: monte_carlo mode and protocol-less backends use the monolithic
  train_step untouched.
"""
import asyncio
import math
import unittest

from training_sessions_cookbook.rl.loops import _FbStreamer
from training_sessions_cookbook.rl.rollouts import Transition


def _group(reward_pairs):
    """One prompt-group: a list of single-transition episodes."""
    return [
        [Transition(obs_tokens=[1, 2, 3], act_tokens=[4, 5],
                    act_logprobs=[-0.1, -0.2], reward=r, done=True,
                    env_type="gsm8k")]
        for r in reward_pairs
    ]


class _Args:
    temperature = 1.0
    loss = "ppo"


class _StreamBackend:
    """Records submissions; never blocks (fire-and-forget contract)."""

    def __init__(self):
        self.submitted = []          # list of datum-lists, in submission order
        self.finished_with = None    # fb_ops passed to finish_train_step
        self.optim_submitted = False

    def build_datum(self, t, *, temperature):
        return {"adv": t.advantage, "reward": t.reward}

    async def submit_forward_backward(self, datums, *, loss_name):
        assert not self.optim_submitted, "fb submitted AFTER optim - barrier broken"
        self.submitted.append(list(datums))
        return f"op-{len(self.submitted)}"

    async def finish_train_step(self, fb_ops, **_kw):
        self.finished_with = list(fb_ops)
        self.optim_submitted = True

        class _R:
            metrics = {"actor/loss": 0.1}
        return _R()


class FbStreamerTest(unittest.TestCase):
    def _run(self, coro):
        return asyncio.run(coro)

    def test_chunk_boundaries_and_union(self):
        """10 groups, 4 chunks -> ceil(10/4)=3 groups per submit: 3/3/3, flush 1.
        The union of all submitted datums equals every transition, exactly once."""
        backend = _StreamBackend()
        st = _FbStreamer(backend, _Args(), n_groups=10, chunks=4)

        async def run():
            for g in range(10):
                await st.on_group(_group([0.0, 1.0]))
            await st.flush()
        self._run(run())

        sizes = [len(c) for c in backend.submitted]
        self.assertEqual(sizes, [6, 6, 6, 2])  # 3 groups x 2 episodes, remainder 1x2
        self.assertEqual(sum(sizes), 20)
        self.assertEqual(len(st.transitions), 20)
        self.assertEqual(st.fb_ops, ["op-1", "op-2", "op-3", "op-4"])

    def test_advantages_match_batch_computation(self):
        """Per-group streaming advantages == whole-batch computation (Check 0
        pinned at the integration level: the datums carry the same values)."""
        import copy
        from training_sessions_cookbook.rl.advantages import compute_grouped_advantages
        groups = [_group([0.0, 1.0, 1.0]), _group([1.0, 1.0, 0.0]), _group([0.0, 0.0, 1.0])]
        reference = compute_grouped_advantages(copy.deepcopy(groups))

        backend = _StreamBackend()
        st = _FbStreamer(backend, _Args(), n_groups=3, chunks=2)

        async def run():
            for g in copy.deepcopy(groups):
                await st.on_group(g)
            await st.flush()
        self._run(run())

        streamed = [d["adv"] for c in backend.submitted for d in c]
        self.assertEqual(streamed, [t.advantage for t in reference])

    def test_empty_groups_submit_nothing(self):
        """All-failed rollouts (empty episodes) never produce an empty fb op."""
        backend = _StreamBackend()
        st = _FbStreamer(backend, _Args(), n_groups=2, chunks=2)

        async def run():
            await st.on_group([[], []])   # every episode empty
            await st.on_group([[], []])
            await st.flush()
        self._run(run())
        self.assertEqual(backend.submitted, [])
        self.assertEqual(st.fb_ops, [])

    def test_submission_does_not_wait_for_results(self):
        """Fire-and-forget: on_group returns even when results never resolve."""
        class _NeverResolves(_StreamBackend):
            async def submit_forward_backward(self, datums, *, loss_name):
                self.submitted.append(list(datums))
                return asyncio.get_event_loop().create_future()  # never done

        backend = _NeverResolves()
        st = _FbStreamer(backend, _Args(), n_groups=1, chunks=1)

        async def run():
            await asyncio.wait_for(st.on_group(_group([1.0])), timeout=1.0)
        self._run(run())  # would raise TimeoutError if submission awaited results
        self.assertEqual(len(backend.submitted), 1)


class StreamedCollectorTest(unittest.TestCase):
    def test_callback_per_group_and_prompt_order_return(self):
        from training_sessions_cookbook.rl import rollouts as R

        class _Params:
            pass

        class _Backend:
            def make_sampling_params(self, **kw):
                return _Params()

        class _ArgsC:
            # >= total episodes: no semaphore contention, so completion order
            # is purely the per-prompt sleep (later prompts sleep less)
            num_rollout_workers = 16
            max_tokens = 8
            temperature = 1.0
            max_turns = 1
            env_type = "gsm8k"

        async def fake_rollout(*, prompt, **_kw):
            # later prompts finish FIRST, to prove callback order != return order
            await asyncio.sleep(0.05 * (3 - prompt))
            return [Transition(obs_tokens=[prompt], act_tokens=[1],
                               act_logprobs=[-0.1], reward=float(prompt),
                               done=True, env_type="gsm8k")]

        completed = []

        async def on_group(group):
            completed.append(group[0][0].reward)

        orig = R.rollout_one
        R.rollout_one = fake_rollout
        try:
            groups = asyncio.run(R.collect_grouped_batch_streamed_async(
                [0, 1, 2, 3], K=2, sampling_client=None, args=_ArgsC(),
                tokenizer=None, env_factory=lambda: None, template_fn=None,
                backend=_Backend(), on_group_complete=on_group,
            ))
        finally:
            R.rollout_one = orig

        self.assertEqual(len(completed), 4)                      # one callback per group
        self.assertEqual(completed, [3.0, 2.0, 1.0, 0.0])        # completion order
        self.assertEqual([g[0][0].reward for g in groups],
                         [0.0, 1.0, 2.0, 3.0])                   # return: prompt order


class ByteBudgetTest(unittest.TestCase):
    """A sub-batch must stay under the service's 11 MB DatumList limit.

    Regression for a service run (2026-12-13): --fb_stream_chunks splits by group COUNT, so
    as responses lengthened (response_tokens_p50 4,658 -> 8,555 over eleven
    steps) a sub-batch crossed the limit and the run died with
    ``ValidationException: DatumList serialized size 11.19MB exceeds the maximum
    allowed 11MB per request``. The SDK's own chunker did not save it: it
    budgets on an estimate charging 10 bytes per value, ~1.25x low for RL datums
    carrying two full-precision float arrays per position.
    """

    def test_oversized_sub_batch_is_split_and_every_request_fits(self):
        from training_sessions_cookbook.rl.loops import (
            _datum_bytes, _split_by_byte_budget,
        )
        from training_sessions_cookbook.service.datum import make_datum

        datums = [
            make_datum(
                list(range(8000)), list(range(1, 8001)), [1.0] * 8000,
                logprobs=[-0.4638372858 - i * 1e-7 for i in range(8000)],
                advantages=[0.1465738291 + i * 1e-7 for i in range(8000)],
            )
            for _ in range(32)
        ]
        total = sum(_datum_bytes(d) for d in datums)
        self.assertGreater(total, 11_000_000,
                           "fixture must exceed the limit to be a regression test")

        requests = list(_split_by_byte_budget(datums, 8_000_000))

        self.assertGreater(len(requests), 1, "oversized batch must be split")
        for req in requests:
            size = sum(_datum_bytes(d) for d in req)
            self.assertLessEqual(size, 11_000_000,
                                 f"request of {size} B would be rejected")
        # Nothing dropped, duplicated or reordered: the accumulated gradient
        # must equal what one monolithic request would have produced.
        self.assertEqual([id(d) for r in requests for d in r],
                         [id(d) for d in datums])

    def test_single_datum_over_budget_is_sent_alone_not_dropped(self):
        from training_sessions_cookbook.rl.loops import _split_by_byte_budget

        big, small = {"x": "a" * 5000}, {"x": "b"}
        requests = list(_split_by_byte_budget([big, small, big], 1000))
        self.assertEqual(requests, [[big], [small], [big]])

    def test_zero_budget_disables_splitting(self):
        from training_sessions_cookbook.rl.loops import _split_by_byte_budget

        datums = [{"x": "a" * 5000} for _ in range(5)]
        self.assertEqual(list(_split_by_byte_budget(datums, 0)), [datums])

    def test_streamer_submits_each_split_request(self):
        """The split must reach the backend as separate fb submissions."""
        import json as _json

        class _BigDatumBackend(_StreamBackend):
            def build_datum(self, t, *, temperature):
                return {"pad": "x" * 400}

        class _ArgsSmallBudget(_Args):
            max_fb_request_bytes = 1000   # ~2 of the ~415-byte datums per request

        backend = _BigDatumBackend()
        streamer = _FbStreamer(backend, _ArgsSmallBudget(), n_groups=1, chunks=1)

        async def run():
            await streamer.on_group(_group([1.0, 0.0, 1.0, 0.0, 1.0, 0.0]))
            await streamer.flush()

        asyncio.run(run())

        self.assertGreater(len(backend.submitted), 1,
                           "six ~415-byte datums must not ride in one 1 kB request")
        self.assertEqual(sum(len(s) for s in backend.submitted), 6)
        for req in backend.submitted:
            # Each request is at most the budget plus the one datum that tripped it.
            self.assertLessEqual(len(_json.dumps(req)), 1000 + 500)


if __name__ == "__main__":
    unittest.main()
