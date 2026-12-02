"""--max_budget_usd: the pilot prints the fit, the real run stops at the budget."""

import asyncio
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_backend_loop import MockBackend, _args, _run  # noqa: E402

from training_sessions_cookbook.rl import loops  # noqa: E402
from training_sessions_cookbook.rl import train as rl  # noqa: E402


def _parse(*extra):
    return rl.parse_with_config(rl.build_parser(), ["--base_model", "Qwen/Qwen3-8B", *extra])


def test_flag_defaults_to_none_and_parses_a_float():
    assert _parse().max_budget_usd is None
    assert _parse("--max_budget_usd", "5").max_budget_usd == 5.0
    assert _parse("--max_budget_usd", "5", "--pilot_samples", "8").max_budget_usd == 5.0


def test_flag_help_is_full_sentences():
    action = next(a for a in rl.build_parser()._actions if a.dest == "max_budget_usd")
    assert action.help == (
        "Stop the run when its spend at list price reaches this many USD. The step in progress when the "
        "budget is reached still finishes and is billed."
    )


class _Guard:
    def __init__(self, fail_at=None):
        self.checks, self.fail_at, self.stopped = 0, fail_at, False

    def check(self):
        self.checks += 1
        if self.fail_at is not None and self.checks >= self.fail_at:
            raise loops.BudgetExceededError("BudgetExceeded: $5.0100 >= $5.00", "arn:pkg/resume", 5.01)

    def stop(self):
        self.stopped = True


def test_loop_checks_the_budget_after_every_train_step(tmp_path):
    guard = _Guard()
    backend = MockBackend()
    env_factory = rl.get_env_factory("gsm8k", _args(tmp_path))
    asyncio.run(
        rl.run_training(
            _args(tmp_path),
            backend,
            [{"question": "What is 6*7?", "answer": "42"} for _ in range(4)],
            tokenizer=backend.tokenizer,
            env_factory=env_factory,
            template_fn=rl.apply_qwen3_general,
            budget_guard=guard,
        )
    )
    assert backend.train_steps == 2 and guard.checks == 2


def test_loop_stops_when_the_guard_raises(tmp_path):
    guard = _Guard(fail_at=2)
    backend = MockBackend()
    env_factory = rl.get_env_factory("gsm8k", _args(tmp_path))
    with pytest.raises(loops.BudgetExceededError) as err:
        asyncio.run(
            rl.run_training(
                _args(tmp_path),
                backend,
                [{"question": "What is 6*7?", "answer": "42"} for _ in range(4)],
                tokenizer=backend.tokenizer,
                env_factory=env_factory,
                template_fn=rl.apply_qwen3_general,
                budget_guard=guard,
            )
        )
    assert backend.train_steps == 2 and guard.checks == 2
    assert err.value.last_saved_state_path == "arn:pkg/resume"


def test_loop_without_a_budget_runs_as_before(tmp_path):
    backend = MockBackend()
    _run(_args(tmp_path), backend)
    assert backend.train_steps == 2


def test_budget_guard_is_none_without_a_budget_or_for_a_pilot():
    assert loops.budget_guard(SimpleNamespace(max_budget_usd=None), object()) is None
    assert loops.budget_guard(SimpleNamespace(max_budget_usd=5.0, pilot_samples=8), object()) is None


def test_budget_guard_wraps_the_backends_clients(monkeypatch):
    made = {}

    class FakeGuard:
        def __init__(self, service_client, training_client, **kw):
            made.update(service_client=service_client, training_client=training_client, **kw)

    monkeypatch.setattr(loops, "BudgetGuard", FakeGuard)
    args = SimpleNamespace(max_budget_usd=5.0, base_model_arn="arn:model", region="us-east-1")
    backend = SimpleNamespace(service_client="svc", training_client="tc")
    assert isinstance(loops.budget_guard(args, backend), FakeGuard)
    assert made == dict(
        service_client="svc",
        training_client="tc",
        max_budget_usd=5.0,
        base_model="arn:model",
        region="us-east-1",
    )


def test_budget_stop_message_names_the_resume_package():
    e = loops.BudgetExceededError("BudgetExceeded: $5.0100 >= $5.00; session stopped", "arn:pkg/resume", 5.01)
    msg = loops.budget_stop_message(e)
    assert msg == (
        "The run stopped at its budget: BudgetExceeded: $5.0100 >= $5.00; session stopped. "
        "Resume from the saved checkpoint arn:pkg/resume."
    )
    e = loops.BudgetExceededError("BudgetExceeded: $5.0100 >= $5.00; session stopped", None, 5.01)
    assert loops.budget_stop_message(e) == (
        "The run stopped at its budget: BudgetExceeded: $5.0100 >= $5.00; session stopped. "
        "No checkpoint could be saved before the stop."
    )


def test_run_async_exits_cleanly_when_the_budget_is_reached(tmp_path, monkeypatch, capsys):
    from unittest import mock

    backend = MockBackend()
    backend.training_client = backend.service_client = mock.Mock()
    guard = _Guard(fail_at=1)
    manager = mock.Mock(maybe_save_async=mock.AsyncMock(), finalize_async=mock.AsyncMock())
    monkeypatch.setattr(rl, "make_backend", lambda name, args: backend)
    monkeypatch.setattr(rl, "budget_guard", lambda args, b: guard)
    monkeypatch.setattr(rl.checkpoint_utils, "CheckpointManager", lambda *a, **k: manager)
    save = mock.AsyncMock()
    monkeypatch.setattr(rl.checkpoint_utils, "save_checkpoint_async", save)
    args = _parse(
        "--max_budget_usd", "5", "--max_steps", "3", "--batch_size", "2", "--responses_per_prompt", "2",
        "--max_tokens", "32", "--max_turns", "1", "--run_name", "budget-run", "--output_dir", str(tmp_path),
    )
    rl.run(args)  # no exception: the process exits with code 0
    out = capsys.readouterr().out
    assert "The run stopped at its budget: BudgetExceeded: $5.0100 >= $5.00. " in out
    assert "Resume from the saved checkpoint arn:pkg/resume." in out
    assert backend.train_steps == 1 and backend.closed and guard.stopped
    save.assert_not_called()
