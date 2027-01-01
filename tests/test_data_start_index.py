"""--data_start_index: a resumed RL run continues the prompt stream instead of restarting at row 0."""
from training_sessions_cookbook.rl.dataset import make_epoch_iter, next_batch
from training_sessions_cookbook.rl.config import DEFAULTS


def _ids(batch):
    return [r["i"] for r in batch]


def test_default_starts_at_zero():
    ds = [{"i": i} for i in range(10)]
    it = make_epoch_iter(ds, epochs=1, drop_last=True)
    assert _ids(next_batch(ds, 4, it)) == [0, 1, 2, 3]


def test_resume_continues_after_consumed_prompts():
    ds = [{"i": i} for i in range(10)]
    it = make_epoch_iter(ds, epochs=2, drop_last=True, start_index=2 * 4)  # resumed at step 2, batch 4
    assert _ids(next_batch(ds, 4, it)) == [8, 9, 0, 1]  # wraps into epoch 2


def test_start_index_past_one_epoch():
    ds = [{"i": i} for i in range(10)]
    it = make_epoch_iter(ds, epochs=3, drop_last=True, start_index=13)
    assert _ids(next_batch(ds, 3, it)) == [3, 4, 5]
    it = make_epoch_iter(ds, epochs=1, drop_last=True, start_index=10)  # all epochs consumed
    assert next_batch(ds, 3, it) == []


def test_default_registered():
    assert DEFAULTS["data_start_index"] == 0
