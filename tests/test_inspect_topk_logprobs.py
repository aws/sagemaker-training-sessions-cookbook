"""tools/inspect_topk_logprobs.py flag handling: --config loads a saved run, flags win, account values stay out."""

import json
import os
import sys

import pytest

# Make the tools/ directory importable so we can import inspect_topk_logprobs.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import inspect_topk_logprobs as tool  # noqa: E402

ROLE = ["--role_arn", "arn:aws:iam::123456789012:role/Example"]


def write(tmp_path, cfg):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    return str(path)


def test_config_supplies_the_model_and_flags_override_it(tmp_path):
    cfg = write(tmp_path, {"base_model": "Qwen/Qwen3.6-27B", "k": 5, "max_tokens": 512, "compare_compute_logprobs": True})
    args = tool.parse_args(["--config", cfg, "--k", "20", *ROLE])
    assert args.base_model == "Qwen/Qwen3.6-27B"       # from the file (satisfies the required choice)
    assert args.k == 20                                # command line wins over the file
    assert args.compare_compute_logprobs is True


def test_saved_config_round_trips_without_account_values(tmp_path):
    args = tool.parse_args(["--base_model", "Qwen/Qwen3.5-9B", "--k", "8", "--output", str(tmp_path / "t.json"), *ROLE])
    saved = tool.saved_config(args)
    assert "role_arn" not in saved and "output" not in saved and "config" not in saved
    again = tool.parse_args(["--config", write(tmp_path, saved), *ROLE])
    assert tool.saved_config(again) == saved


def test_exactly_one_model_source_is_required(tmp_path):
    with pytest.raises(SystemExit):
        tool.parse_args(ROLE)                                                    # neither
    with pytest.raises(SystemExit):
        tool.parse_args(["--config", write(tmp_path, {"base_model": "a", "model_package_arn": "b"}), *ROLE])


def test_out_of_range_k_from_config_is_refused(tmp_path):
    with pytest.raises(ValueError):
        tool.parse_args(["--config", write(tmp_path, {"base_model": "a", "k": 21}), *ROLE])
