"""ML-gated smoke test for the end-to-end experiment entry point.

Requires the ``ml`` extra (torch/transformers/peft) and matplotlib. The
``importorskip`` guards make the base/CI (dev-only) suite skip this module so it
stays green without the heavy stack installed.

It runs the ``smoke`` preset (tiny-gpt2) for >=1 RL step over two conditions
into a tmp dir and asserts a valid ``metrics.json`` with the expected keys and
finite values. It is intentionally tiny and fast.
"""

from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from nl2dsl.experiment import run_experiment, smoke_config, write_outputs  # noqa: E402

_EXPECTED_KEYS = (
    "oracle_pass_rate",
    "exact_match_rate",
    "mean_reward",
    "wall_clock_s",
    "train_reward_mean",
    "final_reward_mean",
    "masked_fraction_mean",
    "masked_fraction_final",
    "mean_kl_mean",
    "mean_kl_final",
)


def test_smoke_experiment_writes_valid_metrics(tmp_path, monkeypatch) -> None:
    # Run inside the tmp dir so RESULTS.md (written relative to cwd) never
    # clobbers the repo-root RESULTS.md.
    monkeypatch.chdir(tmp_path)
    config = smoke_config(
        conditions=("sft_baseline", "icepop_lora"),
        rl_steps=1,
        output_dir="results",
    )

    results = run_experiment(config)
    write_outputs(config, results)

    metrics_file = tmp_path / "results" / "metrics.json"
    assert metrics_file.is_file()
    data = json.loads(metrics_file.read_text())
    assert set(data) == {"config", "conditions"}

    conditions = data["conditions"]
    assert set(conditions) == {"sft_baseline", "icepop_lora"}

    for row in conditions.values():
        for key in _EXPECTED_KEYS:
            assert key in row, key
            assert math.isfinite(float(row[key])), key

    # The RL condition actually ran at least one step; the SFT baseline did not.
    assert conditions["icepop_lora"]["rl_enabled"] is True
    assert conditions["sft_baseline"]["rl_enabled"] is False

    assert (tmp_path / "results" / "plots").is_dir()
    assert (tmp_path / "RESULTS.md").is_file()
