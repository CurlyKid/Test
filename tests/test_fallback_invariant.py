"""The architectural invariant: Mojo/Julia are optional, never load-bearing.

With Julia/Mojo absent (as in CI) the accelerator adapters must select their
pure-Python fallback, still satisfy their contracts, and produce correct
results. The Mojo kernel masking must equal the pure-Python reference exactly.
All adapter modules must import WITHOUT torch/transformers/peft installed.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys

import pytest

from nl2dsl import capability
from nl2dsl.adapters.julia.optimizer_stub import JuliaOptimizerAdapter
from nl2dsl.adapters.mojo.kernels_stub import MojoKernelAdapter
from nl2dsl.adapters.python.grpo_icepop import icepop_mask, icepop_mask_seq
from nl2dsl.capability import DISABLE_JULIA_ENV, DISABLE_MOJO_ENV

# Every adapter module must be import-safe without the ``ml`` extra.
ADAPTER_MODULES = [
    "nl2dsl.adapters.python.grpo_icepop",
    "nl2dsl.adapters.python.reward_oracle",
    "nl2dsl.adapters.python.lora_adapter",
    "nl2dsl.adapters.python.dora_adapter",
    "nl2dsl.adapters.python.model_backend",
    "nl2dsl.adapters.python.torch_objective",
    "nl2dsl.adapters.python.dataset",
    "nl2dsl.adapters.python.hf_trainer",
    "nl2dsl.adapters.julia.optimizer_stub",
    "nl2dsl.adapters.mojo.kernels_stub",
    "nl2dsl.eval.harness",
]


@pytest.fixture(autouse=True)
def _force_accelerators_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force Julia/Mojo detection off so the Python fallback path is exercised."""
    monkeypatch.setenv(DISABLE_JULIA_ENV, "1")
    monkeypatch.setenv(DISABLE_MOJO_ENV, "1")


def test_adapter_modules_import_without_ml_extra() -> None:
    # In-process: every adapter module imports cleanly on the base path.
    for name in ADAPTER_MODULES:
        module = importlib.import_module(name)
        assert module is not None
    # Importing the adapters must not pull in the heavy ML stack. This is
    # checked in a FRESH subprocess so the assertion holds even when the wider
    # pytest session has already imported torch for the ml-gated tests (which
    # would otherwise pollute this process's ``sys.modules``). This mirrors the
    # NFR2 guard command in the feature verification steps.
    imports = "; ".join(f"import {name}" for name in ADAPTER_MODULES)
    code = (
        f"import sys; {imports}; "
        "heavy = {'torch', 'transformers', 'peft'} & set(sys.modules); "
        "assert not heavy, sorted(heavy)"
    )
    env = {**os.environ, DISABLE_JULIA_ENV: "1", DISABLE_MOJO_ENV: "1"}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_julia_adapter_selects_python_fallback() -> None:
    adapter = JuliaOptimizerAdapter.create()
    assert adapter.using_fallback is True
    assert adapter.backend == "python"
    # Fallback still produces correct results.
    assert adapter.reduce_scores([1.0, 0.0, 1.0, 0.0]) == 0.5
    assert adapter.reduce_scores([]) == 0.0


def test_mojo_adapter_selects_python_fallback() -> None:
    adapter = MojoKernelAdapter.create()
    assert adapter.using_fallback is True
    assert adapter.backend == "python"


def test_mojo_masking_equals_pure_python_reference() -> None:
    adapter = MojoKernelAdapter.create()
    for k in [0.0, 0.4, 0.5, 1.0, 2.5, 5.0, 6.0, 42.0]:
        assert adapter.mask_ratio(k) == icepop_mask(k)
    ks = [0.1, 0.5, 1.0, 5.0, 6.0]
    assert adapter.mask_ratios(ks) == icepop_mask_seq(ks)
    # Custom bounds must also agree.
    assert adapter.mask_ratios(ks, alpha=0.3, beta=2.0) == icepop_mask_seq(ks, alpha=0.3, beta=2.0)


def test_mojo_bridge_failure_degrades_to_python(monkeypatch: pytest.MonkeyPatch) -> None:
    # Toolchain reports available, but loading the Mojo module raises (the
    # early-stable ABI/package drift the design anticipates). The adapter must
    # still fall back to Python instead of breaking.
    monkeypatch.setattr(capability, "mojo_available", lambda: True)
    adapter = MojoKernelAdapter.create()
    assert adapter.using_fallback is True
    assert adapter.backend == "python"
    # Fallback kernels still match the reference exactly.
    assert adapter.mask_ratio(1.0) == icepop_mask(1.0)


def test_julia_bridge_failure_degrades_to_python(monkeypatch: pytest.MonkeyPatch) -> None:
    # Same failure mode for Julia: bridge reported available but import fails.
    monkeypatch.setattr(capability, "julia_available", lambda: True)
    adapter = JuliaOptimizerAdapter.create()
    assert adapter.using_fallback is True
    assert adapter.backend == "python"
    assert adapter.reduce_scores([1.0, 0.0]) == 0.5
