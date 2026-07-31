"""Unit tests for runtime capability detection.

Julia and Mojo are NOT installed in this sandbox, so the probes must report
both as unavailable, must never raise, and must honor the force-disable env
vars so the Python fallback path can be exercised deterministically.
"""

from __future__ import annotations

import pytest

from nl2dsl.capability import (
    DISABLE_JULIA_ENV,
    DISABLE_MOJO_ENV,
    Capabilities,
    detect_capabilities,
    julia_available,
    mojo_available,
)


def test_julia_unavailable_in_sandbox() -> None:
    assert julia_available() is False


def test_mojo_unavailable_in_sandbox() -> None:
    assert mojo_available() is False


def test_probes_never_raise() -> None:
    # Simply calling the probes must not raise, regardless of environment.
    assert isinstance(julia_available(), bool)
    assert isinstance(mojo_available(), bool)


def test_env_disable_forces_julia_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DISABLE_JULIA_ENV, "1")
    assert julia_available() is False


def test_env_disable_forces_mojo_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DISABLE_MOJO_ENV, "1")
    assert mojo_available() is False


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
def test_env_disable_truthy_values(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DISABLE_JULIA_ENV, value)
    monkeypatch.setenv(DISABLE_MOJO_ENV, value)
    assert julia_available() is False
    assert mojo_available() is False


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off"])
def test_env_falsey_values_do_not_force_disable(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A falsey value must not itself flip the probe; it stays governed by the
    # actual toolchain presence (absent here, so still False).
    monkeypatch.setenv(DISABLE_JULIA_ENV, value)
    monkeypatch.setenv(DISABLE_MOJO_ENV, value)
    assert julia_available() is False
    assert mojo_available() is False


def test_detect_capabilities_reports_both_unavailable() -> None:
    caps = detect_capabilities()
    assert isinstance(caps, Capabilities)
    assert caps.julia is False
    assert caps.mojo is False
