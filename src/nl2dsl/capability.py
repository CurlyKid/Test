"""Runtime capability detection for optional Julia/Mojo accelerators.

The failover strategy (DESIGN section 7) rests on a single contract:

    probe(backend) -> available | unavailable

Every probe here is defensive: a missing toolchain, an import failure, or a
version/ABI mismatch resolves to ``unavailable`` rather than propagating. This
guarantees the "Mojo/Julia are optional accelerators, never load-bearing"
invariant, so the Python fallback path is always reachable.

Detection can be force-disabled per backend via environment variables
(:data:`DISABLE_JULIA_ENV` / :data:`DISABLE_MOJO_ENV`), which lets tests
exercise the Python fallback deterministically regardless of what happens to be
installed on the host.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from dataclasses import dataclass

DISABLE_JULIA_ENV = "NL2DSL_DISABLE_JULIA"
DISABLE_MOJO_ENV = "NL2DSL_DISABLE_MOJO"

# Values that mean "not disabled" when the env var is present.
_FALSEY = frozenset({"", "0", "false", "no", "off"})


def _env_disabled(var: str) -> bool:
    """Return True when ``var`` is set to a truthy value (backend disabled)."""
    value = os.environ.get(var)
    if value is None:
        return False
    return value.strip().lower() not in _FALSEY


def _has_executable(*names: str) -> bool:
    """Return True if any of the named executables is on PATH; never raises."""
    try:
        return any(shutil.which(name) is not None for name in names)
    except Exception:
        return False


def _has_module(*names: str) -> bool:
    """Return True if any of the named modules is importable; never raises."""
    for name in names:
        try:
            if importlib.util.find_spec(name) is not None:
                return True
        except Exception:
            # A partially installed or broken package can raise here; treat as
            # unavailable rather than propagating.
            continue
    return False


def julia_available() -> bool:
    """Return True if a usable Julia toolchain appears to be present.

    Probes for the ``julia`` executable or a Python<->Julia bridge
    (``juliacall`` / ``julia``). Force-disabled by :data:`DISABLE_JULIA_ENV`.
    Never raises; returns False on any error or when the toolchain is absent.
    """
    if _env_disabled(DISABLE_JULIA_ENV):
        return False
    return _has_executable("julia") or _has_module("juliacall", "julia")


def mojo_available() -> bool:
    """Return True if a usable Mojo/MAX toolchain appears to be present.

    Probes for the ``mojo``/``modular`` executables or the ``max`` Python
    package. Force-disabled by :data:`DISABLE_MOJO_ENV`. Never raises; returns
    False on any error or when the toolchain is absent. Because Mojo is in early
    stable release, any ABI/package mismatch is expected to surface as an import
    failure here and is deliberately downgraded to ``unavailable``.
    """
    if _env_disabled(DISABLE_MOJO_ENV):
        return False
    return _has_executable("mojo", "modular") or _has_module("max")


@dataclass(frozen=True)
class Capabilities:
    """Snapshot of which optional accelerators are available at runtime."""

    julia: bool
    mojo: bool


def detect_capabilities() -> Capabilities:
    """Probe all optional backends and return a :class:`Capabilities` snapshot."""
    return Capabilities(julia=julia_available(), mojo=mojo_available())
