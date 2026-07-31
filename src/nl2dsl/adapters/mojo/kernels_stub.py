"""Mojo hot-path kernel stub with a mandatory Python fallback.

DESIGN sections 6.3 and 7. Mojo is an *optional* accelerator for hot-path
kernels (adapter matmuls and the per-token IcePop ratio masking), where its FFI
and GPU access are strongest. It is never load-bearing.

Because Mojo is in early stable release, its packages/ABI/language surface may
shift erratically. This adapter therefore treats Mojo as *substitutable*: it
checks :func:`nl2dsl.capability.mojo_available` and guards any Mojo import with
``try/except`` so that an absent toolchain OR an ABI/package mismatch degrades
to the pure-Python kernels rather than breaking. A Mojo module is never imported
at top level.

The fallback masking delegates to the reference :func:`icepop_mask` /
:func:`icepop_mask_seq`, so the accelerator and the reference agree bit-for-bit
(asserted by ``tests/test_fallback_invariant.py``).
"""

from __future__ import annotations

from nl2dsl import capability
from nl2dsl.adapters.python.grpo_icepop import icepop_mask, icepop_mask_seq

__all__ = ["MojoKernelAdapter"]


class MojoKernelAdapter:
    """Hot-path kernels backed by Mojo when available, else pure Python.

    Construct via :meth:`create` (or the constructor) to run capability
    detection. When Mojo is unavailable or its surface has shifted,
    :attr:`using_fallback` is True and the kernels delegate to the reference
    Python implementations. The Mojo-backed path is a stub in this pass.
    """

    def __init__(self, *, force_python: bool = False) -> None:
        """Detect Mojo and select the backend; never raises on a missing toolchain."""
        self.using_fallback = True
        self._module = None
        if not force_python and capability.mojo_available():
            self._module = self._try_load_module()
            self.using_fallback = self._module is None

    @classmethod
    def create(cls, *, force_python: bool = False) -> MojoKernelAdapter:
        """Factory mirroring the constructor's capability-checked selection."""
        return cls(force_python=force_python)

    @property
    def backend(self) -> str:
        """Return the selected backend name: ``"mojo"`` or ``"python"``."""
        return "python" if self.using_fallback else "mojo"

    @staticmethod
    def _try_load_module() -> object | None:
        """Attempt to load the Mojo kernel module; return None on any failure.

        The import is intentionally local and defensive. Mojo is early stable
        release, so a missing toolchain OR an ABI/package mismatch surfaces here
        as an exception and is deliberately downgraded to the Python fallback.
        """
        try:  # pragma: no cover - Mojo is absent in the reference environment
            import max  # type: ignore[import-not-found]

            return max
        except Exception:
            return None

    def mask_ratio(self, k: float, alpha: float = 0.5, beta: float = 5.0) -> float:
        """Per-token IcePop mask; fallback delegates to :func:`icepop_mask`."""
        return icepop_mask(k, alpha, beta)

    def mask_ratios(self, ks: list[float], alpha: float = 0.5, beta: float = 5.0) -> list[float]:
        """Token-wise IcePop mask over a sequence; fallback uses :func:`icepop_mask_seq`."""
        return icepop_mask_seq(ks, alpha, beta)
