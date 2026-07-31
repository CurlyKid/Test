"""Julia accelerator stub with a mandatory Python fallback.

DESIGN sections 6.2 and 7. Julia is an *optional* accelerator for numerically
heavy work (eval scoring at scale, optimizer experiments); it is never
load-bearing. This adapter checks :func:`nl2dsl.capability.julia_available` and,
when the Julia toolchain is absent (as in CI), transparently uses a pure-Python
fallback that satisfies the same contract.

A Julia bridge (``juliacall``/``julia``) is *never* imported at module top
level; any bridge import is deferred and guarded so that a missing or broken
toolchain degrades to the Python path instead of breaking the import.
"""

from __future__ import annotations

from collections.abc import Sequence

from nl2dsl import capability

__all__ = ["JuliaOptimizerAdapter"]


class JuliaOptimizerAdapter:
    """Numeric optimizer/eval helper backed by Julia when available, else Python.

    Construct via :meth:`create` (or the constructor) to run capability
    detection. When Julia is unavailable, :attr:`using_fallback` is True and the
    methods compute results in pure Python. The Julia-backed path is a stub in
    this pass; the point of the feature is the guaranteed fallback.
    """

    def __init__(self, *, force_python: bool = False) -> None:
        """Detect Julia and select the backend; never raises on a missing toolchain."""
        self.using_fallback = True
        self._bridge = None
        if not force_python and capability.julia_available():
            self._bridge = self._try_load_bridge()
            self.using_fallback = self._bridge is None

    @classmethod
    def create(cls, *, force_python: bool = False) -> JuliaOptimizerAdapter:
        """Factory mirroring the constructor's capability-checked selection."""
        return cls(force_python=force_python)

    @property
    def backend(self) -> str:
        """Return the selected backend name: ``"julia"`` or ``"python"``."""
        return "python" if self.using_fallback else "julia"

    @staticmethod
    def _try_load_bridge() -> object | None:
        """Attempt to load a Julia bridge; return None on any failure.

        The import is intentionally local and defensive: Julia bridge packages
        are optional and may be missing or broken, and any such failure must
        degrade to the Python fallback rather than propagate.
        """
        try:  # pragma: no cover - Julia is absent in the reference environment
            import juliacall  # type: ignore[import-not-found]

            return juliacall
        except Exception:
            return None

    def reduce_scores(self, scores: Sequence[float]) -> float:
        """Aggregate a batch of oracle scores into a mean (fallback = pure Python)."""
        values = list(scores)
        if not values:
            return 0.0
        return self._python_mean(values)

    @staticmethod
    def _python_mean(values: Sequence[float]) -> float:
        """Pure-Python reference reduction used by the fallback path."""
        return sum(values) / len(values)
