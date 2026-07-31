"""RewardPort: the verifiable NL->DSL oracle.

See DESIGN section 4.2. The reward is oracle-checked (compile/execute/parse and
compare against labels) rather than a learned proxy, which is what makes runs
across LoRA/DoRA/IcePop directly comparable.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from nl2dsl.domain.models import RewardResult, TaskSpec


@runtime_checkable
class RewardPort(Protocol):
    """Deterministically score candidate DSL strings against a task spec.

    Invariants: deterministic (same input -> same output), side-effect free, and
    independent of the model or policy. This objectivity is what makes strategy
    comparisons meaningful.
    """

    def score(self, candidate: str, task: TaskSpec) -> RewardResult:
        """Oracle-check one candidate DSL string against ``task``."""
        ...

    def batch_score(
        self, candidates: Sequence[str], tasks: Sequence[TaskSpec]
    ) -> Sequence[RewardResult]:
        """Vectorized convenience over :meth:`score` (parallel sequences)."""
        ...
