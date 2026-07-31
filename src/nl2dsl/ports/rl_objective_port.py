"""RLObjectivePort: the RL update objective (GRPO baseline, IcePop decorator).

See DESIGN sections 4.3 and 5. The GRPO baseline implements this port directly;
IcePop is a decorator that wraps a GRPO instance and applies per-token masking
of the train/inference ratio ``k = pi_train / pi_infer`` (keep gradient only
when ``k in [alpha, beta]``, zero otherwise), the GRPO clip term, and the KL
penalty. Selecting plain GRPO vs. IcePop-decorated GRPO is a configuration
choice so that LoRA/DoRA/IcePop comparisons stay controlled.

The masking/clipping math is implemented behind this port in a later feature.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from nl2dsl.domain.models import ObjectiveOutput, PolicyStats, RolloutBatch


@runtime_checkable
class RLObjectivePort(Protocol):
    """Compute the scalar loss plus diagnostics for one update step.

    Invariant: masked tokens (those whose ratio ``k`` falls outside the IcePop
    band) contribute no gradient to the update.
    """

    def compute(self, batch: RolloutBatch, stats: PolicyStats) -> ObjectiveOutput:
        """Return the loss and diagnostics for the given rollouts and stats."""
        ...
