"""RLObjectivePort: the RL update objective (GRPO baseline, IcePop decorator).

See DESIGN sections 4.3 and 5. The GRPO baseline implements this port directly;
IcePop is a decorator that wraps a GRPO instance and gates the clipped
surrogate by the train/inference ratio ``k = pi_train / pi_infer`` (keep the
surrogate gradient only when ``k in [alpha, beta]``, zero otherwise), plus the
GRPO clip term and the KL penalty. Selecting plain GRPO vs. IcePop-decorated
GRPO is a configuration choice so that LoRA/DoRA/IcePop comparisons stay
controlled.

The gating/clipping math is implemented behind this port in a later feature.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from nl2dsl.domain.models import ObjectiveOutput, PolicyStats, RolloutBatch


@runtime_checkable
class RLObjectivePort(Protocol):
    """Compute the scalar loss plus diagnostics for one update step.

    Invariant: masked tokens (those whose ratio ``k`` falls outside the IcePop
    band) contribute no surrogate gradient to the update. A ``gamma * KL``
    penalty term, when enabled, still applies to every token regardless of the
    gate, since it constrains the policy against the reference independently of
    the surrogate.
    """

    def compute(self, batch: RolloutBatch, stats: PolicyStats) -> ObjectiveOutput:
        """Return the loss and diagnostics for the given rollouts and stats."""
        ...
