"""TrainerPort: orchestrates the optimization loop over the other ports.

See DESIGN section 4.4. The trainer wires together the model, dataset,
objective, and reward; it holds no framework-specific logic that could not be
swapped by choosing a different adapter.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from nl2dsl.domain.models import Model, TrainConfig, TrainReport
from nl2dsl.ports.dataset_port import DatasetPort
from nl2dsl.ports.reward_port import RewardPort
from nl2dsl.ports.rl_objective_port import RLObjectivePort


@runtime_checkable
class TrainerPort(Protocol):
    """Run the optimization loop and evaluate; returns metrics/checkpoints."""

    def train(
        self,
        model: Model,
        data: DatasetPort,
        objective: RLObjectivePort,
        reward: RewardPort,
        config: TrainConfig,
    ) -> TrainReport:
        """Run the training loop, returning a report with metrics/checkpoints."""
        ...

    def eval_step(
        self,
        model: Model,
        data: DatasetPort,
        reward: RewardPort,
        config: TrainConfig,
    ) -> dict[str, float]:
        """Evaluate the current model and return a metrics mapping."""
        ...
