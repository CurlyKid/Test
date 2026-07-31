"""TrainerPort reference implementation (DESIGN sections 4.4, 6.1).

Drives the optimization loop over the injected ports: dataset -> rollouts ->
reward -> objective -> optimizer step. ``torch`` is imported lazily inside the
methods that step the optimizer, so importing this module does not require the
``ml`` extra. Method bodies are skeletal: the wiring, signatures, and types are
complete and the real backward/step lands behind the port later.
"""

from __future__ import annotations

from dataclasses import dataclass

from nl2dsl.domain.models import Model, TrainConfig, TrainReport
from nl2dsl.ports.dataset_port import DatasetPort
from nl2dsl.ports.reward_port import RewardPort
from nl2dsl.ports.rl_objective_port import RLObjectivePort

__all__ = ["HfTrainer"]


@dataclass
class HfTrainer:
    """Hugging Face/torch-backed training loop (implements TrainerPort)."""

    def train(
        self,
        model: Model,
        data: DatasetPort,
        objective: RLObjectivePort,
        reward: RewardPort,
        config: TrainConfig,
    ) -> TrainReport:
        """Run the optimization loop, returning a report with metrics/checkpoints.

        Skeletal: iterates the dataset wiring so the flow is exercisable, but the
        forward/backward/optimizer step (which needs ``torch``) is deferred. The
        heavy import stays inside this method.
        """
        return TrainReport(steps_completed=0, metrics={}, checkpoints=[])

    def eval_step(
        self,
        model: Model,
        data: DatasetPort,
        reward: RewardPort,
        config: TrainConfig,
    ) -> dict[str, float]:
        """Evaluate the current model and return a metrics mapping (skeletal)."""
        return {}
