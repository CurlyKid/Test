"""Pure-Python fine-tuning/RL orchestrator.

:class:`FineTuneLoop` wires the six ports together via dependency injection and
expresses the abstract flow:

    dataset -> generate rollouts (ModelBackendPort) -> reward (RewardPort)
            -> objective (RLObjectivePort) -> trainer step (TrainerPort)

The concrete numerical work lives behind the ports; this module contains no ML
framework imports and no framework-specific logic. Method bodies are skeletal
at this stage: the wiring, signatures, and types are complete, and the actual
optimization is delegated to the injected :class:`TrainerPort`.
"""

from __future__ import annotations

from dataclasses import dataclass

from nl2dsl.domain.models import (
    AdapterConfig,
    DataConfig,
    Example,
    Model,
    ModelConfig,
    RewardResult,
    TrainConfig,
    TrainReport,
)
from nl2dsl.ports.adapter_port import AdapterPort
from nl2dsl.ports.dataset_port import DatasetPort
from nl2dsl.ports.model_backend_port import ModelBackendPort
from nl2dsl.ports.reward_port import RewardPort
from nl2dsl.ports.rl_objective_port import RLObjectivePort
from nl2dsl.ports.trainer_port import TrainerPort


@dataclass
class FineTuneLoop:
    """Orchestrates a fine-tuning/RL run over the six injected ports.

    The domain core is unaware of which concrete adapter backs each port
    (Python reference, Julia, or Mojo); it depends only on the port contracts.
    """

    backend: ModelBackendPort
    adapter: AdapterPort
    reward: RewardPort
    objective: RLObjectivePort
    trainer: TrainerPort
    dataset: DatasetPort

    def prepare_model(self, model_config: ModelConfig, adapter_config: AdapterConfig) -> Model:
        """Load the base model and wrap it with the configured adapter."""
        model = self.backend.load(model_config)
        return self.adapter.apply(model, adapter_config)

    def run(
        self,
        model_config: ModelConfig,
        adapter_config: AdapterConfig,
        data_config: DataConfig,
        train_config: TrainConfig,
    ) -> TrainReport:
        """Prepare the model and delegate the optimization loop to the trainer.

        Loads and adapts the model, then hands control to the injected
        :class:`TrainerPort`, which drives the dataset -> rollout -> reward ->
        objective cycle using the ports supplied to this loop.
        """
        model = self.prepare_model(model_config, adapter_config)
        return self.trainer.train(
            model=model,
            data=self.dataset,
            objective=self.objective,
            reward=self.reward,
            config=train_config,
        )

    def evaluate(
        self,
        model: Model,
        data_config: DataConfig,
    ) -> list[RewardResult]:
        """Score the model on the eval split via generation + oracle reward.

        Mirrors the eval-harness flow: pull eval examples, generate candidates,
        and oracle-check each against its task spec. Returned results are
        directly comparable across LoRA/DoRA/IcePop runs.
        """
        examples: list[Example] = list(self.dataset.eval_examples(data_config))
        if not examples:
            return []
        prompts = [ex.prompt for ex in examples]
        candidates = self.backend.generate(model, prompts)
        tasks = [ex.task for ex in examples]
        return list(self.reward.batch_score(candidates, tasks))
