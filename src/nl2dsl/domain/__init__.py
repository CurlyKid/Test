"""Pure-Python domain core.

Contains the framework-agnostic training/eval loop (:class:`FineTuneLoop`) and
the shared data models. Depends only on port interfaces, never on concrete
adapters or ML frameworks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nl2dsl.domain.models import (
    AdapterConfig,
    AdapterKind,
    Batch,
    DataConfig,
    Example,
    IcePopConfig,
    LogProbs,
    Model,
    ModelConfig,
    ObjectiveOutput,
    Parameter,
    Policy,
    PolicyStats,
    RewardResult,
    Rollout,
    RolloutBatch,
    Sample,
    TaskSpec,
    TrainConfig,
    TrainReport,
)

if TYPE_CHECKING:
    from nl2dsl.domain.training_loop import FineTuneLoop


def __getattr__(name: str) -> Any:
    # Lazily expose FineTuneLoop to avoid a circular import: the port modules
    # import domain.models (triggering this package init), while training_loop
    # imports the ports. Deferring the import breaks that cycle.
    if name == "FineTuneLoop":
        from nl2dsl.domain.training_loop import FineTuneLoop

        return FineTuneLoop
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AdapterConfig",
    "AdapterKind",
    "Batch",
    "DataConfig",
    "Example",
    "FineTuneLoop",
    "IcePopConfig",
    "LogProbs",
    "Model",
    "ModelConfig",
    "ObjectiveOutput",
    "Parameter",
    "Policy",
    "PolicyStats",
    "RewardResult",
    "Rollout",
    "RolloutBatch",
    "Sample",
    "TaskSpec",
    "TrainConfig",
    "TrainReport",
]
