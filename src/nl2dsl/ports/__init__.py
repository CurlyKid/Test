"""Port interfaces (the hexagon boundary).

Defines the abstract contracts the domain depends on, as ``typing.Protocol``
classes (see DESIGN section 4): :class:`AdapterPort`, :class:`RewardPort`,
:class:`RLObjectivePort`, :class:`TrainerPort`, :class:`DatasetPort`, and
:class:`ModelBackendPort`. None of these modules import an ML framework.
"""

from __future__ import annotations

from nl2dsl.ports.adapter_port import AdapterPort
from nl2dsl.ports.dataset_port import DatasetPort
from nl2dsl.ports.model_backend_port import ModelBackendPort
from nl2dsl.ports.reward_port import RewardPort
from nl2dsl.ports.rl_objective_port import RLObjectivePort
from nl2dsl.ports.trainer_port import TrainerPort

__all__ = [
    "AdapterPort",
    "DatasetPort",
    "ModelBackendPort",
    "RewardPort",
    "RLObjectivePort",
    "TrainerPort",
]
