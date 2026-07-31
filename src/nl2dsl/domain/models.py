"""Pure-Python domain data models shared across the ports.

These are framework-agnostic dataclasses and enums. This module MUST NOT import
any ML framework (no ``torch``/``transformers``/``peft``) so that the domain
core and the port contracts stay importable with only the base install.

Framework objects that the ports pass around but the domain never introspects
(a loaded model, an optimizer parameter, a tokenizer) are represented by the
opaque ``Model`` / ``Parameter`` aliases below. Concrete adapters refine these
to real tensor/framework types behind the ports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# Opaque aliases for framework-owned objects the domain never inspects.
# Adapters bind these to concrete types (e.g. torch.nn.Module) internally.
Model = Any
Parameter = Any

# Per-token log-probabilities for a batch of sequences: one list per sequence.
LogProbs = list[list[float]]


class AdapterKind(str, Enum):
    """Swappable PEFT/adapter strategy selected by configuration."""

    LORA = "lora"
    DORA = "dora"


class Policy(str, Enum):
    """Which policy a set of log-probabilities is evaluated under.

    The train/inference split is what lets the RL objective form the per-token
    ratio ``k = pi_train / pi_infer`` (see IcePop, DESIGN section 5). The
    reference policy backs the KL penalty term.
    """

    TRAIN = "train"
    INFER = "infer"
    REFERENCE = "reference"


@dataclass(frozen=True)
class TaskSpec:
    """A verifiable specification the :class:`RewardPort` oracle checks against.

    ``kind`` names the DSL grammar (e.g. ``"regex"``, ``"sql"``, ``"config"``)
    and ``reference`` carries whatever the oracle needs to decide correctness
    objectively (a canonical answer, test cases, a schema, ...).
    """

    kind: str
    reference: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Sample:
    """A single supervised training example: an NL prompt and its DSL target."""

    prompt: str
    target: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Example:
    """An evaluation example: an NL prompt plus the oracle-checkable task."""

    prompt: str
    task: TaskSpec


# A training batch is simply a list of samples; kept as an alias so the port
# signatures read naturally while staying dependency-free.
Batch = list[Sample]


@dataclass
class Rollout:
    """One sampled generation and the per-token signals needed for RL.

    ``token_logprobs_train`` and ``token_logprobs_infer`` are the per-token
    log-probabilities under the train and inference policies respectively; their
    ratio yields ``k`` for IcePop masking. ``advantages`` are the per-token
    advantage estimates used by the GRPO-style objective.
    """

    prompt: str
    generated: str
    token_logprobs_train: list[float] = field(default_factory=list)
    token_logprobs_infer: list[float] = field(default_factory=list)
    advantages: list[float] = field(default_factory=list)


@dataclass
class RolloutBatch:
    """A group of rollouts (e.g. the ``G`` samples per prompt in GRPO)."""

    rollouts: list[Rollout] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.rollouts)


@dataclass(frozen=True)
class RewardResult:
    """Outcome of an oracle check: a scalar reward plus a pass/fail verdict.

    ``passed`` is the objective, deterministic verdict from the oracle;
    ``score`` is the scalar reward fed to the RL objective; ``detail`` carries
    a human-readable explanation (e.g. a compiler/parser error message).
    """

    score: float
    passed: bool
    detail: str = ""


@dataclass
class PolicyStats:
    """Per-token statistics for one update step.

    Exposes the train, inference, and reference log-probabilities (so the ratio
    ``k`` and the KL term can be formed) alongside the per-token advantages.
    """

    token_logprobs_train: LogProbs = field(default_factory=list)
    token_logprobs_infer: LogProbs = field(default_factory=list)
    token_logprobs_ref: LogProbs = field(default_factory=list)
    advantages: LogProbs = field(default_factory=list)


@dataclass
class ObjectiveOutput:
    """The scalar loss for one update step plus optional diagnostics."""

    loss: float
    diagnostics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class AdapterConfig:
    """Configuration for a LoRA/DoRA adapter."""

    kind: AdapterKind
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IcePopConfig:
    """IcePop RL-stage stabilizer configuration (DESIGN section 5).

    ``alpha``/``beta`` bound the per-token train/inference ratio ``k``; tokens
    with ``k`` outside ``[alpha, beta]`` are gated out (contribute no surrogate
    gradient). Defaults follow the Ring-1T paper. ``kl_coeff`` is the ``gamma``
    weight on the KL penalty and ``clip_epsilon`` the GRPO/PPO clip bound. The
    masking math itself is implemented behind the RLObjectivePort in a later
    feature.
    """

    alpha: float = 0.5
    beta: float = 5.0
    kl_coeff: float = 0.0
    clip_epsilon: float = 0.2


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for loading a base model via the ModelBackendPort."""

    model_name: str
    dtype: str = "float32"
    device: str = "cpu"
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DataConfig:
    """Configuration for the DatasetPort (paths, split, batching, seed)."""

    path: str = ""
    split: str = "train"
    batch_size: int = 8
    seed: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainConfig:
    """Top-level training configuration passed to the TrainerPort.

    ``group_size`` is the GRPO group size ``G`` (rollouts per prompt). When
    ``icepop`` is set the objective is the IcePop-decorated GRPO variant;
    otherwise the plain GRPO baseline is used, keeping LoRA/DoRA/IcePop
    comparisons controlled.
    """

    adapter: AdapterConfig
    learning_rate: float = 1e-4
    steps: int = 1000
    group_size: int = 8
    icepop: IcePopConfig | None = None
    seed: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainReport:
    """Metrics and checkpoint references produced by a training run."""

    steps_completed: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    checkpoints: list[str] = field(default_factory=list)
