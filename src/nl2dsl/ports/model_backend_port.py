"""ModelBackendPort: load models, generate, and score log-probabilities.

See DESIGN section 4.6. ``logprobs`` can be evaluated under both the train and
the inference policy, which is what lets the objective form the per-token ratio
``k`` used by IcePop.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from nl2dsl.domain.models import LogProbs, Model, ModelConfig, Policy


@runtime_checkable
class ModelBackendPort(Protocol):
    """Abstract the model runtime (loading, generation, log-probabilities)."""

    def load(self, config: ModelConfig) -> Model:
        """Load and return a base model according to ``config``."""
        ...

    def tokenizer(self, model: Model) -> Any:
        """Return the tokenizer associated with ``model``."""
        ...

    def generate(self, model: Model, prompts: Sequence[str]) -> Sequence[str]:
        """Generate one candidate completion per prompt."""
        ...

    def logprobs(
        self, model: Model, sequences: Sequence[Sequence[int]], policy: Policy
    ) -> LogProbs:
        """Per-token log-probabilities under the train or inference ``policy``."""
        ...
