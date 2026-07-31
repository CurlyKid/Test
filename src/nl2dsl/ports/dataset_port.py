"""DatasetPort: reproducible train batches and eval examples.

See DESIGN section 4.5. An :class:`~nl2dsl.domain.models.Example` pairs an NL
prompt with a :class:`~nl2dsl.domain.models.TaskSpec` the RewardPort can check.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol, runtime_checkable

from nl2dsl.domain.models import Batch, DataConfig, Example


@runtime_checkable
class DatasetPort(Protocol):
    """Provide training batches and evaluation examples.

    Invariant: train and eval splits are disjoint and reproducible (seeded).
    """

    def train_batches(self, config: DataConfig) -> Iterator[Batch]:
        """Yield batches of :class:`Sample` for optimization."""
        ...

    def eval_examples(self, config: DataConfig) -> Iterator[Example]:
        """Yield oracle-checkable evaluation examples."""
        ...

    def __len__(self) -> int:
        """Number of examples in the underlying corpus (if known)."""
        ...
