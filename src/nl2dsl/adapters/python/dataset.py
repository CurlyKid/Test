"""DatasetPort reference implementation (DESIGN sections 4.5, 6.1).

Supplies reproducible, seeded training batches and oracle-checkable evaluation
examples. This reference works on in-memory samples/examples (no I/O required)
so it is usable in tests and the eval harness without the ``ml`` extra; loading
from disk via the ``datasets`` library is a lazily imported extension left for a
later pass.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence

from nl2dsl.domain.models import Batch, DataConfig, Example, Sample

__all__ = ["InMemoryDataset"]


class InMemoryDataset:
    """A seeded, in-memory NL->DSL dataset (implements DatasetPort)."""

    def __init__(
        self,
        samples: Sequence[Sample] | None = None,
        examples: Sequence[Example] | None = None,
    ) -> None:
        """Hold train ``samples`` and eval ``examples`` (both optional)."""
        self._samples: list[Sample] = list(samples or [])
        self._examples: list[Example] = list(examples or [])

    def train_batches(self, config: DataConfig) -> Iterator[Batch]:
        """Yield seeded, reproducibly shuffled batches of :class:`Sample`."""
        order = list(range(len(self._samples)))
        random.Random(config.seed).shuffle(order)
        batch_size = max(1, config.batch_size)
        for start in range(0, len(order), batch_size):
            yield [self._samples[i] for i in order[start : start + batch_size]]

    def eval_examples(self, config: DataConfig) -> Iterator[Example]:
        """Yield oracle-checkable evaluation examples (deterministic order)."""
        yield from self._examples

    def __len__(self) -> int:
        """Number of training samples in the underlying corpus."""
        return len(self._samples)
