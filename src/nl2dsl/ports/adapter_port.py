"""AdapterPort: swappable PEFT/adapter strategy (LoRA vs. DoRA).

See DESIGN section 4.1. LoRA and DoRA are interchangeable implementations of
this port, selected by :class:`~nl2dsl.domain.models.AdapterConfig`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Protocol, runtime_checkable

from nl2dsl.domain.models import AdapterConfig, AdapterKind, Model, Parameter


@runtime_checkable
class AdapterPort(Protocol):
    """Wrap a frozen base model with trainable adapter parameters.

    Invariant: only the adapter parameters are trainable; the base weights stay
    frozen. LoRA and DoRA are interchangeable implementations chosen by config.
    """

    name: str
    """Human-readable strategy name, e.g. ``"lora"`` or ``"dora"``."""

    def kind(self) -> AdapterKind:
        """Return the :class:`AdapterKind` this adapter implements."""
        ...

    def apply(self, model: Model, config: AdapterConfig) -> Model:
        """Wrap ``model`` with trainable adapter parameters and return it."""
        ...

    def trainable_parameters(self, model: Model) -> Iterable[Parameter]:
        """Return only the adapter parameters the optimizer should update."""
        ...

    def merge(self, model: Model) -> Model:
        """Optionally fold adapter weights back into the base weights."""
        ...

    def state_dict(self, model: Model) -> Mapping[str, Any]:
        """Serialize adapter-only state for checkpointing."""
        ...
