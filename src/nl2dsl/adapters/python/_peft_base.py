"""Shared base for the LoRA/DoRA AdapterPort reference implementations.

DESIGN sections 4.1 and 6.1. LoRA and DoRA are interchangeable strategies
behind :class:`~nl2dsl.ports.adapter_port.AdapterPort`; they differ only in the
``peft`` configuration flag that decomposes the weight (DoRA) or not (LoRA), so
the shared plumbing lives here.

Heavy dependencies (``peft``/``torch``) are imported lazily *inside* the methods
that need them, never at module top level, so importing this module (and thus
the whole adapters package) succeeds without the ``ml`` extra installed. Method
bodies are skeletal: signatures and types are complete, and the real tensor work
is filled in behind the port later.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from nl2dsl.domain.models import AdapterConfig, AdapterKind, Model, Parameter


class _PeftAdapterBase:
    """Common LoRA/DoRA behavior; subclasses set ``name`` and :meth:`kind`."""

    name: str = "peft"
    #: Whether to enable DoRA weight decomposition in the ``peft`` config.
    use_dora: bool = False

    def kind(self) -> AdapterKind:  # pragma: no cover - overridden by subclasses
        """Return the :class:`AdapterKind` this adapter implements."""
        raise NotImplementedError

    def _lora_config(self, config: AdapterConfig) -> Any:
        """Build a ``peft.LoraConfig`` (lazy import); ``use_dora`` set per subclass."""
        from peft import LoraConfig  # lazy: only needed when actually applying

        return LoraConfig(
            r=config.rank,
            lora_alpha=config.alpha,
            lora_dropout=config.dropout,
            target_modules=list(config.target_modules) or None,
            use_dora=self.use_dora,
        )

    def apply(self, model: Model, config: AdapterConfig) -> Model:
        """Wrap ``model`` with trainable LoRA/DoRA parameters and return it."""
        from peft import get_peft_model  # lazy import

        return get_peft_model(model, self._lora_config(config))

    def trainable_parameters(self, model: Model) -> Iterable[Parameter]:
        """Return only the adapter parameters the optimizer should update."""
        params = getattr(model, "parameters", None)
        if params is None:
            return []
        return [p for p in params() if getattr(p, "requires_grad", False)]

    def merge(self, model: Model) -> Model:
        """Fold adapter weights back into the base weights when supported."""
        merge_and_unload = getattr(model, "merge_and_unload", None)
        if callable(merge_and_unload):
            return merge_and_unload()
        return model

    def state_dict(self, model: Model) -> Mapping[str, Any]:
        """Serialize adapter-only state for checkpointing (lazy ``peft``)."""
        from peft import get_peft_model_state_dict  # lazy import

        return get_peft_model_state_dict(model)
