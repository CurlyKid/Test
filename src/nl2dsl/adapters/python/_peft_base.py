"""Shared base for the LoRA/DoRA AdapterPort reference implementations.

DESIGN sections 4.1 and 6.1. LoRA and DoRA are interchangeable strategies
behind :class:`~nl2dsl.ports.adapter_port.AdapterPort`; they differ only in the
``peft`` configuration flag that decomposes the weight (DoRA) or not (LoRA), so
the shared plumbing lives here.

Heavy dependencies (``peft``/``torch``) are imported lazily *inside* the methods
that need them, never at module top level, so importing this module (and thus
the whole adapters package) succeeds without the ``ml`` extra installed (NFR2).

Invariants enforced here: :meth:`apply` wraps a frozen base model so only the
injected adapter parameters are trainable, and :meth:`state_dict` /
:meth:`load_state_dict` round-trip the adapter-only state for checkpointing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from nl2dsl.domain.models import AdapterConfig, AdapterKind, Model, Parameter

#: Fallback target modules when a config leaves ``target_modules`` empty. gpt2
#: fuses q/k/v into the ``c_attn`` projection, which is the standard LoRA/DoRA
#: injection point for the GPT-2 family used by this project.
_DEFAULT_TARGET_MODULES: tuple[str, ...] = ("c_attn",)


class _PeftAdapterBase:
    """Common LoRA/DoRA behavior; subclasses set ``name`` and :meth:`kind`."""

    name: str = "peft"
    #: Whether to enable DoRA weight decomposition in the ``peft`` config.
    use_dora: bool = False

    def kind(self) -> AdapterKind:  # pragma: no cover - overridden by subclasses
        """Return the :class:`AdapterKind` this adapter implements."""
        raise NotImplementedError

    def _lora_config(self, config: AdapterConfig) -> Any:
        """Build a ``peft.LoraConfig`` (lazy import); ``use_dora`` set per subclass.

        Falls back to :data:`_DEFAULT_TARGET_MODULES` (``c_attn`` for gpt2) when
        the caller does not pin ``target_modules``. ``lora_alpha`` is cast to
        ``int`` because ``peft`` types it as an integer scaling factor even
        though :class:`AdapterConfig.alpha` is a float.
        """
        from peft import LoraConfig, TaskType  # lazy: only needed when applying

        target_modules = list(config.target_modules) or list(_DEFAULT_TARGET_MODULES)
        return LoraConfig(
            r=config.rank,
            lora_alpha=int(config.alpha),
            lora_dropout=config.dropout,
            target_modules=target_modules,
            use_dora=self.use_dora,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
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

    def load_state_dict(self, model: Model, state: Mapping[str, Any]) -> Model:
        """Load an adapter-only ``state`` produced by :meth:`state_dict`."""
        from peft import set_peft_model_state_dict  # lazy import

        set_peft_model_state_dict(model, dict(state))
        return model
