"""LoRA AdapterPort reference implementation (DESIGN sections 4.1, 6.1).

Low-Rank Adaptation. Swappable with :class:`~nl2dsl.adapters.python.dora_adapter.DoraAdapter`
behind :class:`~nl2dsl.ports.adapter_port.AdapterPort`. ``peft``/``torch`` are
imported lazily inside :class:`~nl2dsl.adapters.python._peft_base._PeftAdapterBase`,
so this module imports without the ``ml`` extra.
"""

from __future__ import annotations

from nl2dsl.adapters.python._peft_base import _PeftAdapterBase
from nl2dsl.domain.models import AdapterKind

__all__ = ["LoraAdapter"]


class LoraAdapter(_PeftAdapterBase):
    """LoRA strategy; :meth:`kind` returns :attr:`AdapterKind.LORA`."""

    name = "lora"
    use_dora = False

    def kind(self) -> AdapterKind:
        """Return :attr:`AdapterKind.LORA`."""
        return AdapterKind.LORA
