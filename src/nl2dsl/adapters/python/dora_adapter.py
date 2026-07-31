"""DoRA AdapterPort reference implementation (DESIGN sections 4.1, 6.1).

Weight-Decomposed Low-Rank Adaptation. Swappable with
:class:`~nl2dsl.adapters.python.lora_adapter.LoraAdapter` behind
:class:`~nl2dsl.ports.adapter_port.AdapterPort`; the only difference is the
``use_dora`` flag on the shared ``peft`` config. ``peft``/``torch`` are imported
lazily, so this module imports without the ``ml`` extra.
"""

from __future__ import annotations

from nl2dsl.adapters.python._peft_base import _PeftAdapterBase
from nl2dsl.domain.models import AdapterKind

__all__ = ["DoraAdapter"]


class DoraAdapter(_PeftAdapterBase):
    """DoRA strategy; :meth:`kind` returns :attr:`AdapterKind.DORA`."""

    name = "dora"
    use_dora = True

    def kind(self) -> AdapterKind:
        """Return :attr:`AdapterKind.DORA`."""
        return AdapterKind.DORA
