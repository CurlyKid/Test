"""Python reference adapters: the always-works implementation of every port.

This is the reference path exercised by CI and the test suite (DESIGN section
6.1). Heavy ML dependencies (``torch``/``transformers``/``peft``) are imported
lazily inside the adapter methods, so importing this package never requires the
``ml`` extra.

The :func:`make_adapter` factory selects the swappable LoRA/DoRA
:class:`~nl2dsl.ports.adapter_port.AdapterPort` implementation by
:class:`~nl2dsl.domain.models.AdapterKind`.
"""

from __future__ import annotations

from nl2dsl.adapters.python.dora_adapter import DoraAdapter
from nl2dsl.adapters.python.lora_adapter import LoraAdapter
from nl2dsl.domain.models import AdapterKind
from nl2dsl.ports.adapter_port import AdapterPort

__all__ = ["LoraAdapter", "DoraAdapter", "make_adapter"]


def make_adapter(kind: AdapterKind) -> AdapterPort:
    """Return the LoRA or DoRA adapter for ``kind`` (swappable behind AdapterPort)."""
    if kind is AdapterKind.LORA:
        return LoraAdapter()
    if kind is AdapterKind.DORA:
        return DoraAdapter()
    raise ValueError(f"unsupported adapter kind: {kind!r}")
