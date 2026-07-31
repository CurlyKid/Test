"""Unit tests for the swappable LoRA/DoRA adapters behind AdapterPort."""

from __future__ import annotations

from nl2dsl.adapters.python import make_adapter
from nl2dsl.adapters.python.dora_adapter import DoraAdapter
from nl2dsl.adapters.python.lora_adapter import LoraAdapter
from nl2dsl.domain.models import AdapterKind
from nl2dsl.ports.adapter_port import AdapterPort


def test_make_adapter_lora() -> None:
    adapter = make_adapter(AdapterKind.LORA)
    assert isinstance(adapter, LoraAdapter)
    assert adapter.kind() is AdapterKind.LORA
    assert adapter.name == "lora"


def test_make_adapter_dora() -> None:
    adapter = make_adapter(AdapterKind.DORA)
    assert isinstance(adapter, DoraAdapter)
    assert adapter.kind() is AdapterKind.DORA
    assert adapter.name == "dora"


def test_both_adapters_satisfy_the_port() -> None:
    assert isinstance(make_adapter(AdapterKind.LORA), AdapterPort)
    assert isinstance(make_adapter(AdapterKind.DORA), AdapterPort)


def test_adapters_are_swappable_same_interface() -> None:
    # Same method surface -> interchangeable behind the port.
    for kind in (AdapterKind.LORA, AdapterKind.DORA):
        adapter = make_adapter(kind)
        for method in ("apply", "trainable_parameters", "merge", "state_dict", "kind"):
            assert callable(getattr(adapter, method))


def test_dora_flag_distinguishes_strategies() -> None:
    assert make_adapter(AdapterKind.LORA).use_dora is False
    assert make_adapter(AdapterKind.DORA).use_dora is True
