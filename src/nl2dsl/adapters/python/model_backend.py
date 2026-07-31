"""ModelBackendPort reference implementation over the Hugging Face runtime.

DESIGN sections 4.6, 6.1. Wraps model loading, generation, and per-token
log-probability scoring under the train/inference policies (the raw material
for the IcePop ratio ``k``). ``torch``/``transformers`` are imported lazily
inside the methods that use them, so importing this module does not require the
``ml`` extra. Method bodies are skeletal: signatures and types are complete and
the real runtime work lands behind the port later.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from nl2dsl.domain.models import LogProbs, Model, ModelConfig, Policy

__all__ = ["HfModelBackend"]


class HfModelBackend:
    """Hugging Face-backed model runtime (implements ModelBackendPort)."""

    def load(self, config: ModelConfig) -> Model:
        """Load and return a base causal-LM according to ``config`` (lazy import)."""
        import torch  # lazy: heavy dependency, only needed to actually load
        from transformers import AutoModelForCausalLM

        dtype = getattr(torch, config.dtype, None)
        model = AutoModelForCausalLM.from_pretrained(config.model_name, torch_dtype=dtype)
        return model.to(config.device)

    def tokenizer(self, model: Model) -> Any:
        """Return the tokenizer associated with ``model`` (lazy import)."""
        from transformers import AutoTokenizer

        name = getattr(getattr(model, "config", None), "_name_or_path", None)
        return AutoTokenizer.from_pretrained(name)

    def generate(self, model: Model, prompts: Sequence[str]) -> Sequence[str]:
        """Generate one candidate completion per prompt.

        Skeletal: the tokenize -> ``model.generate`` -> decode round-trip lands
        behind the port later. Returns an empty string per prompt for now so the
        wiring is exercisable without a loaded model.
        """
        return ["" for _ in prompts]

    def logprobs(
        self, model: Model, sequences: Sequence[Sequence[int]], policy: Policy
    ) -> LogProbs:
        """Per-token log-probabilities under the train or inference ``policy``.

        Skeletal: the forward pass and log-softmax gather land behind the port
        later. Returns an empty per-token row per sequence for now.
        """
        return [[] for _ in sequences]
