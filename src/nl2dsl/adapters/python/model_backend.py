"""ModelBackendPort reference implementation over the Hugging Face runtime.

DESIGN sections 4.6, 6.1. Wraps model loading, generation, and per-token
log-probability scoring under the train/inference/reference policies (the raw
material for the IcePop ratio ``k``). ``torch``/``transformers`` are imported
lazily inside the methods that use them, so importing this module does not
require the ``ml`` extra (NFR2).

Policy handling (see also the trainer):

* TRAIN / INFER log-probabilities are computed from the model as-is (whatever
  adapter state is currently active). The trainer captures INFER log-probs once
  at rollout time (detached) and recomputes TRAIN log-probs with grad each inner
  epoch, so after an update ``k = pi_train / pi_infer`` drifts away from 1.
* REFERENCE log-probabilities come from the base model with any PEFT adapter
  DISABLED. :meth:`logprobs` transparently enters ``model.disable_adapter()``
  when ``policy is Policy.REFERENCE`` and the model supports it.

All per-token log-probabilities are the log-softmax of the raw next-token
logits for the realized token (no sampling warpers), so TRAIN/INFER/REFERENCE
are directly comparable and the ratio/KL terms are well defined.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from nl2dsl.domain.models import LogProbs, Model, ModelConfig, Policy

__all__ = ["HfModelBackend", "Generation"]


@dataclass
class Generation:
    """One sampled rollout together with its behavior (INFER) log-probs.

    ``prompt_token_ids`` and ``token_ids`` are the prompt and the (trimmed)
    generated token ids; ``infer_logprobs`` are the per-token log-probabilities
    of the generated tokens under the policy that produced them (detached).
    """

    prompt: str
    prompt_token_ids: list[int] = field(default_factory=list)
    text: str = ""
    token_ids: list[int] = field(default_factory=list)
    infer_logprobs: list[float] = field(default_factory=list)


class HfModelBackend:
    """Hugging Face-backed model runtime (implements ModelBackendPort)."""

    #: Default sampling/decoding parameters; overridable per call.
    default_max_new_tokens: int = 24

    def __init__(self) -> None:
        """Initialize the per-name tokenizer cache."""
        self._tokenizers: dict[str, Any] = {}

    # -- loading -----------------------------------------------------------
    def load(self, config: ModelConfig) -> Model:
        """Load and return a base causal-LM according to ``config`` (lazy import)."""
        import torch
        from transformers import AutoModelForCausalLM

        torch.set_num_threads(8)
        dtype = getattr(torch, config.dtype, None)
        model: Any = AutoModelForCausalLM.from_pretrained(config.model_name, torch_dtype=dtype)
        model = model.to(config.device)

        tokenizer = self._load_tokenizer(config.model_name)
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tokenizer.pad_token_id
        model.eval()
        return model

    def _load_tokenizer(self, name: str) -> Any:
        """Load (and cache) the tokenizer for ``name``, ensuring a pad token."""
        if name not in self._tokenizers:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            self._tokenizers[name] = tokenizer
        return self._tokenizers[name]

    def tokenizer(self, model: Model) -> Any:
        """Return the (cached) tokenizer associated with ``model``."""
        name = getattr(getattr(model, "config", None), "_name_or_path", None)
        if not name:
            raise ValueError("cannot resolve tokenizer: model has no _name_or_path")
        return self._load_tokenizer(name)

    # -- generation --------------------------------------------------------
    def generate(
        self,
        model: Model,
        prompts: Sequence[str],
        *,
        max_new_tokens: int | None = None,
        do_sample: bool = False,
        top_k: int = 50,
        temperature: float = 1.0,
    ) -> Sequence[str]:
        """Generate one candidate completion per prompt (greedy by default).

        Only the newly generated continuation is decoded; the prompt is stripped
        by slicing off the input length. Deterministic (``do_sample=False``) so
        the eval harness is reproducible.
        """
        import torch

        tokenizer = self.tokenizer(model)
        device = self._device(model)
        max_new = max_new_tokens or self.default_max_new_tokens
        texts: list[str] = []
        model.eval()
        for prompt in prompts:
            input_ids, attention_mask = self._encode(tokenizer, prompt, device)
            with torch.no_grad():
                output = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new,
                    do_sample=do_sample,
                    top_k=top_k,
                    temperature=temperature,
                    num_return_sequences=1,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_ids = self._trim(output[0, input_ids.shape[1] :].tolist(), tokenizer.eos_token_id)
            texts.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
        return texts

    def generate_with_logprobs(
        self,
        model: Model,
        prompts: Sequence[str],
        *,
        n_samples: int = 1,
        max_new_tokens: int = 16,
        do_sample: bool = True,
        top_k: int = 50,
        temperature: float = 1.0,
    ) -> list[Generation]:
        """Sample ``n_samples`` rollouts per prompt with behavior log-probs.

        Returns one :class:`Generation` per (prompt, sample). The INFER/behavior
        log-probabilities are the per-token log-softmax of the realized tokens
        under the model that generated them (detached), which makes them
        directly comparable to the TRAIN log-probs recomputed later so the
        ratio ``k`` starts at 1 and drifts only as the adapter updates.
        """
        import torch

        tokenizer = self.tokenizer(model)
        device = self._device(model)
        eos_id = tokenizer.eos_token_id
        results: list[Generation] = []
        model.eval()
        for prompt in prompts:
            input_ids, attention_mask = self._encode(tokenizer, prompt, device)
            prompt_ids = input_ids[0].tolist()
            prompt_len = len(prompt_ids)
            with torch.no_grad():
                output = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    top_k=top_k,
                    temperature=temperature,
                    num_return_sequences=n_samples,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for row in range(output.shape[0]):
                gen_ids = self._trim(output[row, prompt_len:].tolist(), eos_id)
                if not gen_ids:
                    # Degenerate empty generation: keep a single eos so the
                    # rollout has one scorable token instead of a zero-length row.
                    gen_ids = [eos_id] if eos_id is not None else [tokenizer.pad_token_id]
                with torch.no_grad():
                    infer_logprobs = self.token_logprobs(model, prompt_ids, gen_ids)
                text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                results.append(
                    Generation(
                        prompt=prompt,
                        prompt_token_ids=prompt_ids,
                        text=text,
                        token_ids=gen_ids,
                        infer_logprobs=infer_logprobs.tolist(),
                    )
                )
        return results

    # -- log-probabilities -------------------------------------------------
    def token_logprobs(
        self, model: Model, prompt_ids: Sequence[int], gen_ids: Sequence[int]
    ) -> Any:
        """Per-token log-probs of ``gen_ids`` continuing ``prompt_ids``.

        Runs a single forward pass over ``prompt_ids + gen_ids`` and gathers the
        log-softmax of the realized generated tokens. Returns a 1-D tensor of
        length ``len(gen_ids)``. The autograd graph is preserved when called
        outside ``torch.no_grad`` (the TRAIN path); wrap the call in
        ``torch.no_grad()`` (and ``model.disable_adapter()`` for REFERENCE) to
        get detached constants.
        """
        import torch

        device = self._device(model)
        prompt_list = list(prompt_ids)
        gen_list = list(gen_ids)
        full = torch.tensor([prompt_list + gen_list], device=device)
        logits = model(full).logits[0]
        start = len(prompt_list) - 1
        step_logits = logits[start : start + len(gen_list)]
        logp = torch.log_softmax(step_logits, dim=-1)
        index = torch.tensor(gen_list, device=device).unsqueeze(1)
        return logp.gather(1, index).squeeze(1)

    def logprobs(
        self, model: Model, sequences: Sequence[Sequence[int]], policy: Policy
    ) -> LogProbs:
        """Per-token log-probabilities under the train/infer/reference ``policy``.

        For every input sequence returns the log-softmax of each realized
        next-token (a row of length ``len(sequence) - 1``). When
        ``policy is Policy.REFERENCE`` and the model exposes
        ``disable_adapter``, the forward pass runs with the adapter disabled so
        the scores come from the frozen base model.
        """
        import torch

        device = self._device(model)
        use_base = policy is Policy.REFERENCE and hasattr(model, "disable_adapter")
        rows: LogProbs = []
        context = model.disable_adapter() if use_base else contextlib.nullcontext()
        with torch.no_grad(), context:
            for sequence in sequences:
                ids = list(sequence)
                if len(ids) < 2:
                    rows.append([])
                    continue
                full = torch.tensor([ids], device=device)
                logits = model(full).logits[0]
                logp = torch.log_softmax(logits[:-1], dim=-1)
                index = torch.tensor(ids[1:], device=device).unsqueeze(1)
                rows.append(logp.gather(1, index).squeeze(1).tolist())
        return rows

    # -- helpers -----------------------------------------------------------
    def _encode(self, tokenizer: Any, prompt: str, device: Any) -> tuple[Any, Any]:
        """Tokenize a single prompt, returning ``(input_ids, attention_mask)``."""
        encoded = tokenizer(prompt, return_tensors="pt")
        return encoded["input_ids"].to(device), encoded["attention_mask"].to(device)

    def _device(self, model: Model) -> Any:
        """Return the device the model's parameters live on (cpu fallback)."""
        import torch

        try:
            return next(model.parameters()).device
        except StopIteration:  # pragma: no cover - models always have params
            return torch.device("cpu")

    @staticmethod
    def _trim(token_ids: list[int], eos_id: int | None) -> list[int]:
        """Trim generated ids at (and including) the first eos; drop padding."""
        if eos_id is None:
            return token_ids
        trimmed: list[int] = []
        for token in token_ids:
            trimmed.append(token)
            if token == eos_id:
                break
        return trimmed
