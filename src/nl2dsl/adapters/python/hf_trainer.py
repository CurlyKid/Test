"""TrainerPort reference implementation (DESIGN sections 4.4, 5, 6.1).

Drives a real RL fine-tuning loop over the injected ports: dataset -> rollouts
(behavior policy) -> reward oracle -> group-relative advantages -> a
differentiable GRPO/IcePop objective -> optimizer step over adapter params only.
``torch`` is imported lazily inside the methods, so importing this module never
requires the ``ml`` extra (NFR2).

Train/infer/reference policy mechanism (DESIGN section 5):

* INFER (behavior) log-probs are captured once at rollout time from the model
  state that generated them, detached (see
  :meth:`HfModelBackend.generate_with_logprobs`).
* TRAIN log-probs are recomputed every inner epoch from the CURRENT adapter
  params, WITH grad, so after an optimizer step ``k = pi_train / pi_infer``
  drifts from 1 for tokens whose probability moved.
* REFERENCE log-probs come from the base model with the PEFT adapter DISABLED
  (``model.disable_adapter()``), detached; they back the ``gamma * KL`` penalty.

An optional SFT warmup phase (supervised next-token CE on prompt+target) runs
first so every LoRA/DoRA/IcePop condition can start from a common warmed init
under a shared seed.
"""

from __future__ import annotations

import contextlib
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from nl2dsl.adapters.python.grpo_icepop import GrpoBaseline, IcePopObjective
from nl2dsl.adapters.python.model_backend import HfModelBackend
from nl2dsl.adapters.python.torch_objective import grpo_loss, icepop_loss
from nl2dsl.domain.models import (
    DataConfig,
    Model,
    Sample,
    TaskSpec,
    TrainConfig,
    TrainReport,
)
from nl2dsl.ports.adapter_port import AdapterPort
from nl2dsl.ports.dataset_port import DatasetPort
from nl2dsl.ports.reward_port import RewardPort
from nl2dsl.ports.rl_objective_port import RLObjectivePort

__all__ = ["HfTrainer", "TrainRuntime"]

_ADV_EPS = 1e-8


def _mean(values: Sequence[float]) -> float:
    """Arithmetic mean of per-step values (``0.0`` when no steps ran)."""
    return sum(values) / len(values) if values else 0.0


def _final(values: Sequence[float]) -> float:
    """Final recorded per-step value (``0.0`` when no steps ran)."""
    return values[-1] if values else 0.0


@dataclass
class TrainRuntime:
    """Rollout/optimization knobs that do not belong on :class:`TrainConfig`.

    Read from ``TrainConfig.meta['runtime']`` when present, so the fixed port
    signature ``train(model, data, objective, reward, config)`` stays intact.
    """

    inner_epochs: int = 1
    prompts_per_step: int = 2
    max_new_tokens: int = 16
    do_sample: bool = True
    top_k: int = 50
    temperature: float = 1.0
    grad_clip_norm: float = 1.0
    warmup_steps: int = 0
    eval_interval: int = 0
    checkpoint_interval: int = 0
    run_dir: str | None = None


@dataclass
class _Rollout:
    """A scored rollout ready for the objective (per-token advantage broadcast)."""

    prompt_ids: list[int]
    gen_ids: list[int]
    infer_logprobs: list[float]
    advantage: float
    reward: float


@dataclass
class HfTrainer:
    """Hugging Face/torch-backed RL training loop (implements TrainerPort).

    The backend and adapter ports are injected so the trainer stays a pure
    orchestrator (DESIGN section 4.4). ``model`` passed to :meth:`train` is
    expected to already be adapter-wrapped via ``adapter.apply(...)``.
    """

    backend: HfModelBackend = field(default_factory=HfModelBackend)
    adapter: AdapterPort | None = None

    def train(
        self,
        model: Model,
        data: DatasetPort,
        objective: RLObjectivePort,
        reward: RewardPort,
        config: TrainConfig,
    ) -> TrainReport:
        """Run the RL optimization loop, returning metrics and checkpoints."""
        import torch

        runtime = self._runtime(config)
        self._seed_everything(config.seed)
        torch.set_num_threads(8)

        trainable = list(self._trainable_parameters(model))
        optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)

        data_config = self._data_config(config)

        if runtime.warmup_steps > 0:
            self._sft_warmup(model, data, optimizer, data_config, runtime)

        checkpoints: list[str] = []
        prompt_stream = self._prompt_stream(data, data_config)

        # Per-step diagnostics: we record the LAST inner-epoch value of each step
        # (the state the optimizer left the policy in for that step) and later
        # report BOTH the run-mean (average over steps) and the final-step value
        # under unambiguous ``*_mean`` / ``*_final`` keys.
        use_reference = isinstance(objective, IcePopObjective)
        step_rewards: list[float] = []
        step_losses: list[float] = []
        step_grad_norms: list[float] = []
        step_masked_fractions: list[float] = []
        step_mean_kls: list[float] = []

        for step in range(config.steps):
            samples = [next(prompt_stream) for _ in range(runtime.prompts_per_step)]
            rollouts = self._collect_rollouts(model, samples, reward, config, runtime)
            if not rollouts:
                continue

            mean_reward = sum(r.reward for r in rollouts) / len(rollouts)
            step_rewards.append(mean_reward)

            # Only IcePop consumes reference log-probs (KL penalty); plain GRPO
            # ignores them, so we skip the adapter-disabled forward pass there.
            ref_logprobs = self._reference_logprobs(model, rollouts) if use_reference else []
            infer_logprobs = [self._tensor(model, r.infer_logprobs) for r in rollouts]
            advantages = [self._tensor(model, [r.advantage] * len(r.gen_ids)) for r in rollouts]

            grad_norm = 0.0
            loss_value = 0.0
            diagnostics: dict[str, float] = {}
            for _ in range(max(1, runtime.inner_epochs)):
                train_logprobs = [
                    self.backend.token_logprobs(model, r.prompt_ids, r.gen_ids) for r in rollouts
                ]
                loss, diagnostics = self._objective_loss(
                    objective, train_logprobs, infer_logprobs, ref_logprobs, advantages
                )
                optimizer.zero_grad()
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, runtime.grad_clip_norm))
                optimizer.step()
                loss_value = float(loss.item())

            step_losses.append(loss_value)
            step_grad_norms.append(grad_norm)
            step_masked_fractions.append(diagnostics.get("masked_fraction", 0.0))
            step_mean_kls.append(diagnostics.get("mean_kl", 0.0))

            if runtime.checkpoint_interval and (step + 1) % runtime.checkpoint_interval == 0:
                checkpoints.append(self._checkpoint(model, runtime, step + 1))

        checkpoints.append(self._checkpoint(model, runtime, config.steps))

        metrics = {
            # Reward: mean over steps and the final step's value.
            "train_reward_mean": _mean(step_rewards),
            "final_reward_mean": _final(step_rewards),
            "reward_mean": _mean(step_rewards),
            "reward_final": _final(step_rewards),
            # Loss / grad-norm: run-mean and final-step value.
            "loss_mean": _mean(step_losses),
            "loss_final": _final(step_losses),
            "grad_norm_mean": _mean(step_grad_norms),
            "grad_norm_final": _final(step_grad_norms),
            # IcePop gate diagnostics: run-mean over steps and the final step.
            "masked_fraction_mean": _mean(step_masked_fractions),
            "masked_fraction_final": _final(step_masked_fractions),
            "mean_kl_mean": _mean(step_mean_kls),
            "mean_kl_final": _final(step_mean_kls),
            "steps": float(config.steps),
        }
        return TrainReport(
            steps_completed=config.steps,
            metrics=metrics,
            checkpoints=[c for c in checkpoints if c],
        )

    def eval_step(
        self,
        model: Model,
        data: DatasetPort,
        reward: RewardPort,
        config: TrainConfig,
    ) -> dict[str, float]:
        """Generate on the eval split and score with the oracle harness."""
        from nl2dsl.eval.harness import EvalHarness

        harness = EvalHarness(backend=self.backend, reward=reward)
        report = harness.run(model, data, self._data_config(config))
        return {
            "oracle_pass_rate": report.oracle_pass_rate,
            "exact_match": report.exact_match_rate,
            "mean_score": report.mean_score,
            "num_examples": float(report.num_examples),
        }

    # -- rollouts / advantages --------------------------------------------
    def _collect_rollouts(
        self,
        model: Model,
        samples: Sequence[Sample],
        reward: RewardPort,
        config: TrainConfig,
        runtime: TrainRuntime,
    ) -> list[_Rollout]:
        """Sample ``group_size`` rollouts per prompt and score group-relative advantages."""
        rollouts: list[_Rollout] = []
        for sample in samples:
            generations = self.backend.generate_with_logprobs(
                model,
                [sample.prompt],
                n_samples=config.group_size,
                max_new_tokens=runtime.max_new_tokens,
                do_sample=runtime.do_sample,
                top_k=runtime.top_k,
                temperature=runtime.temperature,
            )
            task = self._task_for(sample)
            rewards = [reward.score(gen.text, task).score for gen in generations]
            advantages = self._group_relative(rewards)
            for gen, adv, rwd in zip(generations, advantages, rewards, strict=True):
                rollouts.append(
                    _Rollout(
                        prompt_ids=gen.prompt_token_ids,
                        gen_ids=gen.token_ids,
                        infer_logprobs=gen.infer_logprobs,
                        advantage=adv,
                        reward=rwd,
                    )
                )
        return rollouts

    @staticmethod
    def _group_relative(rewards: Sequence[float]) -> list[float]:
        """GRPO advantages ``A_i = (r_i - mean) / (std + eps)`` within the group."""
        if not rewards:
            return []
        mean = sum(rewards) / len(rewards)
        var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
        std = var**0.5
        return [(r - mean) / (std + _ADV_EPS) for r in rewards]

    @staticmethod
    def _task_for(sample: Sample) -> TaskSpec:
        """Rebuild the oracle-checkable :class:`TaskSpec` from a training sample."""
        meta = sample.meta
        return TaskSpec(
            kind=str(meta.get("kind", "regex")),
            reference=sample.target,
            meta={
                "positives": list(meta.get("positives", [])),
                "negatives": list(meta.get("negatives", [])),
                "description": meta.get("description", ""),
            },
        )

    # -- objective ---------------------------------------------------------
    def _objective_loss(
        self,
        objective: RLObjectivePort,
        train_logprobs: Sequence[Any],
        infer_logprobs: Sequence[Any],
        ref_logprobs: Sequence[Any],
        advantages: Sequence[Any],
    ) -> tuple[Any, dict[str, float]]:
        """Dispatch to the differentiable GRPO or IcePop loss mirroring ``objective``."""
        if isinstance(objective, IcePopObjective):
            return icepop_loss(
                train_logprobs,
                infer_logprobs,
                ref_logprobs,
                advantages,
                alpha=objective.alpha,
                beta=objective.beta,
                gamma=objective.gamma,
                clip_epsilon=objective.clip_epsilon,
            )
        clip_epsilon = objective.clip_epsilon if isinstance(objective, GrpoBaseline) else 0.2
        return grpo_loss(train_logprobs, infer_logprobs, advantages, clip_epsilon=clip_epsilon)

    def _reference_logprobs(self, model: Model, rollouts: Sequence[_Rollout]) -> list[Any]:
        """Reference log-probs from the base model (adapter disabled), detached."""
        import torch

        disable = getattr(model, "disable_adapter", None)
        context = disable() if callable(disable) else contextlib.nullcontext()
        rows: list[Any] = []
        with torch.no_grad(), context:
            for rollout in rollouts:
                rows.append(
                    self.backend.token_logprobs(model, rollout.prompt_ids, rollout.gen_ids).detach()
                )
        return rows

    # -- SFT warmup --------------------------------------------------------
    def _sft_warmup(
        self,
        model: Model,
        data: DatasetPort,
        optimizer: Any,
        data_config: DataConfig,
        runtime: TrainRuntime,
    ) -> None:
        """Supervised next-token CE on prompt+target for ``warmup_steps`` steps."""
        import torch

        tokenizer = self.backend.tokenizer(model)
        eos_id = tokenizer.eos_token_id
        device = self.backend._device(model)
        stream = self._prompt_stream(data, data_config)
        # Run warmup in eval() mode: gpt2's residual/attention dropout is OFF for
        # a deterministic common init, while autograd still flows so the
        # optimizer step below trains the adapter (grad works in eval mode).
        model.eval()
        for _ in range(runtime.warmup_steps):
            sample = next(stream)
            prompt_ids = tokenizer(sample.prompt)["input_ids"]
            target_ids = tokenizer(sample.target, add_special_tokens=False)["input_ids"]
            if eos_id is not None:
                target_ids = target_ids + [eos_id]
            input_ids = torch.tensor([prompt_ids + target_ids], device=device)
            labels = torch.tensor([[-100] * len(prompt_ids) + target_ids], device=device)
            optimizer.zero_grad()
            loss = model(input_ids=input_ids, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self._trainable_parameters(model)), runtime.grad_clip_norm
            )
            optimizer.step()
        model.eval()

    # -- checkpointing -----------------------------------------------------
    def _checkpoint(self, model: Model, runtime: TrainRuntime, step: int) -> str:
        """Save adapter-only state to ``run_dir`` (no-op without a run dir)."""
        if not runtime.run_dir or self.adapter is None:
            return ""
        import torch

        os.makedirs(runtime.run_dir, exist_ok=True)
        path = os.path.join(runtime.run_dir, f"adapter-step-{step}.pt")
        torch.save(dict(self.adapter.state_dict(model)), path)
        return path

    # -- helpers -----------------------------------------------------------
    def _trainable_parameters(self, model: Model) -> list[Any]:
        """Adapter parameters to optimize (via the adapter port when injected)."""
        if self.adapter is not None:
            return list(self.adapter.trainable_parameters(model))
        return [p for p in model.parameters() if getattr(p, "requires_grad", False)]

    def _tensor(self, model: Model, values: Sequence[float]) -> Any:
        """Build a detached float tensor on the model's device."""
        import torch

        return torch.tensor(list(values), dtype=torch.float32, device=self.backend._device(model))

    @staticmethod
    def _seed_everything(seed: int) -> None:
        """Seed Python, numpy (if present), and torch for reproducible runs."""
        import torch

        random.seed(seed)
        torch.manual_seed(seed)
        with contextlib.suppress(ImportError):
            import numpy as np

            np.random.seed(seed)

    @staticmethod
    def _runtime(config: TrainConfig) -> TrainRuntime:
        """Extract a :class:`TrainRuntime` from ``config.meta`` (with defaults)."""
        meta = config.meta.get("runtime")
        if isinstance(meta, TrainRuntime):
            return meta
        if isinstance(meta, dict):
            return TrainRuntime(**meta)
        return TrainRuntime()

    @staticmethod
    def _data_config(config: TrainConfig) -> DataConfig:
        """Resolve the :class:`DataConfig` from ``config.meta`` or the seed."""
        data_config = config.meta.get("data_config")
        if isinstance(data_config, DataConfig):
            return data_config
        return DataConfig(seed=config.seed)

    def _prompt_stream(self, data: DatasetPort, data_config: DataConfig) -> Any:
        """Infinite generator of training :class:`Sample` objects (cycles batches)."""
        while True:
            emitted = False
            for batch in data.train_batches(data_config):
                for sample in batch:
                    emitted = True
                    yield sample
            if not emitted:
                return
