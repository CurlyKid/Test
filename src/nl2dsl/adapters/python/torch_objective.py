"""Differentiable GRPO + IcePop objective on tensors (torch, lazy import).

This module is the autograd-capable counterpart of the pure-Python reference in
:mod:`nl2dsl.adapters.python.grpo_icepop`. It computes the SAME scalar loss on
``torch`` tensors so the trainer can backpropagate through it, and it mirrors
the reference float math exactly (verified within ``1e-5`` on the shared toy
cases in ``tests/test_icepop_masking.py`` / ``tests/test_ml_backend_trainer.py``).

The reference module (``grpo_icepop.py``) stays the source of truth; nothing
here changes that math. In particular (DESIGN sections 5.2-5.5):

* the per-token ratio is ``r = exp(logp_train - logp_infer)`` and equals ``k``;
* the clipped surrogate is ``min(r * A, clip(r, 1-eps, 1+eps) * A)``;
* IcePop gates the surrogate with the in-band keep/zero indicator ``G(k)`` (a
  ``0/1`` multiplicative mask, computed from the DETACHED ratio so no gradient
  flows through the gate), NOT the mask primitive ``M(k) = k`` -- gating with
  ``M(k)`` would apply the ratio twice;
* the ``gamma * KL`` penalty (Schulman's k3 estimator ``exp(d) - 1 - d`` with
  ``d = logp_ref - logp_train``) applies to ALL tokens regardless of the gate;
* the objective averages over tokens within a rollout, then over rollouts, and
  the returned loss is ``-objective``.

``torch`` is imported lazily inside the functions so importing this module (and
thus the adapters package) never requires the ``ml`` extra (NFR2).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    import torch

    Tensor = torch.Tensor
else:  # runtime alias so annotations do not require torch at import time
    Tensor = Any

__all__ = ["grpo_loss", "icepop_loss"]


def _clipped_surrogate(ratio: Tensor, advantage: Tensor, clip_epsilon: float) -> Tensor:
    """PPO/GRPO clipped surrogate ``min(r * A, clip(r, 1-eps, 1+eps) * A)``.

    Elementwise over a 1-D per-token tensor, mirroring
    :meth:`GrpoBaseline.clipped_surrogate` in the float reference.
    """
    import torch

    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantage
    return torch.minimum(unclipped, clipped)


def _zero_like(reference: Tensor | None) -> Tensor:
    """A scalar zero tensor matching ``reference`` dtype/device (float32/cpu)."""
    import torch

    if reference is not None:
        return torch.zeros((), dtype=reference.dtype, device=reference.device)
    return torch.zeros(())


def _mean_over_rollouts(per_rollout: list[Tensor]) -> Tensor:
    """Mean of the per-rollout scalar objectives, ``0.0`` when there are none."""
    import torch

    if not per_rollout:
        return torch.zeros(())
    return torch.stack(per_rollout).mean()


def grpo_loss(
    logp_train: Sequence[Tensor],
    logp_infer: Sequence[Tensor],
    advantages: Sequence[Tensor],
    *,
    clip_epsilon: float = 0.2,
) -> tuple[Tensor, dict[str, float]]:
    """Differentiable GRPO clipped-surrogate loss over a group of rollouts.

    Each argument is a sequence of 1-D per-token tensors (one entry per
    rollout). ``logp_train`` carries the autograd graph; ``logp_infer`` and
    ``advantages`` are treated as constants (detach them before calling).
    Returns ``(loss, diagnostics)`` where ``loss = -objective`` mirrors
    :meth:`GrpoBaseline.compute`.
    """
    per_rollout: list[Tensor] = []
    num_tokens = 0
    for lp_train, lp_infer, adv in zip(logp_train, logp_infer, advantages, strict=True):
        if lp_train.numel() == 0:
            per_rollout.append(_zero_like(lp_train))
            continue
        ratio = _exp_ratio(lp_train, lp_infer)
        surrogate = _clipped_surrogate(ratio, adv, clip_epsilon)
        num_tokens += int(surrogate.numel())
        per_rollout.append(surrogate.mean())

    objective = _mean_over_rollouts(per_rollout)
    loss = -objective
    diagnostics = {
        "objective": float(objective.item()),
        "num_rollouts": float(len(per_rollout)),
        "num_tokens": float(num_tokens),
    }
    return loss, diagnostics


def icepop_loss(
    logp_train: Sequence[Tensor],
    logp_infer: Sequence[Tensor],
    logp_ref: Sequence[Tensor],
    advantages: Sequence[Tensor],
    *,
    alpha: float = 0.5,
    beta: float = 5.0,
    gamma: float = 0.0,
    clip_epsilon: float = 0.2,
) -> tuple[Tensor, dict[str, float]]:
    """Differentiable IcePop-gated GRPO loss over a group of rollouts.

    Mirrors :meth:`IcePopObjective.compute` exactly on tensors: the clipped
    surrogate is gated by the in-band keep/zero indicator ``G(k)`` (computed
    from the DETACHED ratio, so the gate contributes no gradient), the
    ``gamma * KL`` penalty (Schulman k3) is applied to every token, and the
    result is averaged over tokens then rollouts with ``loss = -objective``.

    ``logp_train`` carries the autograd graph; ``logp_infer``, ``logp_ref`` and
    ``advantages`` are constants (detach them before calling).
    """
    import torch

    per_rollout: list[Tensor] = []
    total_tokens = 0
    masked_tokens = 0
    kl_sum = 0.0
    for lp_train, lp_infer, lp_ref, adv in zip(
        logp_train, logp_infer, logp_ref, advantages, strict=True
    ):
        if lp_train.numel() == 0:
            per_rollout.append(_zero_like(lp_train))
            continue
        ratio = _exp_ratio(lp_train, lp_infer)
        surrogate = _clipped_surrogate(ratio, adv, clip_epsilon)

        # Gate G(k): 1 inside [alpha, beta], else 0. Computed from the detached
        # ratio so no gradient flows through the gate (stop-gradient mask).
        ratio_detached = ratio.detach()
        gate = ((ratio_detached >= alpha) & (ratio_detached <= beta)).to(surrogate.dtype)

        # KL (Schulman k3) on ALL tokens: d = logp_ref - logp_train.
        delta = lp_ref - lp_train
        kl = torch.exp(delta) - 1.0 - delta

        token_terms = gate * surrogate - gamma * kl
        total_tokens += int(token_terms.numel())
        masked_tokens += int((gate == 0.0).sum().item())
        kl_sum += float(kl.sum().item())
        per_rollout.append(token_terms.mean())

    objective = _mean_over_rollouts(per_rollout)
    loss = -objective
    masked_fraction = (masked_tokens / total_tokens) if total_tokens else 0.0
    mean_kl = (kl_sum / total_tokens) if total_tokens else 0.0
    diagnostics = {
        "objective": float(objective.item()),
        "masked_fraction": masked_fraction,
        "mean_kl": mean_kl,
        "num_tokens": float(total_tokens),
        "num_masked": float(masked_tokens),
    }
    return loss, diagnostics


def _exp_ratio(logp_num: Tensor, logp_den: Tensor) -> Tensor:
    """Per-token probability ratio ``exp(logp_num - logp_den)``."""
    import torch

    return torch.exp(logp_num - logp_den)
