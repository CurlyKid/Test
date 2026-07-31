"""GRPO baseline + IcePop decorator: the RLObjectivePort reference impl.

This module is the always-works, pure-Python reference for the RL update
objective (DESIGN sections 4.3 and 5). It has NO hard dependency on torch: the
IcePop masking and the objective assembly are computed on plain floats and
lists so they are directly unit-testable without the ``ml`` extra. Any real
tensor/autograd gradient math is deferred to a lazily imported backend and is
skeletal at this stage.

Two implementations of :class:`~nl2dsl.ports.rl_objective_port.RLObjectivePort`
live here:

* :class:`GrpoBaseline` -- a GRPO-style clipped-surrogate objective.
* :class:`IcePopObjective` -- a decorator that wraps a GRPO objective and adds
  per-token masking of the train/inference ratio ``k = pi_train / pi_infer``
  (keep gradient only when ``k in [alpha, beta]``), the clipped surrogate, and a
  ``gamma * KL`` penalty, exactly as in DESIGN section 5.3.

The standalone :func:`icepop_mask` / :func:`icepop_mask_seq` functions expose
the masking primitive on its own so hot-path accelerators (the Mojo kernel
adapter) can be checked against this reference bit-for-bit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from nl2dsl.domain.models import (
    IcePopConfig,
    ObjectiveOutput,
    PolicyStats,
    RolloutBatch,
)

__all__ = [
    "icepop_mask",
    "icepop_mask_seq",
    "GrpoBaseline",
    "IcePopObjective",
]


def icepop_mask(k: float, alpha: float = 0.5, beta: float = 5.0) -> float:
    """Per-token IcePop mask ``M(k)`` (DESIGN section 5.2).

    Returns ``k`` when the train/inference ratio lies inside the band
    ``[alpha, beta]`` (inclusive boundaries) and ``0.0`` otherwise, so tokens
    whose ratio falls outside the band contribute no gradient. Defaults follow
    the Ring-1T paper (``alpha=0.5``, ``beta=5.0``).
    """
    if alpha <= k <= beta:
        return k
    return 0.0


def icepop_mask_seq(ks: list[float], alpha: float = 0.5, beta: float = 5.0) -> list[float]:
    """Vectorized, token-wise variant of :func:`icepop_mask` over a sequence."""
    return [icepop_mask(k, alpha, beta) for k in ks]


def _clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into ``[low, high]``."""
    if value < low:
        return low
    if value > high:
        return high
    return value


def _ratio(logp_num: float, logp_den: float) -> float:
    """Probability ratio ``exp(logp_num - logp_den)`` computed from log-probs."""
    return math.exp(logp_num - logp_den)


def _kl_estimate(logp_train: float, logp_ref: float) -> float:
    """Non-negative per-token KL estimator ``D_KL(pi_theta || pi_ref)``.

    Uses Schulman's low-variance ``k3`` estimator
    ``exp(d) - 1 - d`` with ``d = logp_ref - logp_train``; it is always
    non-negative and has expectation equal to the KL divergence.
    """
    d = logp_ref - logp_train
    return math.exp(d) - 1.0 - d


def _mean(values: list[float]) -> float:
    """Arithmetic mean, defaulting to ``0.0`` for an empty sequence."""
    if not values:
        return 0.0
    return sum(values) / len(values)


@dataclass
class GrpoBaseline:
    """GRPO-style clipped-surrogate objective (implements RLObjectivePort).

    For each rollout ``i`` and token ``t`` the per-token surrogate is the
    PPO/GRPO clipped term ``f_clip(r_{i,t} * A_hat_{i,t})`` where the ratio
    ``r = exp(logp_train - logp_infer)``. The objective ``J`` averages the
    surrogate within each rollout, then across the group; the returned loss is
    ``-J`` (optimizers minimize). ``clip_epsilon`` is configurable.
    """

    clip_epsilon: float = 0.2

    def name(self) -> str:
        """Human-readable objective name."""
        return "grpo"

    def clipped_surrogate(self, ratio: float, advantage: float) -> float:
        """PPO/GRPO clipped surrogate ``f_clip(r * A)`` for a single token."""
        unclipped = ratio * advantage
        clipped = _clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantage
        return min(unclipped, clipped)

    def token_surrogates(self, stats: PolicyStats) -> list[list[float]]:
        """Per-token clipped surrogates for every rollout in ``stats``.

        Returns a ragged matrix mirroring the shape of the log-prob inputs so a
        decorator (IcePop) can post-process individual token terms before they
        are aggregated.
        """
        surrogates: list[list[float]] = []
        for seq_idx, train_row in enumerate(stats.token_logprobs_train):
            infer_row = _row(stats.token_logprobs_infer, seq_idx)
            adv_row = _row(stats.advantages, seq_idx)
            row_terms: list[float] = []
            for tok_idx, logp_train in enumerate(train_row):
                logp_infer = _at(infer_row, tok_idx)
                advantage = _at(adv_row, tok_idx)
                ratio = _ratio(logp_train, logp_infer)
                row_terms.append(self.clipped_surrogate(ratio, advantage))
            surrogates.append(row_terms)
        return surrogates

    def compute(self, batch: RolloutBatch, stats: PolicyStats) -> ObjectiveOutput:
        """Return the scalar loss plus diagnostics for one update step."""
        surrogates = self.token_surrogates(stats)
        per_rollout = [_mean(row) for row in surrogates]
        objective = _mean(per_rollout)
        loss = -objective
        return ObjectiveOutput(
            loss=loss,
            diagnostics={
                "objective": objective,
                "surrogate": objective,
                "num_rollouts": float(len(surrogates)),
            },
        )


@dataclass
class IcePopObjective:
    """IcePop decorator over a GRPO objective (implements RLObjectivePort).

    Wraps an ``inner`` GRPO objective and, per DESIGN section 5.3, assembles::

        J = mean_i mean_t [ M(k_{i,t}) * f_clip(r_{i,t} * A) - gamma * KL ]

    where ``k = pi_train / pi_infer`` drives the per-token mask
    :func:`icepop_mask` over the configurable band ``[alpha, beta]``, the inner
    objective supplies the clipped surrogate ``f_clip(r * A)``, and ``gamma``
    weights the KL penalty against the reference policy. All of ``alpha``,
    ``beta``, ``gamma`` and the surrogate ``clip_epsilon`` are configurable
    constructor arguments.
    """

    alpha: float = 0.5
    beta: float = 5.0
    gamma: float = 0.0
    clip_epsilon: float = 0.2
    inner: GrpoBaseline = field(default_factory=GrpoBaseline)

    def __post_init__(self) -> None:
        # Keep the wrapped objective's clip bound consistent with the decorator
        # unless the caller supplied a bespoke inner objective with its own.
        if self.inner.clip_epsilon != self.clip_epsilon:
            self.inner.clip_epsilon = self.clip_epsilon

    @classmethod
    def from_config(
        cls, config: IcePopConfig, inner: GrpoBaseline | None = None
    ) -> IcePopObjective:
        """Build an :class:`IcePopObjective` from an :class:`IcePopConfig`."""
        return cls(
            alpha=config.alpha,
            beta=config.beta,
            gamma=config.kl_coeff,
            clip_epsilon=config.clip_epsilon,
            inner=inner if inner is not None else GrpoBaseline(clip_epsilon=config.clip_epsilon),
        )

    def name(self) -> str:
        """Human-readable objective name."""
        return f"icepop({self.inner.name()})"

    def token_ratios(self, stats: PolicyStats) -> list[list[float]]:
        """Per-token train/inference ratios ``k = pi_train / pi_infer``."""
        ratios: list[list[float]] = []
        for seq_idx, train_row in enumerate(stats.token_logprobs_train):
            infer_row = _row(stats.token_logprobs_infer, seq_idx)
            ratios.append(
                [
                    _ratio(logp_train, _at(infer_row, tok_idx))
                    for tok_idx, logp_train in enumerate(train_row)
                ]
            )
        return ratios

    def compute(self, batch: RolloutBatch, stats: PolicyStats) -> ObjectiveOutput:
        """Return the IcePop-masked GRPO loss plus diagnostics.

        Delegates the clipped surrogate to the wrapped GRPO objective, then
        applies the per-token mask, subtracts the KL penalty, and aggregates
        mean-over-tokens then mean-over-rollouts. The loss is ``-J``.
        """
        surrogates = self.inner.token_surrogates(stats)
        ratios = self.token_ratios(stats)

        per_rollout: list[float] = []
        total_tokens = 0
        masked_tokens = 0
        kl_sum = 0.0
        for seq_idx, surrogate_row in enumerate(surrogates):
            ratio_row = _row_or(ratios, seq_idx)
            train_row = _row(stats.token_logprobs_train, seq_idx)
            ref_row = _row(stats.token_logprobs_ref, seq_idx)
            token_terms: list[float] = []
            for tok_idx, surrogate in enumerate(surrogate_row):
                k = _at(ratio_row, tok_idx)
                mask = icepop_mask(k, self.alpha, self.beta)
                total_tokens += 1
                if mask == 0.0:
                    masked_tokens += 1
                kl = _kl_estimate(_at(train_row, tok_idx), _at(ref_row, tok_idx))
                kl_sum += kl
                token_terms.append(mask * surrogate - self.gamma * kl)
            per_rollout.append(_mean(token_terms))

        objective = _mean(per_rollout)
        loss = -objective
        masked_fraction = (masked_tokens / total_tokens) if total_tokens else 0.0
        mean_kl = (kl_sum / total_tokens) if total_tokens else 0.0
        return ObjectiveOutput(
            loss=loss,
            diagnostics={
                "objective": objective,
                "masked_fraction": masked_fraction,
                "mean_kl": mean_kl,
                "num_tokens": float(total_tokens),
                "num_masked": float(masked_tokens),
            },
        )


def _row(matrix: list[list[float]], index: int) -> list[float]:
    """Return ``matrix[index]`` or an empty row when out of range."""
    if 0 <= index < len(matrix):
        return matrix[index]
    return []


def _row_or(matrix: list[list[float]], index: int) -> list[float]:
    """Alias of :func:`_row` used where a ratio row may be shorter."""
    return _row(matrix, index)


def _at(row: list[float], index: int) -> float:
    """Return ``row[index]`` or ``0.0`` when the index is out of range."""
    if 0 <= index < len(row):
        return row[index]
    return 0.0
