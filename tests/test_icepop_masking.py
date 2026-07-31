"""Unit tests for the IcePop masking primitive and the GRPO/IcePop objectives.

These run on the pure-Python path with NO ``ml`` extra installed: the masking
and objective-assembly logic are computable on plain floats/lists.
"""

from __future__ import annotations

import math

import pytest

from nl2dsl.adapters.python.grpo_icepop import (
    GrpoBaseline,
    IcePopObjective,
    icepop_gate,
    icepop_gate_seq,
    icepop_mask,
    icepop_mask_seq,
)
from nl2dsl.domain.models import IcePopConfig, PolicyStats, Rollout, RolloutBatch
from nl2dsl.ports.rl_objective_port import RLObjectivePort


def test_mask_keeps_k_inside_band() -> None:
    assert icepop_mask(1.0) == 1.0
    assert icepop_mask(2.5) == 2.5


def test_mask_zeroes_below_alpha() -> None:
    assert icepop_mask(0.4) == 0.0
    assert icepop_mask(0.0) == 0.0


def test_mask_zeroes_above_beta() -> None:
    assert icepop_mask(6.0) == 0.0
    assert icepop_mask(100.0) == 0.0


def test_mask_boundaries_are_inclusive() -> None:
    # Default band [0.5, 5.0]: both boundaries are kept.
    assert icepop_mask(0.5) == 0.5
    assert icepop_mask(5.0) == 5.0


def test_mask_custom_bounds_are_honored() -> None:
    assert icepop_mask(0.4, alpha=0.3, beta=2.0) == 0.4
    assert icepop_mask(2.5, alpha=0.3, beta=2.0) == 0.0
    assert icepop_mask(0.3, alpha=0.3, beta=2.0) == 0.3
    assert icepop_mask(2.0, alpha=0.3, beta=2.0) == 2.0


def test_vectorized_masks_mixed_sequence() -> None:
    ks = [0.1, 0.5, 1.0, 5.0, 6.0]
    assert icepop_mask_seq(ks) == [0.0, 0.5, 1.0, 5.0, 0.0]


def test_vectorized_custom_bounds() -> None:
    ks = [0.2, 0.3, 1.5, 2.0, 2.1]
    assert icepop_mask_seq(ks, alpha=0.3, beta=2.0) == [0.0, 0.3, 1.5, 2.0, 0.0]


def _stats() -> PolicyStats:
    # One rollout, two tokens. train==infer so ratio k == 1.0 (inside band),
    # advantages positive so the surrogate is non-trivial.
    return PolicyStats(
        token_logprobs_train=[[-1.0, -1.0]],
        token_logprobs_infer=[[-1.0, -1.0]],
        token_logprobs_ref=[[-1.0, -1.0]],
        advantages=[[1.0, 1.0]],
    )


def test_objectives_satisfy_the_port() -> None:
    assert isinstance(GrpoBaseline(), RLObjectivePort)
    assert isinstance(IcePopObjective(), RLObjectivePort)


def test_grpo_baseline_computes_finite_loss() -> None:
    out = GrpoBaseline().compute(RolloutBatch(rollouts=[Rollout("p", "y")]), _stats())
    # k=1, A=1 -> surrogate=1 per token -> objective=1 -> loss=-1.
    assert out.loss == -1.0


def test_icepop_decorates_grpo_and_masks_tokens() -> None:
    stats = PolicyStats(
        token_logprobs_train=[[-1.0, 0.0]],  # token1: k=1 (kept), token2: k=exp(3) (masked)
        token_logprobs_infer=[[-1.0, -3.0]],
        token_logprobs_ref=[[-1.0, 0.0]],
        advantages=[[1.0, 1.0]],
    )
    icepop = IcePopObjective(gamma=0.0)
    out = icepop.compute(RolloutBatch(rollouts=[Rollout("p", "y")]), stats)
    # Second token has k=exp(3)~20 outside [0.5,5] so it is masked (0 contribution).
    assert out.diagnostics["num_masked"] == 1.0
    assert out.diagnostics["masked_fraction"] == 0.5


def test_icepop_gate_keeps_or_zeroes_without_reweighting() -> None:
    # The objective gates the surrogate with a keep/zero indicator, not by the
    # ratio k, so the in-band surrogate is not scaled by k a second time.
    assert icepop_gate(1.0) == 1.0
    assert icepop_gate(2.5) == 1.0
    assert icepop_gate(0.5) == 1.0  # inclusive lower bound
    assert icepop_gate(5.0) == 1.0  # inclusive upper bound
    assert icepop_gate(0.4) == 0.0
    assert icepop_gate(6.0) == 0.0
    assert icepop_gate_seq([0.1, 0.5, 1.0, 5.0, 6.0]) == [0.0, 1.0, 1.0, 1.0, 0.0]


def test_icepop_does_not_double_apply_the_ratio() -> None:
    # One in-band token with k == 2.0 (train - infer = ln 2), advantage 1.0.
    # The clipped surrogate is f_clip(r * A) with r == k == 2.0; the clip band
    # is [1-eps, 1+eps]*A, so the clipped term is (1 + 0.2) * 1 = 1.2 and the
    # surrogate = min(2.0, 1.2) = 1.2. Gating keeps it as-is (gate == 1), so the
    # objective is 1.2 and the loss is -1.2. A mask of M(k) = k would instead
    # yield 2.0 * 1.2 = 2.4 (loss -2.4), the double-applied ratio the review
    # flagged.
    lp = math.log(2.0)
    stats = PolicyStats(
        token_logprobs_train=[[lp]],
        token_logprobs_infer=[[0.0]],
        token_logprobs_ref=[[lp]],
        advantages=[[1.0]],
    )
    out = IcePopObjective(gamma=0.0, clip_epsilon=0.2).compute(
        RolloutBatch(rollouts=[Rollout("p", "y")]), stats
    )
    assert out.loss == -1.2
    assert out.diagnostics["num_masked"] == 0.0


def test_objective_rejects_ragged_shapes() -> None:
    # infer row shorter than train row: a shape bug that must raise, not be
    # silently zero-filled into a wrong-but-finite loss.
    ragged = PolicyStats(
        token_logprobs_train=[[-1.0, -1.0]],
        token_logprobs_infer=[[-1.0]],
        token_logprobs_ref=[[-1.0, -1.0]],
        advantages=[[1.0, 1.0]],
    )
    batch = RolloutBatch(rollouts=[Rollout("p", "y")])
    with pytest.raises(ValueError, match="length mismatch"):
        GrpoBaseline().compute(batch, ragged)
    with pytest.raises(ValueError, match="length mismatch"):
        IcePopObjective().compute(batch, ragged)


def test_objective_rejects_mismatched_row_counts() -> None:
    mismatched = PolicyStats(
        token_logprobs_train=[[-1.0], [-1.0]],
        token_logprobs_infer=[[-1.0]],
        token_logprobs_ref=[[-1.0], [-1.0]],
        advantages=[[1.0], [1.0]],
    )
    batch = RolloutBatch(rollouts=[Rollout("p", "y")])
    with pytest.raises(ValueError, match="shape mismatch"):
        GrpoBaseline().compute(batch, mismatched)


def test_icepop_from_config_uses_bounds_and_gamma() -> None:
    cfg = IcePopConfig(alpha=0.5, beta=5.0, kl_coeff=0.1, clip_epsilon=0.2)
    icepop = IcePopObjective.from_config(cfg)
    assert icepop.alpha == 0.5
    assert icepop.beta == 5.0
    assert icepop.gamma == 0.1
    assert icepop.clip_epsilon == 0.2


def test_icepop_kl_penalty_reduces_objective() -> None:
    # With a reference policy differing from train, a positive gamma subtracts a
    # KL penalty, lowering the objective (raising the loss) vs gamma=0.
    stats = PolicyStats(
        token_logprobs_train=[[-1.0, -1.0]],
        token_logprobs_infer=[[-1.0, -1.0]],
        token_logprobs_ref=[[-2.0, -2.0]],
        advantages=[[1.0, 1.0]],
    )
    batch = RolloutBatch(rollouts=[Rollout("p", "y")])
    no_kl = IcePopObjective(gamma=0.0).compute(batch, stats)
    with_kl = IcePopObjective(gamma=0.5).compute(batch, stats)
    assert with_kl.loss > no_kl.loss
