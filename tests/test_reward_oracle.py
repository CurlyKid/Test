"""Unit tests for the verifiable NL->DSL reward oracle (RewardPort)."""

from __future__ import annotations

from nl2dsl.adapters.python.reward_oracle import VerifiableRewardOracle
from nl2dsl.domain.models import TaskSpec
from nl2dsl.ports.reward_port import RewardPort


def test_oracle_satisfies_the_port() -> None:
    assert isinstance(VerifiableRewardOracle(), RewardPort)


def _regex_task(reference: str = "") -> TaskSpec:
    return TaskSpec(
        kind="regex",
        reference=reference,
        meta={
            "positives": ["cat", "car", "can"],
            "negatives": ["dog", "bat", "c"],
        },
    )


def test_regex_correct_pattern_passes() -> None:
    oracle = VerifiableRewardOracle()
    result = oracle.score(r"ca[trn]", _regex_task())
    assert result.passed is True
    assert result.score == 1.0


def test_regex_incorrect_pattern_fails() -> None:
    oracle = VerifiableRewardOracle()
    # Matches positives but also matches a negative ("bat" via .a.), so it fails.
    result = oracle.score(r".a.", _regex_task())
    assert result.passed is False
    assert result.score == 0.0


def test_regex_pattern_missing_positive_fails() -> None:
    oracle = VerifiableRewardOracle()
    # Only matches "cat", not "car"/"can".
    result = oracle.score(r"cat", _regex_task())
    assert result.passed is False
    assert result.score == 0.0


def test_uncompilable_pattern_never_raises() -> None:
    oracle = VerifiableRewardOracle()
    result = oracle.score(r"(unclosed[", _regex_task())
    assert result.passed is False
    assert result.score == 0.0
    assert "uncompilable" in result.detail


def test_exact_match_normalizes_whitespace() -> None:
    oracle = VerifiableRewardOracle()
    task = TaskSpec(kind="exact", reference="SELECT  a FROM t")
    assert oracle.score("SELECT a FROM t", task).passed is True
    assert oracle.score("SELECT a FROM x", task).passed is False


def test_batch_score_parallel_sequences() -> None:
    oracle = VerifiableRewardOracle()
    tasks = [_regex_task(), TaskSpec(kind="exact", reference="foo")]
    results = oracle.batch_score([r"ca[trn]", "foo"], tasks)
    assert [r.passed for r in results] == [True, True]
