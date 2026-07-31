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


def test_regex_without_positives_fails_closed() -> None:
    oracle = VerifiableRewardOracle()
    # A task with no positive examples must NOT hand out free reward to any
    # pattern that merely compiles.
    task = TaskSpec(kind="regex", reference="", meta={})
    result = oracle.score(r".*", task)
    assert result.passed is False
    assert result.score == 0.0
    assert "no positive" in result.detail
    # Even the empty pattern (compiles, matches everything) fails closed.
    assert oracle.score(r"", task).passed is False


def test_unsupported_kind_is_rejected() -> None:
    oracle = VerifiableRewardOracle()
    # sql/config are anticipated DSLs with no oracle yet; they must not be
    # silently graded by string exact-match.
    task = TaskSpec(kind="sql", reference="SELECT 1")
    result = oracle.score("SELECT 1", task)
    assert result.passed is False
    assert result.score == 0.0
    assert "unsupported task kind" in result.detail


def test_exact_match_normalizes_whitespace() -> None:
    oracle = VerifiableRewardOracle()
    task = TaskSpec(kind="exact", reference="SELECT  a FROM t")
    assert oracle.score("SELECT a FROM t", task).passed is True
    assert oracle.score("SELECT a FROM x", task).passed is False


def test_partial_credit_fully_correct_scores_one() -> None:
    oracle = VerifiableRewardOracle(partial_credit=True)
    result = oracle.score(r"ca[trn]", _regex_task())
    assert result.passed is True
    assert result.score == 1.0


def test_partial_credit_partial_match_is_fractional_and_not_passed() -> None:
    oracle = VerifiableRewardOracle(partial_credit=True)
    # r"ca[tr]" matches "cat" and "car" (2/3 positives) but not "can"; it rejects
    # all three negatives. So 5/6 labeled examples are handled correctly.
    result = oracle.score(r"ca[tr]", _regex_task())
    assert result.passed is False
    assert 0.0 < result.score < 1.0
    assert result.score == 5 / 6


def test_partial_credit_matching_negative_lowers_score() -> None:
    oracle = VerifiableRewardOracle(partial_credit=True)
    # r".a." matches all 3 positives, and of the negatives ("dog", "bat", "c")
    # it wrongly matches "bat" but correctly rejects "dog" and "c". So 3
    # positives + 2 negatives handled correctly = 5/6.
    result = oracle.score(r".a.", _regex_task())
    assert result.passed is False
    assert result.score == 5 / 6


def test_partial_credit_preserves_fail_closed_and_uncompilable() -> None:
    oracle = VerifiableRewardOracle(partial_credit=True)
    # Fail closed when there are no positives, even in dense mode.
    no_pos = TaskSpec(kind="regex", reference="", meta={})
    closed = oracle.score(r".*", no_pos)
    assert closed.passed is False
    assert closed.score == 0.0
    assert "no positive" in closed.detail
    # Uncompilable still scores 0.0 / not passed.
    bad = oracle.score(r"(unclosed[", _regex_task())
    assert bad.passed is False
    assert bad.score == 0.0
    assert "uncompilable" in bad.detail


def test_partial_credit_preserves_unsupported_kind_rejection() -> None:
    oracle = VerifiableRewardOracle(partial_credit=True)
    task = TaskSpec(kind="sql", reference="SELECT 1")
    result = oracle.score("SELECT 1", task)
    assert result.passed is False
    assert result.score == 0.0
    assert "unsupported task kind" in result.detail


def test_default_mode_stays_binary() -> None:
    # Without partial_credit the score is strictly binary, even on a near-miss.
    oracle = VerifiableRewardOracle()
    result = oracle.score(r"ca[tr]", _regex_task())
    assert result.passed is False
    assert result.score == 0.0


def test_batch_score_parallel_sequences() -> None:
    oracle = VerifiableRewardOracle()
    tasks = [_regex_task(), TaskSpec(kind="exact", reference="foo")]
    results = oracle.batch_score([r"ca[trn]", "foo"], tasks)
    assert [r.passed for r in results] == [True, True]
