"""Tests for the deterministic synthetic NL->regex corpus generator."""

from __future__ import annotations

from nl2dsl.adapters.python.dataset import InMemoryDataset
from nl2dsl.adapters.python.regex_corpus import (
    PROMPT_TEMPLATE,
    REGEX_KIND,
    build_corpus,
    render_prompt,
)
from nl2dsl.adapters.python.reward_oracle import VerifiableRewardOracle
from nl2dsl.domain.models import DataConfig, Example, Sample, TaskSpec


def test_prompt_template_is_canonical() -> None:
    assert PROMPT_TEMPLATE == "Translate the description to a regex.\nDescription: {desc}\nRegex:"
    assert render_prompt("exactly 3 digits").endswith("Description: exactly 3 digits\nRegex:")


def test_sizes_match_requested() -> None:
    train, eval_examples = build_corpus(seed=0, n_train=12, n_eval=6)
    assert len(train) == 12
    assert len(eval_examples) == 6
    assert all(isinstance(s, Sample) for s in train)
    assert all(isinstance(e, Example) for e in eval_examples)


def test_same_seed_reproduces_identical_corpus() -> None:
    train_a, eval_a = build_corpus(seed=7, n_train=15, n_eval=8)
    train_b, eval_b = build_corpus(seed=7, n_train=15, n_eval=8)

    assert [(s.prompt, s.target, s.meta) for s in train_a] == [
        (s.prompt, s.target, s.meta) for s in train_b
    ]
    assert [(e.prompt, e.task.reference, e.task.meta) for e in eval_a] == [
        (e.prompt, e.task.reference, e.task.meta) for e in eval_b
    ]


def test_different_seed_changes_corpus() -> None:
    train_a, _ = build_corpus(seed=1, n_train=20, n_eval=5)
    train_b, _ = build_corpus(seed=2, n_train=20, n_eval=5)
    assert [(s.prompt, s.target) for s in train_a] != [(s.prompt, s.target) for s in train_b]


def test_train_eval_splits_are_disjoint() -> None:
    train, eval_examples = build_corpus(seed=3, n_train=20, n_eval=12)
    train_keys = {(s.prompt, s.target) for s in train}
    eval_keys = {(e.prompt, e.task.reference) for e in eval_examples}
    assert train_keys.isdisjoint(eval_keys)


def test_reference_regexes_are_oracle_consistent() -> None:
    # Every generated reference regex must match all its own positives and reject
    # all its negatives: the oracle scores the reference passed=True score=1.0.
    oracle = VerifiableRewardOracle()
    train, eval_examples = build_corpus(seed=5, n_train=40, n_eval=20)

    for sample in train:
        assert sample.meta["kind"] == REGEX_KIND
        task = _task_from_sample(sample)
        result = oracle.score(sample.target, task)
        assert result.passed is True, (sample.target, task.meta, result.detail)
        assert result.score == 1.0

    for example in eval_examples:
        assert example.task.kind == REGEX_KIND
        result = oracle.score(example.task.reference, example.task)
        assert result.passed is True, (example.task.reference, example.task.meta, result.detail)
        assert result.score == 1.0


def test_reference_is_oracle_consistent_under_partial_credit() -> None:
    # Dense scoring must also grade the reference regex as fully correct.
    oracle = VerifiableRewardOracle(partial_credit=True)
    train, eval_examples = build_corpus(seed=9, n_train=30, n_eval=15)
    for example in eval_examples:
        result = oracle.score(example.task.reference, example.task)
        assert result.passed is True
        assert result.score == 1.0
    for sample in train:
        result = oracle.score(sample.target, _task_from_sample(sample))
        assert result.passed is True
        assert result.score == 1.0


def test_every_task_has_at_least_three_positives_and_negatives() -> None:
    _, eval_examples = build_corpus(seed=11, n_train=0, n_eval=25)
    for example in eval_examples:
        assert len(example.task.meta["positives"]) >= 3
        assert len(example.task.meta["negatives"]) >= 3


def test_from_regex_corpus_populates_dataset() -> None:
    dataset = InMemoryDataset.from_regex_corpus(seed=4, n_train=10, n_eval=5)
    assert isinstance(dataset, InMemoryDataset)
    assert len(dataset) == 10

    examples = list(dataset.eval_examples(DataConfig()))
    assert len(examples) == 5

    batches = list(dataset.train_batches(DataConfig(batch_size=4, seed=0)))
    assert sum(len(b) for b in batches) == 10


def _task_from_sample(sample: Sample) -> TaskSpec:
    return TaskSpec(
        kind=sample.meta["kind"],
        reference=sample.target,
        meta={
            "positives": sample.meta["positives"],
            "negatives": sample.meta["negatives"],
        },
    )
