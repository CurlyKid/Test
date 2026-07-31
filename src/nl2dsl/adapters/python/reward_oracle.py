"""Verifiable NL->DSL reward oracle (RewardPort reference impl).

DESIGN section 4.2. The reward here is *oracle-checked*, not a learned proxy:
correctness is decided by compiling/parsing the candidate DSL and testing it
against labeled examples, which is what keeps LoRA/DoRA/IcePop runs directly
comparable. Scoring is deterministic and side-effect free, and no malformed
model output ever raises: an uncompilable or invalid candidate scores ``0.0``
with ``passed=False`` and a human-readable ``detail``.

Two checkers are provided and selected by :attr:`TaskSpec.kind`:

* ``"regex"`` -- compile the candidate as a Python regular expression and
  require it to fully match every positive example in ``TaskSpec.meta`` and
  reject every negative example.
* ``"exact"`` (also the empty-kind default) -- normalized exact-match against
  :attr:`TaskSpec.reference` (whitespace-collapsed, stripped).

Only these two kinds are implemented. Any other kind (for example the ``sql``
or ``config`` grammars DESIGN anticipates) is rejected explicitly with
``passed=False`` rather than silently graded by the wrong checker.

The regex positive/negative examples travel in ``TaskSpec.meta`` under the keys
``"positives"`` and ``"negatives"`` (lists of strings). A regex task must carry
at least one positive example; the oracle fails closed otherwise.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from nl2dsl.domain.models import RewardResult, TaskSpec

__all__ = ["VerifiableRewardOracle"]


def _normalize(text: str) -> str:
    """Collapse whitespace and strip so trivially different strings compare equal."""
    return " ".join(text.split()).strip()


class VerifiableRewardOracle:
    """Deterministic oracle scoring candidate DSL strings (implements RewardPort)."""

    def __init__(self, *, full_match: bool = True, partial_credit: bool = False) -> None:
        """Configure the regex checker.

        ``full_match`` requires the compiled pattern to match a positive
        example in its entirety (``re.fullmatch``); when False a search anywhere
        in the string counts as a match.

        ``partial_credit`` opts in to *dense* regex scoring for RL: when True the
        regex checker returns a graded fractional ``score`` equal to the
        proportion of labeled examples handled correctly (positives matched plus
        negatives rejected, over the total labeled), giving a smoother reward
        signal. It does NOT relax the verdict: ``passed`` still requires every
        positive matched, every negative rejected, and at least one positive.
        The fail-closed (no-positives), uncompilable-regex, and unsupported-kind
        behaviors are unchanged. When False (the default) scoring is exactly the
        original binary ``1.0``/``0.0``.
        """
        self.full_match = full_match
        self.partial_credit = partial_credit

    #: DSL kinds this oracle actually implements a checker for. Anything else is
    #: rejected explicitly (fail closed) rather than silently exact-matched.
    SUPPORTED_KINDS = frozenset({"regex", "exact"})

    def score(self, candidate: str, task: TaskSpec) -> RewardResult:
        """Oracle-check one candidate DSL string against ``task``; never raises."""
        kind = (task.kind or "exact").lower()
        if kind == "regex":
            return self._score_regex(candidate, task)
        if kind == "exact":
            return self._score_exact(candidate, task)
        # DESIGN lists sql/config as future kinds, but no oracle exists for them
        # yet. Grading them by string equality would silently score with the
        # wrong checker, so refuse instead of failing open.
        return RewardResult(
            score=0.0,
            passed=False,
            detail=f"unsupported task kind: {kind!r} (no oracle implemented)",
        )

    def batch_score(
        self, candidates: Sequence[str], tasks: Sequence[TaskSpec]
    ) -> Sequence[RewardResult]:
        """Vectorized convenience over :meth:`score` (parallel sequences)."""
        return [
            self.score(candidate, task) for candidate, task in zip(candidates, tasks, strict=False)
        ]

    def _score_exact(self, candidate: str, task: TaskSpec) -> RewardResult:
        """Normalized exact-match check against ``task.reference``."""
        if _normalize(candidate) == _normalize(task.reference):
            return RewardResult(score=1.0, passed=True, detail="exact match")
        return RewardResult(score=0.0, passed=False, detail="no exact match")

    def _score_regex(self, candidate: str, task: TaskSpec) -> RewardResult:
        """Compile the candidate regex and check it against labeled examples.

        Returns ``passed=True`` with ``score=1.0`` only when the compiled
        pattern matches every positive example and rejects every negative one.
        An uncompilable pattern yields ``score=0.0``/``passed=False`` and never
        raises. Fails closed when the task carries no positive examples: without
        at least one positive to verify against, any pattern that merely
        compiles would otherwise earn full reward, which is exactly the
        unearned signal a verifiable oracle must prevent.
        """
        try:
            pattern = re.compile(candidate)
        except re.error as exc:
            return RewardResult(score=0.0, passed=False, detail=f"uncompilable regex: {exc}")

        positives = _string_list(task.meta.get("positives"))
        negatives = _string_list(task.meta.get("negatives"))

        if not positives:
            return RewardResult(
                score=0.0,
                passed=False,
                detail="no positive examples; oracle cannot verify (fail closed)",
            )

        matcher = pattern.fullmatch if self.full_match else pattern.search

        if self.partial_credit:
            return self._score_regex_partial(matcher, positives, negatives)

        for text in positives:
            if matcher(text) is None:
                return RewardResult(
                    score=0.0,
                    passed=False,
                    detail=f"failed to match positive example: {text!r}",
                )
        for text in negatives:
            if matcher(text) is not None:
                return RewardResult(
                    score=0.0,
                    passed=False,
                    detail=f"incorrectly matched negative example: {text!r}",
                )

        total = len(positives) + len(negatives)
        return RewardResult(score=1.0, passed=True, detail=f"passed {total} labeled example(s)")

    def _score_regex_partial(
        self,
        matcher: Callable[[str], re.Match[str] | None],
        positives: list[str],
        negatives: list[str],
    ) -> RewardResult:
        """Graded regex scoring for dense RL reward (opt-in ``partial_credit``).

        ``score`` is the fraction of labeled examples handled correctly
        (positives matched plus negatives rejected) over the total labeled.
        ``passed`` keeps the strict semantics: every positive matched and every
        negative rejected (there is always at least one positive here, as the
        fail-closed guard runs first).
        """
        pos_correct = sum(1 for text in positives if matcher(text) is not None)
        neg_correct = sum(1 for text in negatives if matcher(text) is None)
        total = len(positives) + len(negatives)
        correct = pos_correct + neg_correct
        passed = pos_correct == len(positives) and neg_correct == len(negatives)
        score = correct / total
        return RewardResult(
            score=score,
            passed=passed,
            detail=f"partial credit: {correct}/{total} labeled example(s) correct",
        )


def _string_list(value: object) -> list[str]:
    """Coerce a meta value into a list of strings; tolerant of missing/None."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]
