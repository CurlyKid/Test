"""Oracle-based evaluation harness (DESIGN section 8).

This is the single measurement point that makes LoRA vs DoRA vs IcePop runs
directly comparable. Given a :class:`~nl2dsl.ports.dataset_port.DatasetPort`, a
:class:`~nl2dsl.ports.model_backend_port.ModelBackendPort`, and a
:class:`~nl2dsl.ports.reward_port.RewardPort`, it:

1. pulls eval examples (NL prompt + ``TaskSpec``) from the dataset,
2. generates candidate DSL strings (via the backend, or an injected generation
   function so the harness runs without heavy deps), and
3. scores each candidate through the deterministic oracle,

then aggregates the **oracle-pass rate** and the **exact-match rate** (plus a
mean reward) into a comparable :class:`EvalReport`. The generation step is
injectable specifically so the harness is runnable in tests and CI without a
loaded model or the ``ml`` extra.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from nl2dsl.domain.models import DataConfig, Example, Model, RewardResult
from nl2dsl.ports.dataset_port import DatasetPort
from nl2dsl.ports.model_backend_port import ModelBackendPort
from nl2dsl.ports.reward_port import RewardPort

__all__ = ["EvalReport", "EvalHarness"]

# A generation function maps (model, prompts) -> candidate strings. Injecting one
# lets the harness run without a real ModelBackendPort/heavy deps.
GenerateFn = Callable[[Model, Sequence[str]], Sequence[str]]


def _normalize(text: str) -> str:
    """Whitespace-collapsing normalization for exact-match comparison."""
    return " ".join(text.split()).strip()


@dataclass
class EvalReport:
    """Aggregated, comparable metrics for one evaluation run."""

    num_examples: int = 0
    oracle_pass_rate: float = 0.0
    exact_match_rate: float = 0.0
    mean_score: float = 0.0
    results: list[RewardResult] = field(default_factory=list)


@dataclass
class EvalHarness:
    """Score a model on an eval split through the oracle (comparable metrics).

    ``generate_fn`` optionally overrides the backend's generation, which lets
    the harness run deterministically in tests without a loaded model. When
    omitted, :meth:`ModelBackendPort.generate` is used.
    """

    backend: ModelBackendPort
    reward: RewardPort
    generate_fn: GenerateFn | None = None

    def _generate(self, model: Model, prompts: Sequence[str]) -> Sequence[str]:
        """Generate candidates via the injected function or the backend."""
        if self.generate_fn is not None:
            return self.generate_fn(model, prompts)
        return self.backend.generate(model, prompts)

    def run(self, model: Model, dataset: DatasetPort, config: DataConfig) -> EvalReport:
        """Evaluate ``model`` over the dataset's eval split and aggregate metrics."""
        examples: list[Example] = list(dataset.eval_examples(config))
        if not examples:
            return EvalReport()

        prompts = [ex.prompt for ex in examples]
        candidates = list(self._generate(model, prompts))
        tasks = [ex.task for ex in examples]
        results = list(self.reward.batch_score(candidates, tasks))

        n = len(results)
        passed = sum(1 for r in results if r.passed)
        exact = sum(
            1
            for cand, ex in zip(candidates, examples, strict=False)
            if _normalize(cand) == _normalize(ex.task.reference)
        )
        total_score = sum(r.score for r in results)

        return EvalReport(
            num_examples=n,
            oracle_pass_rate=passed / n,
            exact_match_rate=exact / n,
            mean_score=total_score / n,
            results=results,
        )
