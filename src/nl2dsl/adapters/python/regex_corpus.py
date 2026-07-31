"""Deterministic synthetic NL->regex corpus generator (pure stdlib).

DESIGN sections 4.5/6.1. This is the data foundation the RL loop and the
LoRA/DoRA/IcePop experiment consume. It produces a small, *learnable*
natural-language -> regular-expression corpus from a fixed set of templates
over a tiny vocabulary, so a small causal LM can plausibly learn the mapping
while the :class:`~nl2dsl.adapters.python.reward_oracle.VerifiableRewardOracle`
still verifies every candidate against labeled examples.

Key guarantees:

* **Reproducible.** All randomness flows through a single ``random.Random(seed)``
  so a given ``(seed, n_train, n_eval)`` always yields byte-identical corpora.
* **Disjoint splits.** Tasks are deduplicated by their ``(prompt, reference)``
  identity before being split, so the train and eval sets never share the same
  ``(prompt, reference)`` pair.
* **Oracle-consistent.** Every task carries a reference regex together with
  programmatically generated positives (strings the reference regex fully
  matches) and negatives (strings it rejects), so the oracle scores the
  reference regex ``passed=True`` / ``score=1.0`` by construction.

The single canonical prompt template lives in :data:`PROMPT_TEMPLATE`; the same
rendering is what the model backend / experiment must use so training and
inference prompts line up.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from nl2dsl.domain.models import Example, Sample, TaskSpec

__all__ = [
    "PROMPT_TEMPLATE",
    "REGEX_KIND",
    "render_prompt",
    "build_corpus",
]

#: The one canonical prompt template. The experiment/model backend MUST render
#: descriptions through :func:`render_prompt` so train/infer prompts match.
PROMPT_TEMPLATE = "Translate the description to a regex.\nDescription: {desc}\nRegex:"

#: The oracle kind every generated task is checked under.
REGEX_KIND = "regex"

#: Small, closed vocabulary of concrete words for the "one of the words" template.
_WORDS: tuple[str, ...] = (
    "cat",
    "dog",
    "sun",
    "map",
    "key",
    "box",
    "red",
    "top",
    "car",
    "pen",
    "fox",
    "cup",
    "bat",
    "owl",
    "jam",
    "log",
)

_DIGITS = "0123456789"
_LOWER = "abcdefghijklmnopqrstuvwxyz"

# A generated task before it becomes a Sample/Example: description, reference
# regex, and the labeled positive/negative example strings.
_GenTask = tuple[str, str, list[str], list[str]]


def render_prompt(desc: str) -> str:
    """Render a natural-language ``desc`` into the canonical model prompt."""
    return PROMPT_TEMPLATE.format(desc=desc)


def _digits(rng: random.Random, n: int) -> str:
    """Return a string of exactly ``n`` random decimal digits."""
    return "".join(rng.choice(_DIGITS) for _ in range(n))


def _letters(rng: random.Random, n: int) -> str:
    """Return a string of exactly ``n`` random lowercase letters."""
    return "".join(rng.choice(_LOWER) for _ in range(n))


def _tmpl_exactly_digits(rng: random.Random) -> _GenTask:
    """'exactly N digits' -> ``\\d{N}``."""
    n = rng.randint(2, 5)
    desc = f"exactly {n} digits"
    reference = rf"\d{{{n}}}"
    positives = [_digits(rng, n) for _ in range(3)]
    # Wrong length (too short / too long) and right length but with a letter.
    with_letter = list(_digits(rng, n - 1)) + [rng.choice(_LOWER)]
    rng.shuffle(with_letter)
    negatives = [
        _digits(rng, n - 1),
        _digits(rng, n + 1),
        "".join(with_letter),
    ]
    return desc, reference, positives, negatives


def _tmpl_exactly_letters(rng: random.Random) -> _GenTask:
    """'exactly N lowercase letters' -> ``[a-z]{N}``."""
    n = rng.randint(2, 5)
    desc = f"exactly {n} lowercase letters"
    reference = rf"[a-z]{{{n}}}"
    positives = [_letters(rng, n) for _ in range(3)]
    with_digit = list(_letters(rng, n - 1)) + [rng.choice(_DIGITS)]
    rng.shuffle(with_digit)
    negatives = [
        _letters(rng, n - 1),
        _letters(rng, n + 1),
        "".join(with_digit),
    ]
    return desc, reference, positives, negatives


def _tmpl_one_of_words(rng: random.Random) -> _GenTask:
    """'one of the words: W1, W2, W3' -> ``(W1|W2|W3)``."""
    chosen = rng.sample(_WORDS, 3)
    others = [w for w in _WORDS if w not in chosen]
    negatives = rng.sample(others, 3)
    desc = "one of the words: " + ", ".join(chosen)
    reference = "(" + "|".join(chosen) + ")"
    positives = list(chosen)
    return desc, reference, positives, negatives


def _tmpl_word_then_digits(rng: random.Random) -> _GenTask:
    """'a lowercase word then N digits' -> ``[a-z]+\\d{N}``."""
    n = rng.randint(1, 3)
    desc = f"a lowercase word then {n} digits"
    reference = rf"[a-z]+\d{{{n}}}"
    positives = [_letters(rng, rng.randint(1, 4)) + _digits(rng, n) for _ in range(3)]
    negatives = [
        _letters(rng, rng.randint(1, 4)),  # word only, no digits
        _digits(rng, n),  # digits only, no leading word
        _letters(rng, rng.randint(1, 4)) + _digits(rng, n + 1),  # too many digits
    ]
    return desc, reference, positives, negatives


def _tmpl_digits_then_optional_letters(rng: random.Random) -> _GenTask:
    """'digits then optional lowercase letters' -> ``\\d+[a-z]*``."""
    desc = "digits then optional lowercase letters"
    reference = r"\d+[a-z]*"
    positives = [
        _digits(rng, rng.randint(1, 3)),
        _digits(rng, rng.randint(1, 3)) + _letters(rng, rng.randint(1, 3)),
        _digits(rng, rng.randint(1, 3)) + _letters(rng, rng.randint(1, 3)),
    ]
    negatives = [
        _letters(rng, rng.randint(1, 3)),  # letters only, no leading digit
        "",  # empty
        _letters(rng, rng.randint(1, 2)) + _digits(rng, rng.randint(1, 2)),  # letters first
    ]
    return desc, reference, positives, negatives


# The template registry. Adding a template here widens the corpus vocabulary.
_TEMPLATES: tuple[Callable[[random.Random], _GenTask], ...] = (
    _tmpl_exactly_digits,
    _tmpl_exactly_letters,
    _tmpl_one_of_words,
    _tmpl_word_then_digits,
    _tmpl_digits_then_optional_letters,
)


def _generate_unique(rng: random.Random, count: int) -> list[_GenTask]:
    """Generate ``count`` tasks unique by their ``(prompt, reference)`` identity."""
    tasks: list[_GenTask] = []
    seen: set[tuple[str, str]] = set()
    # Generous attempt budget: the templates yield far more than `count`
    # distinct (prompt, reference) pairs for any realistic corpus size.
    max_attempts = max(1000, count * 200)
    attempts = 0
    while len(tasks) < count:
        if attempts >= max_attempts:
            raise ValueError(
                f"could not generate {count} unique tasks after {attempts} attempts; "
                "request a smaller corpus or add templates"
            )
        attempts += 1
        template = rng.choice(_TEMPLATES)
        desc, reference, positives, negatives = template(rng)
        key = (render_prompt(desc), reference)
        if key in seen:
            continue
        seen.add(key)
        tasks.append((desc, reference, positives, negatives))
    return tasks


def _to_sample(task: _GenTask) -> Sample:
    """Convert a generated task into a training :class:`Sample`."""
    desc, reference, positives, negatives = task
    return Sample(
        prompt=render_prompt(desc),
        target=reference,
        meta={
            "kind": REGEX_KIND,
            "description": desc,
            "positives": list(positives),
            "negatives": list(negatives),
        },
    )


def _to_example(task: _GenTask) -> Example:
    """Convert a generated task into an oracle-checkable eval :class:`Example`."""
    desc, reference, positives, negatives = task
    return Example(
        prompt=render_prompt(desc),
        task=TaskSpec(
            kind=REGEX_KIND,
            reference=reference,
            meta={
                "description": desc,
                "positives": list(positives),
                "negatives": list(negatives),
            },
        ),
    )


def build_corpus(seed: int, n_train: int, n_eval: int) -> tuple[list[Sample], list[Example]]:
    """Build a reproducible NL->regex corpus with disjoint train/eval splits.

    Returns ``(train_samples, eval_examples)``. The same ``(seed, n_train,
    n_eval)`` always yields an identical corpus, and no ``(prompt, reference)``
    pair appears in both splits.
    """
    if n_train < 0 or n_eval < 0:
        raise ValueError("n_train and n_eval must be non-negative")
    rng = random.Random(seed)
    tasks = _generate_unique(rng, n_train + n_eval)
    train_tasks = tasks[:n_train]
    eval_tasks = tasks[n_train : n_train + n_eval]
    train = [_to_sample(task) for task in train_tasks]
    eval_examples = [_to_example(task) for task in eval_tasks]
    return train, eval_examples
