"""End-to-end experiment entry point (DESIGN sections 8, 10 step 6).

This is the single, reproducible CLI that MEASURES the LoRA vs DoRA vs
IcePop-stabilized GRPO comparison on the verifiable NL->regex oracle. It wires
the six ports (via the concrete Python reference adapters) into the same flow
the :class:`~nl2dsl.domain.training_loop.FineTuneLoop` expresses:

    dataset -> rollouts (ModelBackendPort) -> reward oracle (RewardPort)
            -> group-relative advantages -> GRPO/IcePop objective
            -> adapter-only optimizer step (TrainerPort) -> eval harness.

Every condition is driven from the SAME seed and dataset and shares a common
SFT warmup, so measured differences reflect the METHOD (adapter kind and
objective), not the data or the initialization schedule.

This module is an ``ml``-only entry point: it is NOT imported by the domain
core or the ports, so importing ``torch``/``matplotlib`` at the top here does
not violate NFR2 (the core still imports with only the base install). Run it
with::

    python -m nl2dsl.experiment --preset full --output-dir results

The ``smoke`` preset uses ``sshleifer/tiny-gpt2`` (tiny, untrained weights) for
CI/quick verification; the ``full`` preset uses ``gpt2`` with learnable sizes.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from nl2dsl.adapters.python import make_adapter
from nl2dsl.adapters.python.dataset import InMemoryDataset
from nl2dsl.adapters.python.grpo_icepop import GrpoBaseline, IcePopObjective
from nl2dsl.adapters.python.hf_trainer import HfTrainer, TrainRuntime
from nl2dsl.adapters.python.model_backend import HfModelBackend
from nl2dsl.adapters.python.reward_oracle import VerifiableRewardOracle
from nl2dsl.domain.models import (
    AdapterConfig,
    AdapterKind,
    DataConfig,
    IcePopConfig,
    ModelConfig,
    TrainConfig,
)

__all__ = [
    "ExperimentConfig",
    "ConditionResult",
    "CONDITIONS",
    "smoke_config",
    "full_config",
    "run_condition",
    "run_experiment",
    "write_outputs",
    "main",
]

# condition name -> (adapter kind, use IcePop-decorated GRPO, RL enabled)
CONDITIONS: dict[str, tuple[AdapterKind, bool, bool]] = {
    "sft_baseline": (AdapterKind.LORA, False, False),
    "grpo_lora": (AdapterKind.LORA, False, True),
    "grpo_dora": (AdapterKind.DORA, False, True),
    "icepop_lora": (AdapterKind.LORA, True, True),
    "icepop_dora": (AdapterKind.DORA, True, True),
}

DEFAULT_CONDITIONS: tuple[str, ...] = tuple(CONDITIONS)


@dataclass(frozen=True)
class ExperimentConfig:
    """All knobs for one experiment run (shared across every condition)."""

    model_name: str
    seed: int = 0
    # dataset
    n_train: int = 64
    n_eval: int = 24
    batch_size: int = 8
    # adapter
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ()
    # RL loop
    rl_steps: int = 18
    group_size: int = 6
    inner_epochs: int = 2
    learning_rate: float = 2e-4
    grad_clip_norm: float = 1.0
    # sampling
    max_new_tokens: int = 16
    do_sample: bool = True
    top_k: int = 50
    temperature: float = 1.0
    # icepop
    icepop_alpha: float = 0.5
    icepop_beta: float = 5.0
    icepop_kl_coeff: float = 0.05
    icepop_clip_epsilon: float = 0.2
    # grpo
    grpo_clip_epsilon: float = 0.2
    # sft warmup (shared common init)
    sft_warmup_steps: int = 60
    # output
    output_dir: str = "results"
    conditions: tuple[str, ...] = DEFAULT_CONDITIONS


@dataclass
class ConditionResult:
    """Measured metrics for one condition."""

    condition: str
    adapter: str
    objective: str
    rl_enabled: bool
    oracle_pass_rate: float = 0.0
    exact_match_rate: float = 0.0
    mean_reward: float = 0.0
    num_examples: float = 0.0
    wall_clock_s: float = 0.0
    train_reward_mean: float = 0.0
    final_reward_mean: float = 0.0
    masked_fraction_mean: float = 0.0
    masked_fraction_final: float = 0.0
    mean_kl_mean: float = 0.0
    mean_kl_final: float = 0.0
    error: str = ""


def smoke_config(**overrides: Any) -> ExperimentConfig:
    """Tiny/fast preset for CI and quick verification (untrained tiny-gpt2)."""
    base = ExperimentConfig(
        model_name="sshleifer/tiny-gpt2",
        seed=0,
        n_train=6,
        n_eval=4,
        batch_size=4,
        rank=4,
        alpha=8.0,
        rl_steps=1,
        group_size=2,
        inner_epochs=1,
        max_new_tokens=8,
        sft_warmup_steps=1,
        icepop_kl_coeff=0.05,
    )
    return replace(base, **overrides) if overrides else base


def full_config(**overrides: Any) -> ExperimentConfig:
    """Real measured preset on ``gpt2`` sized to finish in minutes on CPU.

    The regime is tuned so the RL comparison is INFORMATIVE, which requires two
    things at once:

    * **RL headroom.** ``sft_warmup_steps`` is deliberately short so the shared
      SFT baseline lands clearly BELOW the oracle-pass ceiling. If the warmup
      already solved the task (pass rate 1.0), every RL condition would start
      saturated and the comparison could only show maintenance or collapse, not
      improvement. A sub-ceiling baseline leaves room for RL to move in either
      direction.
    * **A firing IcePop gate.** ``inner_epochs`` and a moderate
      ``learning_rate`` are set so the live TRAIN policy drifts from the frozen
      INFER snapshot within each rollout batch. Some per-token ratios
      ``k = pi_train / pi_infer`` then leave the documented ``[0.5, 5.0]`` band
      and get gated out of the surrogate, so ``masked_fraction`` is non-zero and
      the gate mechanism (not just the KL penalty) is exercised. The learning
      rate is moderate (``5e-4``) rather than aggressive (``1e-3``) so the gate
      still fires without driving the LoRA condition straight to collapse.

    The GRPO and IcePop conditions share every knob (seed, corpus, warmup,
    ``inner_epochs``, ``learning_rate``), so the comparison stays controlled and
    differs only in the objective. The band stays at the documented default.
    """
    base = ExperimentConfig(
        model_name="gpt2",
        inner_epochs=6,
        learning_rate=5e-4,
        rl_steps=24,
        sft_warmup_steps=20,
    )
    return replace(base, **overrides) if overrides else base


def _runtime(config: ExperimentConfig) -> TrainRuntime:
    """Build the trainer runtime knobs for a condition."""
    return TrainRuntime(
        inner_epochs=config.inner_epochs,
        prompts_per_step=2,
        max_new_tokens=config.max_new_tokens,
        do_sample=config.do_sample,
        top_k=config.top_k,
        temperature=config.temperature,
        grad_clip_norm=config.grad_clip_norm,
        warmup_steps=config.sft_warmup_steps,
        eval_interval=0,
        checkpoint_interval=0,
        run_dir=None,
    )


def run_condition(config: ExperimentConfig, name: str) -> ConditionResult:
    """Build model+adapter, run (SFT warmup +) RL, then oracle-eval one condition.

    All conditions share the same seed, dataset, and SFT warmup schedule so the
    only intended differences are the adapter kind (LoRA vs DoRA) and the
    objective (plain GRPO vs IcePop-decorated GRPO). ``sft_baseline`` runs the
    shared SFT warmup with ``rl_steps=0`` and is the pre-RL reference point.
    """
    adapter_kind, use_icepop, rl_enabled = CONDITIONS[name]
    objective_name = "icepop" if use_icepop else ("grpo" if rl_enabled else "sft")

    result = ConditionResult(
        condition=name,
        adapter=adapter_kind.value,
        objective=objective_name,
        rl_enabled=rl_enabled,
    )

    backend = HfModelBackend()
    base_model = backend.load(ModelConfig(model_name=config.model_name))
    adapter = make_adapter(adapter_kind)
    adapter_config = AdapterConfig(
        kind=adapter_kind,
        rank=config.rank,
        alpha=config.alpha,
        dropout=config.dropout,
        target_modules=config.target_modules,
    )
    model = adapter.apply(base_model, adapter_config)

    dataset = InMemoryDataset.from_regex_corpus(
        seed=config.seed, n_train=config.n_train, n_eval=config.n_eval
    )
    # Dense (partial-credit) reward for the RL signal; the same graded oracle at
    # eval gives a meaningful mean_reward while `passed` (oracle_pass_rate) stays
    # strict.
    rl_reward = VerifiableRewardOracle(partial_credit=True)
    eval_reward = VerifiableRewardOracle(partial_credit=True)

    icepop_config: IcePopConfig | None = None
    if use_icepop:
        icepop_config = IcePopConfig(
            alpha=config.icepop_alpha,
            beta=config.icepop_beta,
            kl_coeff=config.icepop_kl_coeff,
            clip_epsilon=config.icepop_clip_epsilon,
        )
        objective: Any = IcePopObjective.from_config(icepop_config)
    else:
        objective = GrpoBaseline(clip_epsilon=config.grpo_clip_epsilon)

    steps = config.rl_steps if rl_enabled else 0
    runtime = _runtime(config)
    data_config = DataConfig(seed=config.seed, batch_size=config.batch_size)
    train_config = TrainConfig(
        adapter=adapter_config,
        learning_rate=config.learning_rate,
        steps=steps,
        group_size=config.group_size,
        icepop=icepop_config,
        seed=config.seed,
        meta={"runtime": runtime, "data_config": data_config},
    )

    trainer = HfTrainer(backend=backend, adapter=adapter)

    start = time.time()
    report = trainer.train(model, dataset, objective, rl_reward, train_config)
    eval_metrics = trainer.eval_step(model, dataset, eval_reward, train_config)
    result.wall_clock_s = time.time() - start

    result.oracle_pass_rate = eval_metrics["oracle_pass_rate"]
    result.exact_match_rate = eval_metrics["exact_match"]
    result.mean_reward = eval_metrics["mean_score"]
    result.num_examples = eval_metrics["num_examples"]
    result.train_reward_mean = report.metrics.get("train_reward_mean", 0.0)
    result.final_reward_mean = report.metrics.get("final_reward_mean", 0.0)
    result.masked_fraction_mean = report.metrics.get("masked_fraction_mean", 0.0)
    result.masked_fraction_final = report.metrics.get("masked_fraction_final", 0.0)
    result.mean_kl_mean = report.metrics.get("mean_kl_mean", 0.0)
    result.mean_kl_final = report.metrics.get("mean_kl_final", 0.0)
    return result


def run_experiment(config: ExperimentConfig) -> dict[str, Any]:
    """Run every requested condition and return a machine-readable result dict."""
    results: list[ConditionResult] = []
    for name in config.conditions:
        if name not in CONDITIONS:
            raise ValueError(f"unknown condition: {name!r}; choices: {sorted(CONDITIONS)}")
        print(f"[experiment] running condition: {name}", flush=True)
        result = run_condition(config, name)
        print(
            f"[experiment]   {name}: pass={result.oracle_pass_rate:.3f} "
            f"exact={result.exact_match_rate:.3f} mean_reward={result.mean_reward:.3f} "
            f"wall={result.wall_clock_s:.1f}s",
            flush=True,
        )
        results.append(result)

    return {
        "config": asdict(config),
        "conditions": {r.condition: asdict(r) for r in results},
    }


# -- output / plots / RESULTS.md ------------------------------------------------
def _plot(results: dict[str, Any], plots_dir: Path) -> list[str]:
    """Render comparison bar charts (headless). Guarded by the caller."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    conditions = list(results["conditions"].keys())
    rows = [results["conditions"][c] for c in conditions]
    written: list[str] = []

    # (1) oracle-pass / exact-match per condition.
    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(conditions))
    width = 0.38
    ax.bar(
        [i - width / 2 for i in x],
        [r["oracle_pass_rate"] for r in rows],
        width,
        label="oracle pass rate",
    )
    ax.bar(
        [i + width / 2 for i in x],
        [r["exact_match_rate"] for r in rows],
        width,
        label="exact match rate",
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(conditions, rotation=20, ha="right")
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1)
    ax.set_title("Oracle pass / exact match per condition")
    ax.legend()
    fig.tight_layout()
    path = plots_dir / "oracle_pass_exact_match.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(str(path))

    # (2) mean reward (dense eval) + mean train reward per condition.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(
        [i - width / 2 for i in x],
        [r["mean_reward"] for r in rows],
        width,
        label="eval mean reward",
    )
    ax.bar(
        [i + width / 2 for i in x],
        [r["train_reward_mean"] for r in rows],
        width,
        label="train reward mean",
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(conditions, rotation=20, ha="right")
    ax.set_ylabel("reward")
    ax.set_title("Mean reward per condition")
    ax.legend()
    fig.tight_layout()
    path = plots_dir / "mean_reward.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(str(path))
    return written


def _results_markdown(results: dict[str, Any], plot_paths: list[str], output_dir: Path) -> str:
    """Render RESULTS.md content from the ACTUAL run metrics."""
    cfg = results["config"]
    conditions = results["conditions"]

    lines: list[str] = []
    lines.append("# nl2dsl experiment results\n")
    lines.append(
        "LoRA vs DoRA vs IcePop-stabilized GRPO on the verifiable NL->regex oracle. "
        "All numbers below come from the real run whose metrics live in "
        "`results/metrics.json`; nothing here is hand-edited.\n"
    )

    lines.append("## Configuration\n")
    lines.append("| key | value |")
    lines.append("| --- | --- |")
    for key in (
        "model_name",
        "seed",
        "n_train",
        "n_eval",
        "rank",
        "alpha",
        "target_modules",
        "rl_steps",
        "group_size",
        "inner_epochs",
        "learning_rate",
        "max_new_tokens",
        "do_sample",
        "top_k",
        "temperature",
        "icepop_alpha",
        "icepop_beta",
        "icepop_kl_coeff",
        "icepop_clip_epsilon",
        "grpo_clip_epsilon",
        "sft_warmup_steps",
    ):
        lines.append(f"| {key} | {cfg[key]} |")
    lines.append("")

    lines.append("## Results\n")
    lines.append(
        "Diagnostics report BOTH the run-mean over RL steps (`_mean`) and the "
        "final-step value (`_final`); each per-step value is the last inner "
        "epoch of that step. `masked_fraction` / `mean_kl` are IcePop-only (the "
        "gate and KL penalty), shown as `-` for the plain-GRPO / SFT rows.\n"
    )
    lines.append(
        "| condition | adapter | objective | oracle_pass_rate | exact_match_rate | "
        "mean_reward | train_reward_mean | masked_fraction_mean | masked_fraction_final | "
        "mean_kl_mean | mean_kl_final | wall_clock_s |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, r in conditions.items():
        is_icepop = bool(r["rl_enabled"]) and r["objective"] == "icepop"
        masked_mean = f"{r['masked_fraction_mean']:.3f}" if is_icepop else "-"
        masked_final = f"{r['masked_fraction_final']:.3f}" if is_icepop else "-"
        mkl_mean = f"{r['mean_kl_mean']:.4f}" if is_icepop else "-"
        mkl_final = f"{r['mean_kl_final']:.4f}" if is_icepop else "-"
        lines.append(
            f"| {name} | {r['adapter']} | {r['objective']} | "
            f"{r['oracle_pass_rate']:.3f} | {r['exact_match_rate']:.3f} | "
            f"{r['mean_reward']:.3f} | {r['train_reward_mean']:.3f} | "
            f"{masked_mean} | {masked_final} | {mkl_mean} | {mkl_final} | "
            f"{r['wall_clock_s']:.1f} |"
        )
    lines.append("")

    if plot_paths:
        lines.append("## Plots\n")
        for path in plot_paths:
            rel = Path(path)
            try:
                rel = rel.relative_to(output_dir.parent)
            except ValueError:
                rel = Path(path)
            lines.append(f"![{rel.name}]({rel.as_posix()})\n")

    lines.append("## Interpretation\n")
    lines.append(_interpretation(results))

    lines.append("\n## Reproduce\n")
    lines.append("```sh")
    lines.append(". .venv/bin/activate")
    lines.append("uv pip install -e '.[ml]'")
    lines.append(
        f"HF_HUB_DISABLE_TELEMETRY=1 python -m nl2dsl.experiment "
        f"--preset full --output-dir results --seed {cfg['seed']}"
    )
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def _interpretation(results: dict[str, Any]) -> str:
    """Build an honest, numbers-grounded interpretation paragraph."""
    conditions = results["conditions"]
    cfg = results["config"]

    def rate(name: str, key: str) -> float | None:
        r = conditions.get(name)
        return None if r is None else float(r[key])

    parts: list[str] = []
    baseline = rate("sft_baseline", "oracle_pass_rate")
    if baseline is not None:
        parts.append(
            f"The SFT-warmed baseline (pre-RL) reaches an oracle pass rate of "
            f"{baseline:.3f} and an exact-match rate of "
            f"{rate('sft_baseline', 'exact_match_rate'):.3f}. The warmup is deliberately "
            f"short so this shared baseline sits BELOW the oracle-pass ceiling, leaving "
            f"headroom for RL to improve; every RL condition starts from this same warmup, "
            f"so any movement is attributable to the RL method."
        )
        # Report explicitly whether each RL condition improved on, matched, or
        # fell below the shared SFT baseline (feature step 4).
        rl_names = [
            name
            for name, r in conditions.items()
            if r["rl_enabled"] and rate(name, "oracle_pass_rate") is not None
        ]
        improved = [n for n in rl_names if rate(n, "oracle_pass_rate") > baseline]  # type: ignore[operator]
        regressed = [n for n in rl_names if rate(n, "oracle_pass_rate") < baseline]  # type: ignore[operator]
        matched = [n for n in rl_names if rate(n, "oracle_pass_rate") == baseline]
        segs: list[str] = []
        if improved:
            segs.append(
                "improved on the baseline: "
                + ", ".join(f"{n}={rate(n, 'oracle_pass_rate'):.3f}" for n in improved)
            )
        if matched:
            segs.append(
                "matched the baseline: "
                + ", ".join(f"{n}={rate(n, 'oracle_pass_rate'):.3f}" for n in matched)
            )
        if regressed:
            segs.append(
                "fell below the baseline: "
                + ", ".join(f"{n}={rate(n, 'oracle_pass_rate'):.3f}" for n in regressed)
            )
        if segs:
            parts.append(
                "Relative to that "
                f"{baseline:.3f} baseline oracle pass rate, the RL conditions "
                + "; ".join(segs)
                + "."
            )

    def compare(a: str, b: str, label: str) -> None:
        ra, rb = rate(a, "oracle_pass_rate"), rate(b, "oracle_pass_rate")
        if ra is None or rb is None:
            return
        if ra > rb:
            verdict = f"{a} > {b}"
        elif rb > ra:
            verdict = f"{b} > {a}"
        else:
            verdict = f"{a} == {b}"
        parts.append(
            f"{label}: oracle pass rate {a}={ra:.3f} vs {b}={rb:.3f} ({verdict}); "
            f"eval mean reward {a}={rate(a, 'mean_reward'):.3f} vs "
            f"{b}={rate(b, 'mean_reward'):.3f}."
        )

    compare("grpo_lora", "grpo_dora", "LoRA vs DoRA under plain GRPO")
    compare("icepop_lora", "icepop_dora", "LoRA vs DoRA under IcePop")
    compare("grpo_lora", "icepop_lora", "GRPO vs IcePop with LoRA")
    compare("grpo_dora", "icepop_dora", "GRPO vs IcePop with DoRA")

    # Pass-vs-exact divergence: a verifiable oracle accepts ANY regex that
    # matches the positives and rejects the negatives, so a high oracle pass
    # rate with a low exact-match rate means RL discovered alternative correct
    # regexes rather than reproducing the reference string.
    for name, r in conditions.items():
        gap = float(r["oracle_pass_rate"]) - float(r["exact_match_rate"])
        if gap >= 0.25:
            parts.append(
                f"{name} shows a large pass-vs-exact gap (oracle pass "
                f"{r['oracle_pass_rate']:.3f} but exact match {r['exact_match_rate']:.3f}): "
                f"the verifiable oracle credits ANY regex that matches the labeled positives "
                f"and rejects the negatives, so this condition mostly found alternative "
                f"correct regexes rather than reproducing the reference string verbatim. "
                f"This is expected behavior for a verifiable reward and is why oracle pass "
                f"rate, not exact match, is the primary metric."
            )

    grpo_counterpart = {"icepop_lora": "grpo_lora", "icepop_dora": "grpo_dora"}
    for name in ("icepop_lora", "icepop_dora"):
        r = conditions.get(name)
        if r is not None and r["rl_enabled"]:
            masked_mean = float(r["masked_fraction_mean"])
            masked_final = float(r["masked_fraction_final"])
            if masked_mean < 0.01 and masked_final < 0.01:
                note = (
                    " The masked fraction is ~0 across the run, meaning the train/inference "
                    "ratio stayed inside the band for essentially every token, so IcePop's "
                    "gate almost never fired and the objective reduced in practice to GRPO "
                    "plus the gamma*KL penalty (the KL magnitude is what actually "
                    "differentiated it from plain GRPO here). A wider drift - larger models, "
                    "more steps, or a higher learning rate - is where the gate would bite "
                    "harder."
                )
            else:
                note = (
                    " The gate demonstrably fired: a non-zero run-mean masked fraction means "
                    "the train/inference ratio left the band for some tokens each step and "
                    "those terms were zeroed out of the clipped surrogate (while the KL "
                    "penalty still applied to every token). This is the IcePop mechanism the "
                    "framework is built to study actually engaging, not just the KL penalty."
                )
                # Honest stability read: the same higher-drift regime that makes
                # the gate fire also removes gradient signal from the
                # largest-moving tokens and adds a KL pull, which can destabilize
                # training relative to the plain-GRPO counterpart at this scale.
                counterpart = grpo_counterpart.get(name)
                cp = conditions.get(counterpart) if counterpart else None
                if cp is not None:
                    delta = float(r["oracle_pass_rate"]) - float(cp["oracle_pass_rate"])
                    if delta <= -0.1:
                        note += (
                            f" Note that {name} underperformed its plain-GRPO counterpart "
                            f"{counterpart} here ({r['oracle_pass_rate']:.3f} vs "
                            f"{cp['oracle_pass_rate']:.3f} oracle pass rate): at this "
                            f"moderate learning_rate/inner_epochs setting the gating that "
                            f"zeroes the highest-drift tokens, together with the KL pull "
                            f"(run-mean KL {float(r['mean_kl_mean']):.3f}), removed enough "
                            f"learning signal to hurt rather than stabilize this run. The "
                            f"gate firing is the point being demonstrated; the sign of the "
                            f"resulting quality delta is noisy at this CPU scale and should "
                            f"not be read as a verdict on IcePop in general."
                        )
            parts.append(
                f"IcePop diagnostics for {name}: run-mean masked fraction "
                f"{masked_mean:.3f} (final-step {masked_final:.3f}), run-mean KL "
                f"{float(r['mean_kl_mean']):.4f} (final-step {float(r['mean_kl_final']):.4f}) - "
                f"masked fraction is the fraction of tokens whose train/inference ratio fell "
                f"outside [{cfg['icepop_alpha']}, {cfg['icepop_beta']}] and were gated out of "
                f"the surrogate gradient, averaged over RL steps.{note}"
            )

    parts.append(
        "Caveats: this is a CPU-scale run on a small model ("
        f"{cfg['model_name']}) with only {cfg['rl_steps']} RL steps, a group size of "
        f"{cfg['group_size']}, and a tiny synthetic corpus ({cfg['n_train']} train / "
        f"{cfg['n_eval']} eval). The absolute numbers are not meant to be "
        "state-of-the-art; the point is a controlled, reproducible, apples-to-apples "
        "comparison of the four method combinations against a shared SFT baseline "
        "through one deterministic oracle. Trends at this scale are noisy and should "
        "be read as directional, not definitive."
    )
    return "\n\n".join(parts)


def write_outputs(config: ExperimentConfig, results: dict[str, Any]) -> dict[str, str]:
    """Write metrics.json, plots, and RESULTS.md; return the written paths.

    Plotting is guarded so a plotting failure never aborts the run: metrics.json
    and RESULTS.md are always produced.
    """
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")

    plot_paths: list[str] = []
    try:
        plot_paths = _plot(results, output_dir / "plots")
    except Exception as exc:  # noqa: BLE001 - plotting must never abort the run
        print(f"[experiment] WARNING: plotting failed ({exc}); continuing", flush=True)

    results_md = _results_markdown(results, plot_paths, output_dir)
    # RESULTS.md sits alongside the output dir (its parent), so `--output-dir
    # results` writes it to the repo root while a throwaway `--output-dir
    # /tmp/...` smoke run keeps it out of the repo.
    results_md_path = output_dir.parent / "RESULTS.md"
    results_md_path.write_text(results_md)

    return {
        "metrics": str(metrics_path),
        "results_md": str(results_md_path),
        "plots": ",".join(plot_paths),
    }


# -- CLI ------------------------------------------------------------------------
def _build_config(args: argparse.Namespace) -> ExperimentConfig:
    """Resolve an :class:`ExperimentConfig` from parsed CLI args."""
    config = smoke_config() if args.preset == "smoke" else full_config()
    overrides: dict[str, Any] = {}
    if args.model:
        overrides["model_name"] = args.model
    if args.steps is not None:
        overrides["rl_steps"] = args.steps
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.output_dir:
        overrides["output_dir"] = args.output_dir
    if args.conditions:
        overrides["conditions"] = tuple(c.strip() for c in args.conditions.split(",") if c.strip())
    return replace(config, **overrides) if overrides else config


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse CLI arguments for the experiment entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m nl2dsl.experiment",
        description="Run the LoRA vs DoRA vs IcePop-GRPO NL->regex experiment.",
    )
    parser.add_argument("--preset", choices=["smoke", "full"], default="full")
    parser.add_argument("--model", default=None, help="override the model name")
    parser.add_argument("--steps", type=int, default=None, help="override RL steps per condition")
    parser.add_argument("--output-dir", default=None, help="where to write metrics/plots")
    parser.add_argument("--seed", type=int, default=None, help="override the corpus/RL seed")
    parser.add_argument(
        "--conditions",
        default=None,
        help="comma-separated subset of: " + ",".join(DEFAULT_CONDITIONS),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: run the experiment and write the artifacts."""
    args = _parse_args(argv)
    config = _build_config(args)
    print(
        f"[experiment] preset={args.preset} model={config.model_name} "
        f"conditions={list(config.conditions)}",
        flush=True,
    )
    results = run_experiment(config)
    paths = write_outputs(config, results)
    print(f"[experiment] wrote {paths['metrics']}, {paths['results_md']}", flush=True)
    if paths["plots"]:
        print(f"[experiment] wrote plots: {paths['plots']}", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via __main__.py / CLI
    raise SystemExit(main())
