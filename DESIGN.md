# nl2dsl Design Document

Status: initial design pass. Real implementations land behind the ports
incrementally in later passes (see section 10). This document is the
authoritative source for requirements, architecture, port and adapter
contracts, the IcePop RL-stabilizer specification, and the Mojo/Julia failover
strategy. It is kept consistent with the package layout that the code features
implement.

## 1. Overview and Goals

nl2dsl is a research framework for fine-tuning a small language model on a
narrow, VERIFIABLE task: natural-language to DSL translation. The target DSL is
deliberately small and checkable, for example regular expressions, a SQL
subset, or a compact configuration grammar. Because a correct output can be
confirmed by an oracle (compile the regex and test it against labeled strings,
execute the SQL against a fixture database and compare result sets, or parse
and validate the config against a schema), the reward signal is objective
rather than a learned or subjective proxy.

The core goal is measurability. When the reward is an oracle-checked pass or
fail signal, we can compare fine-tuning strategies head to head on the same
task and read off real differences:

- LoRA (Low-Rank Adaptation) as a parameter-efficient fine-tuning strategy.
- DoRA (Weight-Decomposed Low-Rank Adaptation) as a swappable alternative.
- IcePop as an RL-stage stabilizer layered on a GRPO-style objective.

Every strategy runs against the same verifiable oracle, the same datasets, and
the same eval harness, so LoRA vs DoRA vs IcePop comparisons reflect the method
and not incidental differences in reward shaping.

Secondary goal: keep the architecture clean enough that new DSL targets, new
PEFT strategies, and new accelerator backends slot in without touching the
domain core.

## 2. Requirements

### 2.1 Functional requirements

- FR1: Support LoRA and DoRA as swappable PEFT/adapter strategies behind a
  single port, selectable by configuration without domain code changes.
- FR2: Provide a verifiable RewardPort: a deterministic oracle that maps a
  candidate DSL string plus a task specification to an objective score (for
  example exact match and/or oracle-pass rate).
- FR3: Support a GRPO-style RL objective and allow IcePop to decorate it as an
  RL-stage stabilizer with per-token masking of the train/inference probability
  ratio, gradient clipping, and a KL penalty.
- FR4: Expose IcePop bounds (alpha, beta), the KL weight (gamma), and the
  clipping range as configuration, with defaults alpha=0.5 and beta=5.0.
- FR5: Provide an evaluation harness that scores NL to DSL outputs through the
  oracle and reports metrics that make LoRA/DoRA/IcePop runs directly
  comparable.
- FR6: Provide a Python reference adapter for every port so the whole pipeline
  runs end to end on the Python path alone.
- FR7: Provide Julia and Mojo accelerator adapters behind their ports, each
  with a mandatory Python fallback and a runtime capability check.

### 2.2 Non-functional requirements

- NFR1: Hexagonal (ports and adapters) architecture. The domain core is pure
  Python and imports no ML framework and no concrete adapter.
- NFR2: The Python reference path always works. Importing the package and
  running the test suite must not require torch, transformers, peft, datasets,
  Julia, or Mojo. Heavy ML dependencies are an optional `ml` extra and are
  imported lazily inside the adapters that need them.
- NFR3: Julia and Mojo are optional accelerators, never load-bearing. If their
  toolchain is absent, or if Mojo's ABI, package, or language surface shifts
  (it is early stable release), the system degrades gracefully to the Python
  path. This invariant is enforced by tests.
- NFR4: Determinism of the oracle. Given the same candidate and task, the
  RewardPort returns the same score, so runs are reproducible and comparable.
- NFR5: Typed and linted. Code is checked with ruff, black, and mypy, and
  tested with pytest, via GitHub Actions CI on the Python reference path.
- NFR6: Configuration over code. Strategy selection (LoRA vs DoRA, GRPO vs
  IcePop-decorated GRPO, Python vs accelerator adapter) is driven by config.

## 3. Architecture (Hexagonal / Ports and Adapters)

The domain core holds the framework-agnostic fine-tuning and evaluation loop
plus the plain data models. It depends only on the port interfaces, never on a
concrete adapter and never on an ML framework. Concrete behavior is supplied by
adapters that are wired in at the edges. Swapping LoRA for DoRA, GRPO for
IcePop-decorated GRPO, or a Python adapter for a Julia/Mojo accelerator is a
wiring decision, not a domain change.

```
                       +-----------------------------+
                       |        Domain core          |
                       |  (pure Python, no framework |
                       |   imports; training/eval    |
                       |   loop + data models)       |
                       +--------------+--------------+
                                      |
                     depends only on port interfaces
                                      |
      +----------------+----------------+----------------+----------------+----------------+
      |                |                |                |                |                |
 AdapterPort      RewardPort     RLObjectivePort    TrainerPort     DatasetPort   ModelBackendPort
      |                |                |                |                |                |
      +----------------+----------------+--------+-------+----------------+----------------+
                                                 |
                              adapters implement the ports
                                                 |
        +----------------------------+-----------+-----------+---------------------------+
        |                            |                       |                           |
   adapters/python              adapters/julia          adapters/mojo
   (always-works                (optional accelerator:  (optional accelerator:
    reference impl of            numerically heavy       hot-path kernels via
    every port)                  eval / optimizer        FFI/GPU)
                                 experiments)
        |                            |                       |
        |                    Python fallback +       Python fallback +
        |                    capability check         capability check
        +----------------------------+-----------------------+
                                      |
                                 capability.py
                        (runtime probe -> available /
                         unavailable -> select adapter
                         or fall back to Python)
```

The six ports are the only contract between the hexagon interior and the
outside world.

- AdapterPort: PEFT/adapter strategy. LoRA and DoRA are swappable
  implementations. Injects and manages the trainable adapter parameters on top
  of a frozen base model.
- RewardPort: the verifiable NL to DSL oracle/checker. Turns a candidate DSL
  string and a task specification into an objective, deterministic score.
- RLObjectivePort: the RL loss. A GRPO baseline, optionally decorated by IcePop
  (per-token ratio masking, clipping, KL penalty) with configurable alpha and
  beta bounds.
- TrainerPort: drives the optimization loop (forward, objective, backward,
  optimizer step, checkpointing).
- DatasetPort: supplies NL to DSL examples and task specifications, batched for
  training and evaluation.
- ModelBackendPort: wraps the underlying model runtime (load, generate,
  log-probabilities under the train and inference policies).

## 4. Port Contracts

The signatures below are pseudocode expressed as Python `Protocol` classes.
They define the intended shape of the interfaces that the port module
implements; concrete types (tensors, config dataclasses) are refined when the
port code lands, but the method names, direction of data flow, and invariants
are fixed here.

### 4.1 AdapterPort

```python
class AdapterPort(Protocol):
    name: str  # e.g. "lora", "dora"

    def apply(self, model: Model, config: AdapterConfig) -> Model:
        """Wrap a frozen base model with trainable adapter parameters."""

    def trainable_parameters(self, model: Model) -> Iterable[Parameter]:
        """Return only the adapter parameters the optimizer should update."""

    def merge(self, model: Model) -> Model:
        """Optionally fold adapter weights back into the base weights."""

    def state_dict(self, model: Model) -> Mapping[str, Any]:
        """Serialize adapter-only state for checkpointing."""
```

Invariants: only adapter parameters are trainable; the base weights stay
frozen. LoRA and DoRA are interchangeable implementations selected by config.

### 4.2 RewardPort

```python
class RewardPort(Protocol):
    def score(self, candidate: str, task: TaskSpec) -> RewardResult:
        """Oracle-check one candidate DSL string; deterministic."""

    def batch_score(
        self, candidates: Sequence[str], tasks: Sequence[TaskSpec]
    ) -> Sequence[RewardResult]:
        """Vectorized convenience over score()."""
```

`RewardResult` carries at least a scalar reward and a boolean `passed`.
Invariants: deterministic (same input, same output), side-effect free, and no
dependence on the model or policy. This is what makes runs comparable.

### 4.3 RLObjectivePort

```python
class RLObjectivePort(Protocol):
    def compute(self, batch: RolloutBatch, stats: PolicyStats) -> ObjectiveOutput:
        """Return the scalar loss plus diagnostics for one update step."""
```

`PolicyStats` exposes per-token train and inference log-probabilities (so the
ratio k can be formed), advantages, and reference-policy log-probabilities (for
the KL term). The GRPO baseline implements this port directly; IcePop is a
decorator that wraps a GRPO instance and applies per-token gating, clipping,
and the KL penalty (see section 5). Invariant: masked tokens contribute no
surrogate gradient. The `gamma * KL` penalty, when enabled, still applies to
every token regardless of the gate, because it constrains the trainable policy
against the reference independently of the surrogate.

### 4.4 TrainerPort

```python
class TrainerPort(Protocol):
    def train(
        self,
        model: Model,
        data: DatasetPort,
        objective: RLObjectivePort,
        reward: RewardPort,
        config: TrainConfig,
    ) -> TrainReport:
        """Run the optimization loop; returns metrics and checkpoints."""
```

Invariant: the trainer orchestrates ports only; it holds no framework-specific
logic that could not be swapped by choosing a different adapter.

### 4.5 DatasetPort

```python
class DatasetPort(Protocol):
    def train_batches(self, config: DataConfig) -> Iterator[Batch]: ...
    def eval_examples(self, config: DataConfig) -> Iterator[Example]: ...
```

`Example` pairs a natural-language prompt with a `TaskSpec` the RewardPort can
check. Invariant: train and eval splits are disjoint and reproducible.

### 4.6 ModelBackendPort

```python
class ModelBackendPort(Protocol):
    def load(self, config: ModelConfig) -> Model: ...
    def generate(self, model: Model, prompts: Sequence[str]) -> Sequence[str]: ...
    def logprobs(
        self, model: Model, sequences: Sequence[Sequence[int]], policy: Policy
    ) -> LogProbs:
        """Per-token log-probabilities under the train or inference policy."""
```

Invariant: `logprobs` can be evaluated under both the train policy and the
inference policy, which is what lets the objective form the per-token ratio k.

## 5. IcePop Specification

IcePop is an RL-stage stabilizer. It originates from the Ring-1T
trillion-parameter Mixture-of-Experts model (Team et al., 21 Oct 2025).
Reference: https://www.emergentmind.com/topics/icepop

Motivation: during RL fine-tuning the policy that generates rollouts (the
inference policy) and the policy being optimized (the train policy) can drift
apart, especially with large or sharded models, which makes the importance
ratio explode or vanish and destabilizes the update. IcePop bounds that
discrepancy at the per-token level.

### 5.1 Token-wise ratio

For rollout `i` and token position `t`, define the train/inference probability
ratio:

```
k_{i,t} = pi_train(y_{i,t} | ...) / pi_infer(y_{i,t} | ...)
```

that is, k = pi_train / pi_infer.

### 5.2 Masking function

IcePop keeps the ratio only when it lies inside a configurable band and zeroes
it otherwise:

```
M(k) = k        if k in [alpha, beta]
M(k) = 0        otherwise
```

Default bounds are alpha=0.5 and beta=5.0 (configurable). This `M(k)` is the
masking primitive as stated in the source material, and it is the reference the
Mojo hot-path kernel is checked against bit-for-bit (`icepop_mask` in the
Python adapter).

The objective (section 5.3), however, does not multiply the surrogate by
`M(k)`. IcePop masking in the paper means keeping or zeroing a token's gradient,
which is an indicator, not a re-weighting. Define the in-band keep/zero gate:

```
G(k) = 1        if k in [alpha, beta]
G(k) = 0        otherwise
```

The objective gates the clipped surrogate with `G(k)` rather than `M(k)`. This
matters because the clipped surrogate `f_clip(r * A)` already contains the ratio
`r`, and `r` is the same quantity as `k` (both are pi_train / pi_infer). Using
`M(k) = k` as the multiplier would therefore apply the ratio twice: inside the
band the term would scale like `k^2 * A` rather than `k * A`, biasing IcePop
relative to the GRPO baseline it is meant to be compared against and undermining
the oracle-verifiable comparison. Gating with `G(k)` keeps the surrogate
untouched inside the band and drops it outside, exactly matching the "keep or
zero the gradient" semantics.

Tokens whose ratio falls outside the band are gated out, so they contribute no
surrogate gradient to the update. This bounds the train/inference discrepancy
that any single token can inject.

### 5.3 Objective

IcePop decorates a GRPO-style objective. Over a dataset D, for each prompt x we
sample a group of G rollouts from the inference policy and average per token:

```
J_IcePop(theta) =
  E_{x~D, {y_i}~pi_infer}[
    (1/G) sum_{i=1}^{G} (1/|y_i|) sum_{t=1}^{|y_i|} {
        G(k_{i,t}, alpha, beta) * f_clip(r_{i,t} * A_hat_{i,t})
        - gamma * D_KL(pi_theta || pi_ref)
    }
  ]
```

where:

- `G(k_{i,t}, alpha, beta)` is the per-token in-band keep/zero gate from section
  5.2 (`1` inside the band, `0` outside). It is deliberately the gate `G`, not
  the mask primitive `M(k) = k`: because `f_clip(r * A)` already carries the
  ratio `r == k`, multiplying by `M(k) = k` would apply the ratio twice. See
  section 5.2 for the full rationale.
- `f_clip` is the GRPO/PPO-style clipping function on the policy-ratio times
  advantage term.
- `r_{i,t}` is the per-token policy ratio and `A_hat_{i,t}` the estimated
  advantage.
- `gamma` weights the KL penalty `D_KL(pi_theta || pi_ref)` against a reference
  policy. The KL term sits outside the gate, so a gated (masked) token still
  contributes its KL penalty; only its surrogate gradient is dropped.

### 5.4 Gradient behavior and trade-off

Masked tokens contribute no surrogate gradient (the `gamma * KL` term still
applies to them), which bounds the train/inference discrepancy and stabilizes
the RL stage. Combined with the clipping term and the KL penalty, this keeps
updates well behaved even when the two policies
diverge. The trade-off is that overly aggressive masking (a band that is too
narrow) suppresses rare-but-informative signal, discarding useful gradient
along with the noise. For that reason the bounds alpha and beta must be
configurable rather than hard-coded, and the defaults (alpha=0.5, beta=5.0) are
a starting point to be tuned per task.

### 5.5 Integration via RLObjectivePort

IcePop is not a separate training path. It decorates the GRPO baseline through
the RLObjectivePort (section 4.3): a GRPO objective implements the port, and
the IcePop decorator wraps it, computing k per token from the train and
inference log-probabilities exposed by `PolicyStats`, gating the clipped
surrogate with `G(k)`, then subtracting the KL penalty. Selecting plain GRPO vs
IcePop-decorated GRPO is a configuration choice, so LoRA/DoRA/IcePop
comparisons stay controlled.

### 5.6 Train / inference / reference realization (implementation note)

The Python reference makes the three policies concrete without a second model
copy, so the ratio `k = pi_train / pi_infer` and the KL reference are genuine:

- INFER (behavior) log-probabilities are captured once at rollout time, from the
  model state that generated the rollout, and detached
  (`ModelBackendPort.generate_with_logprobs`). They are the log-softmax of the
  realized generated tokens (no sampling warpers), so they line up with the
  train log-probs.
- TRAIN log-probabilities are recomputed every inner epoch from the CURRENT
  adapter parameters WITH autograd (`ModelBackendPort.token_logprobs` outside
  `torch.no_grad`). Before the first update train equals infer so `k == 1`;
  after each optimizer step the trained policy drifts, so `k != 1` for the
  tokens whose probability moved, which is exactly what IcePop's band gates.
- REFERENCE log-probabilities come from the base model with the PEFT adapter
  DISABLED (`with model.disable_adapter():`), detached. This is the frozen
  policy the `gamma * KL` penalty pulls the trained policy back toward.

The differentiable objective lives in `adapters/python/torch_objective.py`
(`grpo_loss` / `icepop_loss`) and mirrors the pure-Python reference
(`grpo_icepop.py`) within `1e-5` on the shared toy cases; the gate `G(k)` is
applied as a stop-gradient `0/1` mask computed from the detached ratio, and the
KL term is applied to all tokens (sections 5.2-5.3).

## 6. Adapters

Adapters implement the ports and are grouped by backend language under
`src/nl2dsl/adapters/`.

### 6.1 Python reference adapters (`adapters/python`)

The always-works baseline: a Python/PyTorch plus Hugging Face reference
implementation of every port. LoRA and DoRA AdapterPort implementations
(delegating to peft where appropriate), the oracle-based RewardPort, the GRPO
baseline and IcePop decorator for RLObjectivePort, the TrainerPort loop, a
DatasetPort over the NL to DSL corpora, and a ModelBackendPort over the HF
runtime. Heavy ML dependencies are imported lazily so the core package still
imports without the `ml` extra installed. This path requires no Julia and no
Mojo and is the one exercised by CI.

### 6.2 Julia adapter stub (`adapters/julia`)

Optional accelerator for numerically heavy work: eval scoring at scale and
optimizer experiments. It sits behind its port with a mandatory Python fallback
and a startup capability check. Stub only in this pass; when the Julia
toolchain is absent the port transparently uses the Python implementation.

### 6.3 Mojo adapter stub (`adapters/mojo`)

Optional accelerator for hot-path kernels: adapter matmuls and the per-token
ratio masking in IcePop, via FFI and GPU access, which is where Mojo is
strongest. It sits behind its port with a mandatory Python fallback and a
startup capability check. Stub only in this pass. Because Mojo is early stable
release, this adapter is treated as replaceable (see section 7).

Every Julia and Mojo adapter therefore has a one-to-one Python counterpart
behind the same port, guaranteeing that no capability is available only through
an accelerator.

## 7. Mojo/Julia Failover Strategy

Principle and tested architectural invariant: "Mojo/Julia are optional
accelerators, never load-bearing." No feature is reachable only through an
accelerator; the Python fallback path is always present and is exercised by the
test suite, and the capability-detection logic is unit-tested.

### 7.1 Capability detection

At startup a probe in `src/nl2dsl/capability.py` checks whether each optional
backend is usable. The check answers a simple contract:

```
probe(backend) -> available | unavailable
```

For Julia the probe verifies the runtime and the required package versions are
importable. For Mojo the probe verifies the toolchain is present and that the
ABI/package surface the adapter expects is intact. The probe is defensive: any
error, missing toolchain, or version/ABI mismatch resolves to `unavailable`
rather than propagating.

### 7.2 Adapter selection with fallback

Given the probe result the wiring selects an implementation per port:

```
if probe(backend) == available:
    use the accelerator adapter for that port
else:
    fall back to the Python reference adapter
```

Selection is per port and per backend, so a working Julia install can
accelerate eval while the Mojo path stays on the Python fallback, or vice
versa. The domain core is unaware of which implementation was chosen; it only
sees the port.

### 7.3 Handling Mojo's early-stable churn

Mojo is in early stable release and its packages, ABI, or language surface may
change erratically. The strategy treats Mojo as a substitutable accelerator:
because every Mojo adapter has a mandatory Python fallback and the capability
check downgrades to `unavailable` on any mismatch, a disruptive Mojo change
degrades the system to the Python path instead of breaking it. If Mojo churn
becomes too costly to maintain, the Mojo adapters can be retired without any
change to the domain core or the ports. The same reasoning applies to Julia.

## 8. Evaluation Harness

The evaluation harness lives at `src/nl2dsl/eval/harness.py` (skeleton in this
pass). It closes the loop that makes strategy comparison meaningful:

1. Pull eval examples (NL prompt plus `TaskSpec`) from the DatasetPort.
2. Generate candidate DSL strings via the ModelBackendPort under the model
   being evaluated.
3. Score each candidate through the RewardPort oracle, which is deterministic
   and objective (compile/execute/parse and check against labels).
4. Aggregate metrics that are directly comparable across strategies, primarily
   oracle-pass rate (fraction of candidates the oracle accepts) and exact-match
   rate against reference DSL, plus reward summaries.

Because the reward is oracle-checked rather than a learned proxy, running the
harness on a LoRA model, a DoRA model, and an IcePop-stabilized model on the
same eval split yields an apples-to-apples comparison. The harness is the
single measurement point for all three strategies.

## 9. Repository Layout

The tree below mirrors the actual `src/` layout. Files marked (skeleton) or
(stub) are populated by later features.

```
.
|-- DESIGN.md                         # this document
|-- README.md
|-- pyproject.toml                    # uv + hatchling; [dev] and optional [ml] extras
|-- .python-version
|-- .gitignore
|-- .github/
|   `-- workflows/
|       `-- ci.yml                    # ruff, black, mypy, pytest on the Python path
|-- src/
|   `-- nl2dsl/
|       |-- __init__.py               # package version and docstring
|       |-- capability.py             # runtime probe / fallback selection (skeleton)
|       |-- domain/                   # pure-Python core loop + data models (no framework imports)
|       |-- ports/                    # the six port interfaces
|       |-- eval/
|       |   `-- harness.py            # oracle-based eval harness (skeleton)
|       `-- adapters/
|           |-- python/               # always-works reference impl of every port
|           |-- julia/                # optional Julia accelerator (stub + Python fallback)
|           `-- mojo/                 # optional Mojo accelerator (stub + Python fallback)
`-- tests/                            # pytest suite; runs on the Python path with no ml/Julia/Mojo
```

Note: `capability.py` and `eval/harness.py` are named here as the agreed
locations; their code lands with the port and adapter features.

## 10. Roadmap / Incremental Fill-in

Real implementations arrive behind the ports incrementally so the scaffold
stays green at every step:

1. Scaffold and tooling: buildable package, CI, lint/type/test baseline (done).
2. This design document (this pass).
3. Port interfaces: the six Protocol/ABC contracts from section 4, plus the
   capability-check contract from section 7.
4. Python reference adapters: LoRA and DoRA AdapterPort, oracle RewardPort,
   GRPO baseline and IcePop decorator for RLObjectivePort, TrainerPort,
   DatasetPort, ModelBackendPort, and the eval harness. This is the first end
   to end runnable path.
5. Julia and Mojo accelerator adapters: real kernels behind the existing ports,
   each guarded by the capability check and the Python fallback, with tests
   asserting the "never load-bearing" invariant.
6. Experiments: LoRA vs DoRA vs IcePop runs measured through the eval harness
   on the verifiable oracle (done -- see section 11).

Each step preserves the invariants in section 2: the domain core stays pure,
the Python reference path always works, and Julia/Mojo remain optional
accelerators.

## 11. Experiment Entry Point

The end-to-end experiment lives at `src/nl2dsl/experiment.py` (runnable as
`python -m nl2dsl.experiment` or `python -m nl2dsl`). It is an `ml`-only entry
point: it is NOT imported by the domain core or the ports, so it may import
`torch`/`matplotlib` at module top without violating NFR2 (the core still
imports with only the base install; this is verified by
`tests/test_fallback_invariant.py`). `matplotlib` is part of the `[ml]` extra
and is used only here for headless plotting (`matplotlib.use("Agg")`); plotting
is wrapped so a plotting failure never aborts the run (metrics.json and
RESULTS.md are always produced).

### 11.1 Configuration and presets

`ExperimentConfig` is a frozen dataclass holding every knob (model name, seed,
dataset sizes, adapter rank/alpha/target modules, RL steps, group size `G`,
inner epochs `K`, learning rate, sampling params, IcePop alpha/beta/kl_coeff/clip,
SFT warmup steps, output dir, condition list). Two presets are provided:

- `smoke` -- `sshleifer/tiny-gpt2`, tiny sizes, 1 RL step. For CI/quick verify
  (the ml-gated `tests/test_experiment_smoke.py` runs it).
- `full` -- `gpt2`, learnable sizes, sized to finish the whole matrix in a few
  minutes per condition on CPU.

CLI flags: `--preset {smoke,full}`, `--model`, `--steps`, `--output-dir`,
`--seed`, `--conditions` (comma-separated subset).

### 11.2 Conditions

All conditions are driven from the SAME seed and dataset and share a common SFT
warmup, so measured differences reflect the METHOD (adapter kind and objective),
not the data or the init schedule:

1. `sft_baseline` -- evaluate the SFT-warmed model before RL (`rl_steps=0`); the
   pre-RL reference point.
2. `grpo_lora` -- plain GRPO + LoRA.
3. `grpo_dora` -- plain GRPO + DoRA.
4. `icepop_lora` -- IcePop-decorated GRPO + LoRA.
5. `icepop_dora` -- IcePop-decorated GRPO + DoRA.

Each RL condition builds model+adapter, runs the shared SFT warmup, runs RL via
the `HfTrainer` (TrainerPort), then evaluates on the held-out eval split through
the `EvalHarness`/oracle (section 8).

### 11.3 Reward: partial credit for RL, strict verdict for pass rate

The `VerifiableRewardOracle` (section 4.2) supports an opt-in `partial_credit`
mode used for the dense RL reward: the regex checker returns a graded fractional
score equal to the proportion of labeled examples handled correctly (positives
matched plus negatives rejected), giving a smoother learning signal. Partial
credit does NOT relax the verdict: `passed` still requires every positive
matched and every negative rejected, so the reported `oracle_pass_rate` stays a
strict pass/fail rate even when the same graded oracle supplies `mean_reward`.

### 11.4 Train / infer / reference policy mechanism

The experiment relies on the mechanism documented in section 5.6: INFER
(behavior) log-probs are captured once at rollout time and detached; TRAIN
log-probs are recomputed each inner epoch with autograd from the current adapter
params so the ratio `k = pi_train / pi_infer` drifts from 1 as the policy moves;
REFERENCE log-probs come from the base model with the PEFT adapter disabled and
back the `gamma * KL` penalty. The differentiable `grpo_loss`/`icepop_loss`
(`adapters/python/torch_objective.py`) mirror the pure-Python reference and gate
the surrogate with `G(k)` (a stop-gradient 0/1 mask), never `M(k) = k`.

### 11.5 Outputs

The run writes a machine-readable `results/metrics.json` (config plus per-
condition `oracle_pass_rate`, `exact_match_rate`, `mean_reward`,
`train_reward_mean`, `masked_fraction`/`mean_kl` for IcePop, and
`wall_clock_s`), headless bar-chart PNGs under `results/plots/`, and a
human-readable `RESULTS.md` at the repo root with the exact config, the results
table, referenced plots, an honest interpretation, and a reproduce command.
Model checkpoints (`results/checkpoints/`, `runs/`, `*.pt`, `*.ckpt`) are
gitignored; `RESULTS.md`, `results/metrics.json`, and `results/plots/*.png` are
committed.
