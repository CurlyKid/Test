"""ML-gated tests for the real backend, peft adapters, torch objective, trainer.

These require the ``ml`` extra (torch/transformers/peft). The ``importorskip``
guards at module top make the base/CI suite (dev-only) skip the whole module so
it stays green without the heavy stack installed.

Coverage: backend load/generate/logprobs on a tiny model, LoRA/DoRA apply and
state-dict round-trip (only adapter params trainable, base frozen), the
differentiable GRPO/IcePop losses matching the pure-Python reference within
1e-5 (including the k=2 -> -1.2 no-double-apply case and a masked-token case),
a full RL train() step, and eval_step oracle metrics.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

import torch  # noqa: E402

from nl2dsl.adapters.python import make_adapter  # noqa: E402
from nl2dsl.adapters.python.dataset import InMemoryDataset  # noqa: E402
from nl2dsl.adapters.python.grpo_icepop import (  # noqa: E402
    GrpoBaseline,
    IcePopObjective,
)
from nl2dsl.adapters.python.hf_trainer import HfTrainer, TrainRuntime  # noqa: E402
from nl2dsl.adapters.python.model_backend import HfModelBackend  # noqa: E402
from nl2dsl.adapters.python.reward_oracle import VerifiableRewardOracle  # noqa: E402
from nl2dsl.adapters.python.torch_objective import grpo_loss, icepop_loss  # noqa: E402
from nl2dsl.domain.models import (  # noqa: E402
    AdapterConfig,
    AdapterKind,
    DataConfig,
    IcePopConfig,
    ModelConfig,
    Policy,
    PolicyStats,
    Rollout,
    RolloutBatch,
    TrainConfig,
)

MODEL_NAME = "sshleifer/tiny-gpt2"
PROMPT = "Translate the description to a regex.\nDescription: exactly 3 digits\nRegex:"


@pytest.fixture(scope="module")
def backend() -> HfModelBackend:
    """A shared backend instance (tokenizer cache is reused across tests)."""
    return HfModelBackend()


@pytest.fixture(scope="module")
def base_model(backend: HfModelBackend):
    """Load the tiny base model once for the module."""
    return backend.load(ModelConfig(model_name=MODEL_NAME))


def _lora_model(backend: HfModelBackend, kind: AdapterKind, rank: int = 4):
    """Fresh base model wrapped with a LoRA/DoRA adapter for isolation."""
    base = backend.load(ModelConfig(model_name=MODEL_NAME))
    adapter = make_adapter(kind)
    return adapter, adapter.apply(base, AdapterConfig(kind=kind, rank=rank))


def _tensors(rows: list[list[float]]) -> list[torch.Tensor]:
    """List of 1-D float64 tensors, one per rollout (tight numeric match)."""
    return [torch.tensor(row, dtype=torch.float64) for row in rows]


# -- (a) generation ------------------------------------------------------------
def test_generate_returns_strings(backend: HfModelBackend, base_model) -> None:
    texts = backend.generate(base_model, [PROMPT, "hello"], max_new_tokens=6)
    assert len(texts) == 2
    assert all(isinstance(t, str) for t in texts)


def test_generate_with_logprobs_aligned(backend: HfModelBackend, base_model) -> None:
    gens = backend.generate_with_logprobs(base_model, [PROMPT], n_samples=3, max_new_tokens=8)
    assert len(gens) == 3
    for gen in gens:
        assert isinstance(gen.text, str)
        assert len(gen.token_ids) == len(gen.infer_logprobs)
        assert len(gen.token_ids) >= 1
        assert all(math.isfinite(lp) for lp in gen.infer_logprobs)


# -- (b) logprobs --------------------------------------------------------------
def test_logprobs_shapes_and_finite(backend: HfModelBackend, base_model) -> None:
    seq_a = backend.tokenizer(base_model)(PROMPT)["input_ids"]
    seq_b = seq_a + seq_a[:3]
    rows = backend.logprobs(base_model, [seq_a, seq_b], Policy.INFER)
    assert len(rows) == 2
    assert len(rows[0]) == len(seq_a) - 1
    assert len(rows[1]) == len(seq_b) - 1
    assert all(math.isfinite(x) for row in rows for x in row)


# -- (c) adapters --------------------------------------------------------------
@pytest.mark.parametrize("kind", [AdapterKind.LORA, AdapterKind.DORA])
def test_adapter_only_params_trainable(backend: HfModelBackend, kind: AdapterKind) -> None:
    adapter, model = _lora_model(backend, kind)
    trainable = list(adapter.trainable_parameters(model))
    assert trainable, "adapter must expose trainable parameters"
    assert all(p.requires_grad for p in trainable)
    # Base weights (anything that is not a LoRA/DoRA param) stay frozen.
    for name, param in model.named_parameters():
        if "lora_" not in name and "magnitude" not in name:
            assert not param.requires_grad, name


def test_dora_uses_dora_flag(backend: HfModelBackend) -> None:
    adapter, _ = _lora_model(backend, AdapterKind.DORA)
    assert adapter.use_dora is True
    lora_adapter, _ = _lora_model(backend, AdapterKind.LORA)
    assert lora_adapter.use_dora is False


def test_adapter_state_dict_round_trips(backend: HfModelBackend) -> None:
    adapter, model = _lora_model(backend, AdapterKind.LORA)
    state = adapter.state_dict(model)
    assert state, "adapter state_dict must be non-empty"
    # Perturb a trainable param, then restore and confirm the state matches.
    with torch.no_grad():
        next(iter(adapter.trainable_parameters(model))).add_(1.0)
    adapter.load_state_dict(model, state)
    restored = adapter.state_dict(model)
    assert set(restored) == set(state)
    for key in state:
        assert torch.allclose(restored[key], state[key])


# -- (d) torch objective mirrors the float reference ---------------------------
def test_grpo_loss_matches_reference() -> None:
    stats = PolicyStats(
        token_logprobs_train=[[-1.0, -1.0]],
        token_logprobs_infer=[[-1.0, -1.0]],
        token_logprobs_ref=[[-1.0, -1.0]],
        advantages=[[1.0, 1.0]],
    )
    ref = GrpoBaseline().compute(RolloutBatch([Rollout("p", "y")]), stats).loss
    loss, _ = grpo_loss(_tensors([[-1.0, -1.0]]), _tensors([[-1.0, -1.0]]), _tensors([[1.0, 1.0]]))
    assert loss.item() == pytest.approx(ref, abs=1e-5)
    assert loss.item() == pytest.approx(-1.0, abs=1e-5)


def test_icepop_loss_no_double_apply_matches_reference() -> None:
    # k == 2, A == 1, clip 0.2 -> clipped surrogate 1.2, gate keeps it -> -1.2.
    lp = math.log(2.0)
    stats = PolicyStats(
        token_logprobs_train=[[lp]],
        token_logprobs_infer=[[0.0]],
        token_logprobs_ref=[[lp]],
        advantages=[[1.0]],
    )
    ref = (
        IcePopObjective(gamma=0.0, clip_epsilon=0.2)
        .compute(RolloutBatch([Rollout("p", "y")]), stats)
        .loss
    )
    loss, diag = icepop_loss(
        _tensors([[lp]]),
        _tensors([[0.0]]),
        _tensors([[lp]]),
        _tensors([[1.0]]),
        gamma=0.0,
        clip_epsilon=0.2,
    )
    assert loss.item() == pytest.approx(ref, abs=1e-5)
    assert loss.item() == pytest.approx(-1.2, abs=1e-5)
    assert diag["num_masked"] == 0.0


def test_icepop_loss_masked_token_matches_reference() -> None:
    stats = PolicyStats(
        token_logprobs_train=[[-1.0, 0.0]],
        token_logprobs_infer=[[-1.0, -3.0]],
        token_logprobs_ref=[[-1.0, 0.0]],
        advantages=[[1.0, 1.0]],
    )
    ref = IcePopObjective(gamma=0.0).compute(RolloutBatch([Rollout("p", "y")]), stats).loss
    loss, diag = icepop_loss(
        _tensors([[-1.0, 0.0]]),
        _tensors([[-1.0, -3.0]]),
        _tensors([[-1.0, 0.0]]),
        _tensors([[1.0, 1.0]]),
        gamma=0.0,
    )
    assert loss.item() == pytest.approx(ref, abs=1e-5)
    assert diag["num_masked"] == 1.0
    assert diag["masked_fraction"] == pytest.approx(0.5)


def test_icepop_loss_with_kl_matches_reference() -> None:
    stats = PolicyStats(
        token_logprobs_train=[[-1.0, -1.0]],
        token_logprobs_infer=[[-1.0, -1.0]],
        token_logprobs_ref=[[-2.0, -2.0]],
        advantages=[[1.0, 1.0]],
    )
    ref = IcePopObjective(gamma=0.5).compute(RolloutBatch([Rollout("p", "y")]), stats).loss
    loss, _ = icepop_loss(
        _tensors([[-1.0, -1.0]]),
        _tensors([[-1.0, -1.0]]),
        _tensors([[-2.0, -2.0]]),
        _tensors([[1.0, 1.0]]),
        gamma=0.5,
    )
    assert loss.item() == pytest.approx(ref, abs=1e-5)


def test_grpo_loss_is_differentiable_wrt_train_logprobs() -> None:
    train = [torch.tensor([-1.0, -0.5], dtype=torch.float64, requires_grad=True)]
    infer = _tensors([[-1.0, -1.0]])
    adv = _tensors([[1.0, 1.0]])
    loss, _ = grpo_loss(train, infer, adv)
    loss.backward()
    assert train[0].grad is not None
    assert torch.isfinite(train[0].grad).all()


# -- (e) full RL train step ----------------------------------------------------
@pytest.mark.parametrize("icepop", [None, IcePopConfig(kl_coeff=0.05)])
def test_train_step_updates_only_adapter(
    backend: HfModelBackend, tmp_path, icepop: IcePopConfig | None
) -> None:
    adapter, model = _lora_model(backend, AdapterKind.LORA)
    dataset = InMemoryDataset.from_regex_corpus(seed=0, n_train=6, n_eval=4)
    reward = VerifiableRewardOracle(partial_credit=True)
    objective = IcePopObjective.from_config(icepop) if icepop else GrpoBaseline()

    runtime = TrainRuntime(
        inner_epochs=2,
        prompts_per_step=2,
        max_new_tokens=8,
        warmup_steps=1,
        checkpoint_interval=1,
        run_dir=str(tmp_path / "run"),
    )
    config = TrainConfig(
        adapter=AdapterConfig(kind=AdapterKind.LORA, rank=4),
        learning_rate=1e-2,
        steps=2,
        group_size=2,
        icepop=icepop,
        seed=0,
        meta={"runtime": runtime, "data_config": DataConfig(seed=0)},
    )

    base_before = {
        n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad
    }
    adapter_before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    trainer = HfTrainer(backend=backend, adapter=adapter)
    report = trainer.train(model, dataset, objective, reward, config)

    assert report.steps_completed == 2
    for key in (
        "train_reward_mean",
        "final_reward_mean",
        "loss_mean",
        "loss_final",
        "grad_norm_mean",
        "grad_norm_final",
        "masked_fraction_mean",
        "masked_fraction_final",
        "mean_kl_mean",
        "mean_kl_final",
    ):
        assert key in report.metrics
    assert report.metrics["steps"] == 2.0
    assert report.checkpoints, "expected at least one checkpoint"

    base_changed = any(
        not torch.equal(base_before[n], p) for n, p in model.named_parameters() if n in base_before
    )
    adapter_changed = any(
        not torch.equal(adapter_before[n], p)
        for n, p in model.named_parameters()
        if n in adapter_before
    )
    assert not base_changed, "base weights must stay frozen"
    assert adapter_changed, "adapter params must be updated"


# -- (f) eval_step -------------------------------------------------------------
def test_eval_step_returns_oracle_metrics(backend: HfModelBackend) -> None:
    adapter, model = _lora_model(backend, AdapterKind.LORA)
    dataset = InMemoryDataset.from_regex_corpus(seed=1, n_train=4, n_eval=4)
    reward = VerifiableRewardOracle(partial_credit=True)
    config = TrainConfig(
        adapter=AdapterConfig(kind=AdapterKind.LORA),
        seed=1,
        meta={"data_config": DataConfig(seed=1)},
    )
    trainer = HfTrainer(backend=backend, adapter=adapter)
    metrics = trainer.eval_step(model, dataset, reward, config)
    for key in ("oracle_pass_rate", "exact_match", "mean_score"):
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["num_examples"] == 4.0
