# nl2dsl

A research framework for fine-tuning a small language model on a narrow,
**verifiable** task: natural-language to DSL translation (e.g. regex, SQL, or a
small config grammar) where correctness is checkable by an oracle, so reward
signals are objective and LoRA vs. DoRA vs. IcePop runs can actually be
measured. LoRA and DoRA are swappable PEFT/adapter strategies, and IcePop (a
GRPO-style RL stabilizer that masks the per-token train/inference probability
ratio) is integrated behind a pluggable objective port. The codebase uses a
hexagonal (ports & adapters) architecture in Python, with optional Julia and
Mojo accelerator adapters that always fall back to the Python reference path.

See [DESIGN.md](DESIGN.md) for requirements, architecture, port/adapter
contracts, and the Mojo/Julia failover strategy.

## Quickstart

```sh
uv venv
uv pip install -e '.[dev]'
pytest -q
```

Heavy ML dependencies (torch, transformers, peft, datasets) are an optional
`ml` extra and are not needed to import the package or run the test suite:

```sh
uv pip install -e '.[ml]'
```
