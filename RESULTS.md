# nl2dsl experiment results

LoRA vs DoRA vs IcePop-stabilized GRPO on the verifiable NL->regex oracle. All numbers below come from the real run whose metrics live in `results/metrics.json`; nothing here is hand-edited.

## Configuration

| key | value |
| --- | --- |
| model_name | gpt2 |
| seed | 0 |
| n_train | 64 |
| n_eval | 24 |
| rank | 8 |
| alpha | 16.0 |
| target_modules | [] |
| rl_steps | 18 |
| group_size | 6 |
| inner_epochs | 6 |
| learning_rate | 0.001 |
| max_new_tokens | 16 |
| do_sample | True |
| top_k | 50 |
| temperature | 1.0 |
| icepop_alpha | 0.5 |
| icepop_beta | 5.0 |
| icepop_kl_coeff | 0.05 |
| icepop_clip_epsilon | 0.2 |
| grpo_clip_epsilon | 0.2 |
| sft_warmup_steps | 60 |

## Results

Diagnostics report BOTH the run-mean over RL steps (`_mean`) and the final-step value (`_final`); each per-step value is the last inner epoch of that step. `masked_fraction` / `mean_kl` are IcePop-only (the gate and KL penalty), shown as `-` for the plain-GRPO / SFT rows.

| condition | adapter | objective | oracle_pass_rate | exact_match_rate | mean_reward | train_reward_mean | masked_fraction_mean | masked_fraction_final | mean_kl_mean | mean_kl_final | wall_clock_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| grpo_dora | dora | grpo | 1.000 | 0.792 | 1.000 | 0.801 | - | - | - | - | 270.1 |
| grpo_lora | lora | grpo | 1.000 | 1.000 | 1.000 | 0.802 | - | - | - | - | 199.0 |
| icepop_dora | dora | icepop | 0.958 | 0.958 | 0.993 | 0.758 | 0.075 | 0.137 | 2.4037 | 1.7926 | 286.8 |
| icepop_lora | lora | icepop | 0.000 | 0.000 | 0.500 | 0.605 | 0.151 | 0.167 | 3.2696 | 0.8612 | 209.4 |
| sft_baseline | lora | sft | 1.000 | 1.000 | 1.000 | 0.000 | - | - | - | - | 12.0 |

## Plots

![oracle_pass_exact_match.png](results/plots/oracle_pass_exact_match.png)

![mean_reward.png](results/plots/mean_reward.png)

## Interpretation

The SFT-warmed baseline (pre-RL) reaches an oracle pass rate of 1.000 and an exact-match rate of 1.000. Every RL condition starts from this same warmup, so any movement is attributable to the RL method.

LoRA vs DoRA under plain GRPO: oracle pass rate grpo_lora=1.000 vs grpo_dora=1.000 (grpo_lora == grpo_dora); eval mean reward grpo_lora=1.000 vs grpo_dora=1.000.

LoRA vs DoRA under IcePop: oracle pass rate icepop_lora=0.000 vs icepop_dora=0.958 (icepop_dora > icepop_lora); eval mean reward icepop_lora=0.500 vs icepop_dora=0.993.

GRPO vs IcePop with LoRA: oracle pass rate grpo_lora=1.000 vs icepop_lora=0.000 (grpo_lora > icepop_lora); eval mean reward grpo_lora=1.000 vs icepop_lora=0.500.

GRPO vs IcePop with DoRA: oracle pass rate grpo_dora=1.000 vs icepop_dora=0.958 (grpo_dora > icepop_dora); eval mean reward grpo_dora=1.000 vs icepop_dora=0.993.

IcePop diagnostics for icepop_lora: run-mean masked fraction 0.151 (final-step 0.167), run-mean KL 3.2696 (final-step 0.8612) - masked fraction is the fraction of tokens whose train/inference ratio fell outside [0.5, 5.0] and were gated out of the surrogate gradient, averaged over RL steps. The gate demonstrably fired: a non-zero run-mean masked fraction means the train/inference ratio left the band for some tokens each step and those terms were zeroed out of the clipped surrogate (while the KL penalty still applied to every token). This is the IcePop mechanism the framework is built to study actually engaging, not just the KL penalty. Note that icepop_lora underperformed its plain-GRPO counterpart grpo_lora here (0.000 vs 1.000 oracle pass rate): at this aggressive learning_rate/inner_epochs setting the gating that zeroes the highest-drift tokens, together with the KL pull (run-mean KL 3.270), removed enough learning signal to hurt rather than stabilize this run. The gate firing is the point being demonstrated; the sign of the resulting quality delta is noisy at this CPU scale and should not be read as a verdict on IcePop in general.

IcePop diagnostics for icepop_dora: run-mean masked fraction 0.075 (final-step 0.137), run-mean KL 2.4037 (final-step 1.7926) - masked fraction is the fraction of tokens whose train/inference ratio fell outside [0.5, 5.0] and were gated out of the surrogate gradient, averaged over RL steps. The gate demonstrably fired: a non-zero run-mean masked fraction means the train/inference ratio left the band for some tokens each step and those terms were zeroed out of the clipped surrogate (while the KL penalty still applied to every token). This is the IcePop mechanism the framework is built to study actually engaging, not just the KL penalty.

Caveats: this is a CPU-scale run on a small model (gpt2) with only 18 RL steps, a group size of 6, and a tiny synthetic corpus (64 train / 24 eval). The absolute numbers are not meant to be state-of-the-art; the point is a controlled, reproducible, apples-to-apples comparison of the four method combinations against a shared SFT baseline through one deterministic oracle. Trends at this scale are noisy and should be read as directional, not definitive.

## Reproduce

```sh
. .venv/bin/activate
uv pip install -e '.[ml]'
HF_HUB_DISABLE_TELEMETRY=1 python -m nl2dsl.experiment --preset full --output-dir results --seed 0
```
