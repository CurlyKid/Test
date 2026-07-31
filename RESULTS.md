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
| rl_steps | 24 |
| group_size | 6 |
| inner_epochs | 6 |
| learning_rate | 0.0005 |
| max_new_tokens | 16 |
| do_sample | True |
| top_k | 50 |
| temperature | 1.0 |
| icepop_alpha | 0.5 |
| icepop_beta | 5.0 |
| icepop_kl_coeff | 0.05 |
| icepop_clip_epsilon | 0.2 |
| grpo_clip_epsilon | 0.2 |
| sft_warmup_steps | 20 |

## Results

Diagnostics report BOTH the run-mean over RL steps (`_mean`) and the final-step value (`_final`); each per-step value is the last inner epoch of that step. `masked_fraction` / `mean_kl` are IcePop-only (the gate and KL penalty), shown as `-` for the plain-GRPO / SFT rows.

| condition | adapter | objective | oracle_pass_rate | exact_match_rate | mean_reward | train_reward_mean | masked_fraction_mean | masked_fraction_final | mean_kl_mean | mean_kl_final | wall_clock_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| grpo_dora | dora | grpo | 1.000 | 0.000 | 1.000 | 0.774 | - | - | - | - | 358.2 |
| grpo_lora | lora | grpo | 1.000 | 1.000 | 1.000 | 0.781 | - | - | - | - | 262.0 |
| icepop_dora | dora | icepop | 0.792 | 0.792 | 0.965 | 0.666 | 0.106 | 0.083 | 2.2829 | 2.3225 | 392.2 |
| icepop_lora | lora | icepop | 0.875 | 0.875 | 0.979 | 0.598 | 0.094 | 0.076 | 1.8710 | 1.8170 | 299.2 |
| sft_baseline | lora | sft | 0.625 | 0.583 | 0.625 | 0.000 | - | - | - | - | 10.3 |

## Plots

![oracle_pass_exact_match.png](results/plots/oracle_pass_exact_match.png)

![mean_reward.png](results/plots/mean_reward.png)

## Interpretation

The SFT-warmed baseline (pre-RL) reaches an oracle pass rate of 0.625 and an exact-match rate of 0.583. The warmup is deliberately short so this shared baseline sits BELOW the oracle-pass ceiling, leaving headroom for RL to improve; every RL condition starts from this same warmup, so any movement is attributable to the RL method.

Relative to that 0.625 baseline oracle pass rate, the RL conditions improved on the baseline: grpo_dora=1.000, grpo_lora=1.000, icepop_dora=0.792, icepop_lora=0.875.

LoRA vs DoRA under plain GRPO: oracle pass rate grpo_lora=1.000 vs grpo_dora=1.000 (grpo_lora == grpo_dora); eval mean reward grpo_lora=1.000 vs grpo_dora=1.000.

LoRA vs DoRA under IcePop: oracle pass rate icepop_lora=0.875 vs icepop_dora=0.792 (icepop_lora > icepop_dora); eval mean reward icepop_lora=0.979 vs icepop_dora=0.965.

GRPO vs IcePop with LoRA: oracle pass rate grpo_lora=1.000 vs icepop_lora=0.875 (grpo_lora > icepop_lora); eval mean reward grpo_lora=1.000 vs icepop_lora=0.979.

GRPO vs IcePop with DoRA: oracle pass rate grpo_dora=1.000 vs icepop_dora=0.792 (grpo_dora > icepop_dora); eval mean reward grpo_dora=1.000 vs icepop_dora=0.965.

grpo_dora shows a large pass-vs-exact gap (oracle pass 1.000 but exact match 0.000): the verifiable oracle credits ANY regex that matches the labeled positives and rejects the negatives, so this condition mostly found alternative correct regexes rather than reproducing the reference string verbatim. This is expected behavior for a verifiable reward and is why oracle pass rate, not exact match, is the primary metric.

IcePop diagnostics for icepop_lora: run-mean masked fraction 0.094 (final-step 0.076), run-mean KL 1.8710 (final-step 1.8170) - masked fraction is the fraction of tokens whose train/inference ratio fell outside [0.5, 5.0] and were gated out of the surrogate gradient, averaged over RL steps. The gate demonstrably fired: a non-zero run-mean masked fraction means the train/inference ratio left the band for some tokens each step and those terms were zeroed out of the clipped surrogate (while the KL penalty still applied to every token). This is the IcePop mechanism the framework is built to study actually engaging, not just the KL penalty. Note that icepop_lora underperformed its plain-GRPO counterpart grpo_lora here (0.875 vs 1.000 oracle pass rate): at this moderate learning_rate/inner_epochs setting the gating that zeroes the highest-drift tokens, together with the KL pull (run-mean KL 1.871), removed enough learning signal to hurt rather than stabilize this run. The gate firing is the point being demonstrated; the sign of the resulting quality delta is noisy at this CPU scale and should not be read as a verdict on IcePop in general.

IcePop diagnostics for icepop_dora: run-mean masked fraction 0.106 (final-step 0.083), run-mean KL 2.2829 (final-step 2.3225) - masked fraction is the fraction of tokens whose train/inference ratio fell outside [0.5, 5.0] and were gated out of the surrogate gradient, averaged over RL steps. The gate demonstrably fired: a non-zero run-mean masked fraction means the train/inference ratio left the band for some tokens each step and those terms were zeroed out of the clipped surrogate (while the KL penalty still applied to every token). This is the IcePop mechanism the framework is built to study actually engaging, not just the KL penalty. Note that icepop_dora underperformed its plain-GRPO counterpart grpo_dora here (0.792 vs 1.000 oracle pass rate): at this moderate learning_rate/inner_epochs setting the gating that zeroes the highest-drift tokens, together with the KL pull (run-mean KL 2.283), removed enough learning signal to hurt rather than stabilize this run. The gate firing is the point being demonstrated; the sign of the resulting quality delta is noisy at this CPU scale and should not be read as a verdict on IcePop in general.

Caveats: this is a CPU-scale run on a small model (gpt2) with only 24 RL steps, a group size of 6, and a tiny synthetic corpus (64 train / 24 eval). The absolute numbers are not meant to be state-of-the-art; the point is a controlled, reproducible, apples-to-apples comparison of the four method combinations against a shared SFT baseline through one deterministic oracle. Trends at this scale are noisy and should be read as directional, not definitive.

## Reproduce

```sh
. .venv/bin/activate
uv pip install -e '.[ml]'
HF_HUB_DISABLE_TELEMETRY=1 python -m nl2dsl.experiment --preset full --output-dir results --seed 0
```
