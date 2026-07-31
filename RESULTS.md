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
| inner_epochs | 2 |
| learning_rate | 0.0002 |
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

| condition | adapter | objective | oracle_pass_rate | exact_match_rate | mean_reward | train_reward_mean | masked_fraction | mean_kl | wall_clock_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| grpo_dora | dora | grpo | 0.958 | 0.958 | 0.993 | 0.667 | - | - | 159.5 |
| grpo_lora | lora | grpo | 0.750 | 0.750 | 0.958 | 0.663 | - | - | 114.7 |
| icepop_dora | dora | icepop | 0.917 | 0.708 | 0.951 | 0.683 | 0.000 | 1.9156 | 160.4 |
| icepop_lora | lora | icepop | 0.917 | 0.083 | 0.986 | 0.628 | 0.000 | 1.8672 | 118.4 |
| sft_baseline | lora | sft | 0.458 | 0.458 | 0.792 | 0.000 | - | - | 12.6 |

## Plots

![oracle_pass_exact_match.png](results/plots/oracle_pass_exact_match.png)

![mean_reward.png](results/plots/mean_reward.png)

## Interpretation

The SFT-warmed baseline (pre-RL) reaches an oracle pass rate of 0.458 and an exact-match rate of 0.458. Every RL condition starts from this same warmup, so any movement is attributable to the RL method.

LoRA vs DoRA under plain GRPO: oracle pass rate grpo_lora=0.750 vs grpo_dora=0.958 (grpo_dora > grpo_lora); eval mean reward grpo_lora=0.958 vs grpo_dora=0.993.

LoRA vs DoRA under IcePop: oracle pass rate icepop_lora=0.917 vs icepop_dora=0.917 (icepop_lora == icepop_dora); eval mean reward icepop_lora=0.986 vs icepop_dora=0.951.

GRPO vs IcePop with LoRA: oracle pass rate grpo_lora=0.750 vs icepop_lora=0.917 (icepop_lora > grpo_lora); eval mean reward grpo_lora=0.958 vs icepop_lora=0.986.

GRPO vs IcePop with DoRA: oracle pass rate grpo_dora=0.958 vs icepop_dora=0.917 (grpo_dora > icepop_dora); eval mean reward grpo_dora=0.993 vs icepop_dora=0.951.

icepop_lora shows a large pass-vs-exact gap (oracle pass 0.917 but exact match 0.083): the verifiable oracle credits ANY regex that matches the labeled positives and rejects the negatives, so this condition mostly found alternative correct regexes rather than reproducing the reference string verbatim. This is expected behavior for a verifiable reward and is why oracle pass rate, not exact match, is the primary metric.

IcePop diagnostics for icepop_lora: mean masked fraction 0.000, mean KL 1.8672 - the fraction of tokens whose train/inference ratio fell outside [0.5, 5.0] and were gated out of the surrogate gradient. At this scale the masked fraction is ~0, meaning the train/inference ratio stayed inside the band for essentially every token, so IcePop's gate almost never fired and the objective reduced in practice to GRPO plus the gamma*KL penalty (the KL magnitude above is what actually differentiated it from plain GRPO here). A wider drift - larger models, more steps, or a higher learning rate - is where the gate would start to bite.

IcePop diagnostics for icepop_dora: mean masked fraction 0.000, mean KL 1.9156 - the fraction of tokens whose train/inference ratio fell outside [0.5, 5.0] and were gated out of the surrogate gradient. At this scale the masked fraction is ~0, meaning the train/inference ratio stayed inside the band for essentially every token, so IcePop's gate almost never fired and the objective reduced in practice to GRPO plus the gamma*KL penalty (the KL magnitude above is what actually differentiated it from plain GRPO here). A wider drift - larger models, more steps, or a higher learning rate - is where the gate would start to bite.

Caveats: this is a CPU-scale run on a small model (gpt2) with only 18 RL steps, a group size of 6, and a tiny synthetic corpus (64 train / 24 eval). The absolute numbers are not meant to be state-of-the-art; the point is a controlled, reproducible, apples-to-apples comparison of the four method combinations against a shared SFT baseline through one deterministic oracle. Trends at this scale are noisy and should be read as directional, not definitive.

## Reproduce

```sh
. .venv/bin/activate
uv pip install -e '.[ml]'
HF_HUB_DISABLE_TELEMETRY=1 python -m nl2dsl.experiment --preset full --output-dir results --seed 0
```
