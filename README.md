# Prompting Strategies for Multi-Step Math Reasoning + Cross-Format Cascade

Course project for **AD470 Generative AI & Large Language Models**, IIITDM Kurnool (2026).

**Team:** Yashraj Singh (123CS0076) · Prashant Singh (123CS0070) · Shubham Kumar (123AD0016)

We re-implement seven inference-time prompting baselines for arithmetic word problems on one open model (Qwen2.5-1.5B-Instruct), using identical answer parsing for all of them. We also propose the **Cross-Format Cascade**, which is more accurate than ten-sample Self-Consistency while generating 42–54% fewer tokens.

## Baselines
| Key | Method | Reference |
|---|---|---|
| `standard` | Standard 8-shot prompting | Brown et al., NeurIPS 2020 |
| `cot` | Few-shot Chain-of-Thought | Wei et al., NeurIPS 2022 |
| `zs_cot` | Zero-shot-CoT | Kojima et al., NeurIPS 2022 |
| `plan_solve` | Plan-and-Solve (PS+) | Wang et al., ACL 2023 |
| `least_to_most` | Least-to-Most | Zhou et al., ICLR 2023 |
| `pot`, `pot_strict` | Program-of-Thoughts (last-variable rule / strict `ans`) | Chen et al., TMLR 2023 |
| `self_consistency` | Self-Consistency over CoT, N = 10 | Wang et al., ICLR 2023 |

## Our method: Cross-Format Cascade (`cascade`)
1. **Self-repairing PoT** (`pot_repair`): if a program still gives no answer (crash, timeout, no number), it is sent back to the model once together with its error message.
2. **Three-format agreement gate:** CoT (text), repaired PoT (code) and PS+ (plan) each give one answer; if at least 2 of the 3 agree, that answer is accepted with no sampling.
3. **Seeded early-stopping vote:** for the remaining questions, the vote starts from the three answers, and CoT samples are added 2 at a time until one answer leads by 2 votes (at most 10 samples).

Ablations: `cfag` (CoT–PoT gate + full vote), `gate3_full` (3-format gate + full vote), `cascade_norepair`.

## Results
Qwen2.5-1.5B-Instruct, fp16, Hugging Face transformers on a Colab T4. GSM8K: 200 test questions (seed 0). SVAMP: the 300-question test split.

| Method | GSM8K acc | tokens/q | SVAMP acc | tokens/q |
|---|---|---|---|---|
| Standard (8-shot) | 9.0 | 8 | 54.7 | 8 |
| Few-shot CoT | 66.5 | 174 | 80.7 | 97 |
| Zero-shot-CoT | 62.0 | 137 | 73.3 | 98 |
| Plan-and-Solve (PS+) | 65.5 | 295 | 77.7 | 207 |
| Least-to-Most | 52.0 | 135 | 66.3 | 74 |
| PoT (strict `ans`) | 12.5 | 79 | 37.3 | 42 |
| PoT (last variable) | 56.5 | 79 | 79.0 | 42 |
| PoT + self-repair (ours) | 57.5 | 82 | 79.3 | 43 |
| Self-Consistency (N = 10) | 74.0 | 1760 | 86.3 | 1036 |
| **Cross-Format Cascade (ours)** | **79.0** | **1018** | **87.3** | **474** |

On GSM8K the cascade is right on 13 questions where Self-Consistency is wrong, and wrong on 3 where it is right (exact McNemar p = 0.021). On SVAMP the accuracy difference is not significant (p = 0.51), but the cascade uses 54% fewer tokens.

| Ablation | GSM8K | SVAMP |
|---|---|---|
| CFAG: CoT–PoT gate + full vote | 74.5 / 1183 | 86.7 / 537 |
| + third format (PS+) | 76.5 / 1169 | 87.3 / 557 |
| + early-stopping vote seeded with the 3 answers = cascade | 79.0 / 1018 | 87.3 / 474 |
| cascade without PoT repair | 79.0 / 1030 | 87.3 / 474 |

`results/` contains `results.csv`, every per-question output (`predictions/*.jsonl`), the analysis tables (`analysis_*.csv`, `cascade_sweep.csv`) and `fig_results.png`.

## Run it
1. Open `genai_reasoning_v2.ipynb` in Google Colab.
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → **Run all**. It takes about 2 hours.

Results are saved to `MyDrive/genai_reasoning_v2/` after each method, so a disconnected run resumes where it stopped. The cascade and its ablations are computed from the saved outputs and need no GPU.
