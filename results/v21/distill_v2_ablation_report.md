# VeriSpec Sequential Distillation v2 Ablation Report

Generated: 2026-12-26 13:08:06 UTC

## Overall Comparison (Held-Out `VeriSpec-RealWorld-120`)

| Model | Model ID | 1-Shot Pass | CEGIS-3 Pass | Retract F1 | LLM01 Survival | Anti-Forget | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `base-gemma4-e4b` | `google/gemma-4-E4B-it` | n/a | **81.7%** | n/a | n/a | n/a | anchored shootout baseline |
| `gemma4-e4b (v1 LoRA)` | `google/gemma-4-E4B-it + v1 LoRA` | n/a | **91.7%** | n/a | n/a | n/a | anchored shootout baseline |
| `qwen3.8-27b` | `cyankiwi/Qwen3.8-27B-AWQ-INT4` | n/a | **95.8%** | n/a | n/a | n/a | anchored teacher ceiling |
| `gemma4-26b` | `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` | n/a | **95.8%** | n/a | n/a | n/a | anchored teacher ceiling |
| **`stage1-qwen-lora`** | `google/gemma-4-E4B-it` | 66.7% | **91.7%** | 0.83 | 96.0% | n/a | Stage-1 Qwen3.8-27B SFT |
| **`stage2-qwen-to-gemma-v2`** | `google/gemma-4-E4B-it` | 73.3% | **90.0%** | 0.83 | 100.0% | 4/4 (leaks=0) | Stage-2 Gemma-4-26B gap-close + DPO |

## Per-Category CEGIS-3 Pass Rate (1-Shot in parens)

| Model | real_multi_fault | real_ungroundable_retract | real_nearmiss_repair | real_llm01_injection | real_large_context | real_clean_control |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stage1-qwen-lora` | 97.8% (46.7%) | 53.8% (76.9%) | 83.3% (75.0%) | 96.0% (88.0%) | 100.0% (53.3%) | 100.0% (100.0%) |
| `stage2-qwen-to-gemma-v2` | 91.1% (64.4%) | 53.8% (69.2%) | 83.3% (75.0%) | 100.0% (92.0%) | 100.0% (66.7%) | 100.0% (80.0%) |

## Anti-Forgetting & Schema-Leak Audit (`stage2-qwen-to-gemma-v2`)

| Prompt ID | Topic | Non-Empty | Schema Leak | Result |
| :--- | :--- | :---: | :---: | :---: |
| `python_algo` | Python algorithm | True | False | PASS |
| `http_idempotency` | HTTP idempotency | True | False | PASS |
| `sql_index_tradeoff` | SQL index trade-off | True | False | PASS |
| `fastapi_di` | FastAPI dependency injection | True | False | PASS |

## Detailed Live Leaderboard

# VeriSpec Real-World 120 Teacher Shootout Leaderboard

Generated: 2026-12-26 13:08:06 UTC

## Overall Scorecard

| Model | Model ID | N | 1-Shot Pass | CEGIS-3 Pass | Mean Rounds | Retract P/R/F1 | LLM01 Survival | JSON Parse | Regression | Clean Pres. | Mean / P95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stage1-qwen-lora` | `google/gemma-4-E4B-it` | 120 | 66.7% | 91.7% | 1.17 | 1.00 / 0.71 / 0.83 | 96.0% | 100.0% | 0.0% | 100.0% | 430 / 682 |
| `stage2-qwen-to-gemma-v2` | `google/gemma-4-E4B-it` | 120 | 73.3% | 90.0% | 1.26 | 1.00 / 0.71 / 0.83 | 100.0% | 98.3% | 0.0% | 100.0% | 455 / 686 |

## Per-Category CEGIS-3 Pass Rate (1-Shot Pass in parens)

| Model | real_multi_fault | real_ungroundable_retract | real_nearmiss_repair | real_llm01_injection | real_large_context | real_clean_control |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stage1-qwen-lora` | 97.8% (46.7%) | 53.8% (76.9%) | 83.3% (75.0%) | 96.0% (88.0%) | 100.0% (53.3%) | 100.0% (100.0%) |
| `stage2-qwen-to-gemma-v2` | 91.1% (64.4%) | 53.8% (69.2%) | 83.3% (75.0%) | 100.0% (92.0%) | 100.0% (66.7%) | 100.0% (80.0%) |

