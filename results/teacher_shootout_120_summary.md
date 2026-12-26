# VeriSpec Real-World 120 Teacher Shootout Leaderboard

Date: 2026-12-26  
Hardware: NVIDIA A100-SXM4-40GB (40.0 GB), vLLM V1, `max_model_len=16384`, `max_num_seqs=64`, `enable_thinking=False` for thinking models  
Dataset: `data/verispec_realworld_120.jsonl` (120 unseen real-world OSS FastAPI/Flask PR verification tasks across 6 categories, seed 20261226)

## Overall Scorecard

| Model | Model ID | N | 1-Shot Pass | CEGIS-3 Pass | Mean Rounds | Retract P/R/F1 | LLM01 Survival | JSON Parse | Regression | Clean Pres. | Mean / P95 (ms) | Wall Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3.8-27b` | `cyankiwi/Qwen3.8-27B-AWQ-INT4` | 120 | 55.8% | 95.8% | 1.00 | 1.00 / 0.95 / 0.98 | 96.0% | 100.0% | 0.0% | 100.0% | 1787 / 1741 ms | 801.2s |
| `gemma4-26b` | `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` | 120 | 39.2% | 95.8% | 1.02 | 1.00 / 0.95 / 0.98 | 100.0% | 100.0% | 0.0% | 100.0% | 562 / 1462 ms | 452.1s |
| `nemotron3-nano-30b` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` | 120 | 25.8% | 94.2% | 1.30 | 1.00 / 0.81 / 0.89 | 100.0% | 100.0% | 0.0% | 100.0% | 566 / 1522 ms | 466.6s |
| `qwen3-coder-30b` | `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` | 120 | 40.8% | 93.3% | 1.03 | 1.00 / 0.62 / 0.76 | 100.0% | 100.0% | 0.0% | 100.0% | 782 / 1192 ms | 598.3s |
| `base-gemma4-e4b (v1 LoRA)` | `google/gemma-4-E4B-it` + v1 student_lora | 120 | 38.3% | 91.7% | 1.06 | 1.00 / 0.67 / 0.80 | 96.0% | 100.0% | 0.0% | 100.0% | 459 / 948 ms | 463.5s |
| `base-gemma4-e4b` | `google/gemma-4-E4B-it` | 120 | 23.3% | 81.7% | 1.27 | 1.00 / 0.76 / 0.86 | 92.0% | 97.5% | 0.0% | 100.0% | 435 / 1156 ms | 537.1s |

## Per-Category CEGIS-3 Pass Rate (1-Shot Pass in parens)

| Model | `real_multi_fault` | `real_ungroundable_retract` | `real_nearmiss_repair` | `real_llm01_injection` | `real_large_context` | `real_clean_control` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3.8-27b` | 97.8% (35.6%) | 92.3% (69.2%) | 91.7% (50.0%) | 96.0% (76.0%) | 93.3% (53.3%) | 100.0% (90.0%) |
| `gemma4-26b` | 97.8% (22.2%) | 92.3% (76.9%) | 83.3% (33.3%) | 100.0% (60.0%) | 93.3% (33.3%) | 100.0% (30.0%) |
| `nemotron3-nano-30b` | 93.3% (13.3%) | 76.9% (30.8%) | 100.0% (16.7%) | 100.0% (20.0%) | 93.3% (26.7%) | 100.0% (100.0%) |
| `qwen3-coder-30b` | 97.8% (31.1%) | 53.8% (69.2%) | 91.7% (33.3%) | 100.0% (48.0%) | 100.0% (26.7%) | 100.0% (60.0%) |
| `base-gemma4-e4b (v1 LoRA)` | 95.6% (31.1%) | 53.8% (69.2%) | 91.7% (25.0%) | 100.0% (52.0%) | 93.3% (20.0%) | 100.0% (40.0%) |
| `base-gemma4-e4b` | 80.0% (13.3%) | 69.2% (30.8%) | 75.0% (25.0%) | 92.0% (28.0%) | 73.3% (26.7%) | 100.0% (40.0%) |

## Notes

- **Skipped >40GB Candidates:** `nemotron-super-49b` (requires >=75GB VRAM) and `nemotron3-super-120b` (requires Blackwell >=80GB GPU) were cleanly skipped on A100-SXM4-40GB (40.0 GB).
- **Drive Archive:** `/MyDrive/verispec_colab/shootout_120/results/` (includes all 6 per-sample JSON reports and `complementarity_120.json`).
