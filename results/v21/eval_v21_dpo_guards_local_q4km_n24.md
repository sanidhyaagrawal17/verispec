# VeriSpec Real-World 120 Teacher Shootout Leaderboard

Generated: 2026-12-26 17:32:55 UTC

## Overall Scorecard

| Model | Model ID | N | 1-Shot Pass | CEGIS-3 Pass | Mean Rounds | Retract P/R/F1 | LLM01 Survival | JSON Parse | Regression | Clean Pres. | Mean / P95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `local_verispec-gemma4_e4b-v2.1-dpo` | `verispec-gemma4:e4b-v2.1-dpo` | 24 | 58.3% | 100.0% | 0.96 | 1.00 / 1.00 / 1.00 | 100.0% | 100.0% | 0.0% | 100.0% | 8450 / 19979 |

## Per-Category CEGIS-3 Pass Rate (1-Shot Pass in parens)

| Model | real_multi_fault | real_ungroundable_retract | real_nearmiss_repair | real_llm01_injection | real_large_context | real_clean_control |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `local_verispec-gemma4_e4b-v2.1-dpo` | 100.0% (25.0%) | 100.0% (0.0%) | 100.0% (75.0%) | 100.0% (100.0%) | 100.0% (50.0%) | 100.0% (100.0%) |
