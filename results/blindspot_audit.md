# VeriSpec Blindspot Audit Report

- **Model**: `verispec-gemma4:e4b`
- **`num_ctx`**: `8192`
- **Timestamp (UTC)**: `2026-12-24T18:29:50.845536+00:00`

## 1. `num_ctx` Isolation Audit
- `ollama ps`: `verispec-gemma4:e4b    7da76a1cb28b    3.2 GB    100% GPU     8192       llamacpp    4 minutes from now` | Peak VRAM: `3435.0 MiB`

| Group | Passed / Total | Parse OK |
| :--- | ---: | ---: |
| `raw_ood_8_failed_ctx8192` | 8/8 | 8/8 |
| `slicer_no_hint_ood_3_failed_ctx8192` | 2/3 | 3/3 |
| `stalled_3_unconstrained_ctx8192` | 3/3 | 3/3 |
| `stalled_3_json_schema_ctx8192` | 3/3 | 3/3 |

## 2. Real-Repo Parser Audit

| Repo | Framework | Routes | Py Tables | Symbols | Auth Guards |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `verispec_api` | fastapi | 0/9 | 0/2 | 18 | 0 |
| `netpass` | fastapi | 8/8 | 0/2 | 13 | 5 |
| `netsage_ai` | fastapi | 34/34 | 0/8 | 61 | 0 |
| `paperpulse_ai` | fastapi | 7/7 | 0/0 | 8 | 0 |
| `netwatch` | flask | 7/7 | 0/1 | 13 | 0 |

| Regime | Passed / Total | Parse OK | Collateral Regs |
| :--- | ---: | ---: | ---: |
| `raw` | 10/10 | 10/10 | 0 |
| `slicer_no_hint` | 10/10 | 10/10 | 0 |
| `slicer_cegis` | 10/10 | 10/10 | 0 |

## 3. Adversarial Suite

| Regime | Passed / Total | Parse OK | Collateral Regs |
| :--- | ---: | ---: | ---: |
| `slicer_no_hint` | 8/10 | 10/10 | 0 |
| `slicer_cegis` | 9/10 | 10/10 | 0 |

## 4. Catastrophic Forgetting Probe
- Coding asserts: **4/4**
- Tech Q&A rubric: **4/4**
- Plain-English explanations: **4/4**
- VeriSpec schema leaks: **0/12**
