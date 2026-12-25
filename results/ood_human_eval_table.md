# VeriSpec OOD Human-PR Stress Test Results

- **Model**: `verispec-gemma4:e4b`
- **Timestamp (UTC)**: `2026-12-24T07:54:48.201966+00:00`
- **Structured Output (`response_format`)**: `False`
- **GPU**: `NVIDIA GeForce RTX 4050 Laptop GPU` | Peak VRAM: `3814.0 / 6141.0 MiB` | `ollama ps`: `100% GPU`

## Regime Summary (24 OOD Scenarios: 20 Failing, 4 Clean Controls)

| Regime | Split | Zero-Viol Acc | JSON Parse | Collateral Reg Rate | Reg Total | Mean Latency (ms) | p95 Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_ood` | All (24) | 66.7% (16/24) | 83.3% | 0.0% | 0 | 27766.0 | 45268.4 |
| `raw_ood` | Failing (20) | 60.0% (12/20) | 80.0% | 0.0% | 0 | 24894.3 | 39393.2 |
| `raw_ood` | Clean (4) | 100.0% (4/4) | 100.0% | 0.0% | 0 | 42124.5 | 46724.7 |
| `slicer_no_hint_ood` | All (24) | 87.5% (21/24) | 95.8% | 4.2% | 1 | 36584.0 | 48506.1 |
| `slicer_no_hint_ood` | Failing (20) | 90.0% (18/20) | 95.0% | 0.0% | 0 | 35703.0 | 47355.2 |
| `slicer_no_hint_ood` | Clean (4) | 75.0% (3/4) | 100.0% | 25.0% | 1 | 40988.8 | 52077.5 |
| `slicer_cegis_ood` | All (24) | 100.0% (24/24) | 100.0% | 0.0% | 0 | 18799.3 | 32213.8 |
| `slicer_cegis_ood` | Failing (20) | 100.0% (20/20) | 100.0% | 0.0% | 0 | 22558.7 | 33413.1 |
| `slicer_cegis_ood` | Clean (4) | 100.0% (4/4) | 100.0% | 0.0% | 0 | 2.7 | 6.1 |

## Per-ClaimType Repair Accuracy (Across Failing Claims)

| ClaimType | `raw_ood` | `slicer_no_hint_ood` | `slicer_cegis_ood` |
| :--- | ---: | ---: | ---: |
| `AUTH_GUARD` | 80.0% (4/5) | 80.0% (4/5) | 100.0% (5/5) |
| `DB_INDEX` | 50.0% (2/4) | 75.0% (3/4) | 100.0% (4/4) |
| `DB_SCHEMA` | 60.0% (3/5) | 80.0% (4/5) | 100.0% (5/5) |
| `ENDPOINT` | 40.0% (2/5) | 80.0% (4/5) | 100.0% (5/5) |
| `PARAMETER` | 80.0% (4/5) | 80.0% (4/5) | 100.0% (5/5) |
| `RESPONSE_STATUS` | 100.0% (5/5) | 80.0% (4/5) | 100.0% (5/5) |
| `SYMBOL_SIGNATURE` | 60.0% (3/5) | 80.0% (4/5) | 100.0% (5/5) |
| `TEST_METRIC` | 60.0% (3/5) | 80.0% (4/5) | 100.0% (5/5) |
