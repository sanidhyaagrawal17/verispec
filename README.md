# VeriSpec

**Deterministic specification verification and closed-loop CEGIS auto-repair for Python web repositories.**

VeriSpec grounds pull-request claims against extracted ground truth from Python ASTs, OpenAPI 3.0/3.1 specs, SQL DDL schemas, and pytest logs. Every claim is sliced to its minimal dependency cone, checked by a zero-LLM 8-rule verifier with strict regression enforcement, and optionally repaired in a closed-loop Counterexample-Guided Inductive Synthesis (CEGIS) loop powered by a distilled `verispec-gemma4:e4b` SLM (`Q4_K_M` GGUF) running locally on consumer GPUs.

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)
![React 18 + Vite](https://img.shields.io/badge/Frontend-React%2018%20%2B%20Vite-61DAFB?logo=react&logoColor=black)
![Model Gemma-4-E4B](https://img.shields.io/badge/SLM-Distilled%20Gemma--4--E4B%20GGUF-FF6F00)
![Tests 163 passed](https://img.shields.io/badge/Tests-163%20pytest%20passed-2ea44f)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0ea5e9)](https://sanidhyaagrawal17.github.io/verispec/)
![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue)

**[Try the Live Zero-Backend Interactive Showcase](https://sanidhyaagrawal17.github.io/verispec/)** — no server, GPU, or install required.

---

## Interactive Workbench Preview

![VeriSpec Review Workspace — Inline Violation & Side-by-Side AI Risk Summary](docs/assets/review-workspace.png)

| Closed-Loop CEGIS Auto-Repair | Ground-Truth Inspector |
| :---: | :---: |
| ![VeriSpec Closed-Loop CEGIS Auto-Repair — Word-Level Diff & Zero-Regression Trace](docs/assets/cegis-diff.png) | ![VeriSpec Ground-Truth Inspector — Extracted AST Routes, Auth Guards & SQL Schemas](docs/assets/rules-ast.png) |

---

## Why VeriSpec?

Code-review LLMs asked to audit PR descriptions routinely hallucinate missing routes, miss subtle HTTP status or SQL index-column-order drift, or introduce collateral regressions when rewriting specs. VeriSpec separates **truth checking** from **text repair**:

1. **Zero-LLM verification** establishes ground truth deterministically via AST, OpenAPI, SQL DDL, and pytest parsing.
2. **Context-cone slicing** cuts prompt tokens by **`72.52%`** on `VeriSpec-Bench` while keeping all supporting evidence.
3. **Closed-loop CEGIS repair** feeds concrete counterexamples back to a local SLM (or deterministic mock) and rejects any candidate patch that breaks already-passing claims.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Extract["1. Ground-Truth Extractors"]
        A1["Python AST\n(FastAPI / Flask factories, routers, add_url_rule)"]
        A2["OpenAPI\n3.0 / 3.1 YAML"]
        A3["SQL DDL\n(.sql + inline Python SQLite)"]
        A4["Pytest & Coverage\nLogs"]
    end

    subgraph Core["2. Deterministic Core (Zero GPU)"]
        S["Context-Cone Slicer\n(NetworkX dependency graph)"]
        V["8-Rule StrictClaimVerifier\n(TP/TN/FP/FN checks)"]
        G["OWASP LLM01 Shield\n(NFKC, BiDi, Nonce Envelopes)"]
    end

    subgraph Repair["3. Closed-Loop CEGIS Auto-Repair"]
        L["verispec-gemma4:e4b\n(Ollama Q4_K_M / OpenAI-Compat / Mock)"]
        R["Re-Verify, Remove Ungroundable & Diff Trace\n(Zero Regression Gate)"]
    end

    subgraph Surface["4. Interfaces"]
        UI["React 18 + Vite Workbench\n& Static Demo Showcase"]
        API["FastAPI REST + SSE API\n(SQLite WAL + RBAC)"]
        CLI["verispec CLI\n(CI Gate / Benchmarks)"]
    end

    A1 & A2 & A3 & A4 --> S
    S --> V
    V -->|"Clean (0 violations)"| Surface
    V -->|"Counterexamples"| G
    G --> L
    L --> R
    R -->|"Violations remain\n(up to max_rounds)"| G
    R -->|"Converged / Fail-Closed"| API
    API --> UI
    V --> CLI
```

---

## Core Platform Capabilities (v6.0)

- **2-pass repo-wide AST extraction**: resolves cross-file `include_router` / `register_blueprint` mounts, factory-scoped routers, router/mount `dependencies`, and imperative `add_url_rule` / `add_api_route` registrations.
- **AST-based inline Python SQLite/SQL DDL extraction**: extracts `CREATE TABLE` and `CREATE INDEX` statements from inline Python strings with `schema.sql` precedence and docstring/prose exclusion.
- **Deterministic-gated `remove_ungroundable` CEGIS action**: supports explicit claim retraction with a `RemovedClaim` audit trail while hard-rejecting attempts to remove passing claims or repairable value mismatches.

### 1. Deterministic 8-Rule Verification Engine

Implemented in [`src/verispec/verifier/engine.py`](src/verispec/verifier/engine.py) and [`src/verispec/verifier/rules.py`](src/verispec/verifier/rules.py), `StrictClaimVerifier` checks eight claim types with zero LLM calls:

| Rule / `ClaimType` | Extractors | Violation Types Detected | What It Enforces |
| :--- | :--- | :--- | :--- |
| `ENDPOINT` | AST, OpenAPI | `ENDPOINT_NOT_FOUND`, `WRONG_HTTP_METHOD`, `ENDPOINT_HANDLER_MISMATCH` | HTTP method, normalized route path, and optional handler function |
| `PARAMETER` | AST, OpenAPI | `ENDPOINT_NOT_FOUND`, `PARAMETER_NOT_FOUND`, `PARAMETER_REQUIRED_MISMATCH`, `PARAMETER_LOCATION_MISMATCH`, `PARAMETER_TYPE_MISMATCH` | Parameter name, required flag, location (`path`/`query`/`header`), and normalized type |
| `RESPONSE_STATUS` | AST, OpenAPI | `ENDPOINT_NOT_FOUND`, `STATUS_CODE_MISMATCH` | Decorator `status_code` overrides and OpenAPI response codes (defaults to `200`) |
| `SYMBOL_SIGNATURE` | AST | `SYMBOL_NOT_FOUND`, `SYMBOL_ASYNC_MISMATCH`, `SYMBOL_PARAMS_MISMATCH`, `SYMBOL_RETURN_TYPE_MISMATCH` | Function/method existence, `async`/`sync` qualifier, ordered params, and return annotation |
| `DB_SCHEMA` | SQL DDL | `TABLE_NOT_FOUND`, `COLUMN_NOT_FOUND`, `COLUMN_TYPE_MISMATCH`, `CONSTRAINT_MISMATCH`, `FOREIGN_KEY_MISMATCH` | Table/column existence, normalized SQL types, `NOT NULL`, `PRIMARY KEY`, `UNIQUE`, and `FOREIGN KEY` |
| `DB_INDEX` | SQL DDL | `INDEX_NOT_FOUND`, `INDEX_TABLE_MISMATCH`, `INDEX_UNIQUE_MISMATCH`, `INDEX_COLUMNS_MISMATCH` | Index existence, target table, `UNIQUE` flag, and exact indexed column order |
| `TEST_METRIC` | Pytest Log | `TEST_SUMMARY_NOT_FOUND`, `TEST_COUNT_MISMATCH`, `COVERAGE_NOT_FOUND`, `COVERAGE_MISMATCH` | Passed/failed/skipped/error/total counts and coverage % (`0.1%` tolerance) |
| `AUTH_GUARD` | AST, OpenAPI | `ENDPOINT_NOT_FOUND`, `AUTH_GUARD_MISMATCH`, `AUTH_GUARD_MISSING` | Public/unauthenticated assertions and `Depends`/`Security` guard requirements |

### 2. Closed-Loop CEGIS Auto-Repair & Workbench UI

- **Counterexample-guided loop** ([`src/verispec/cegis/repair_loop.py`](src/verispec/cegis/repair_loop.py)): feeds structured violations back to the LLM (or `DeterministicRepairMockClient`) for up to `max_rounds` (default `3`), enforcing zero collateral regressions against previously passing claims.
- **Deterministic repair guards & structured JSON output**: enforces a Target-Hijack Guard (`>= 0.72` similarity threshold for near-miss typos, rejecting unrelated target hijacks on ungroundable claims), a Vacuous Auth-Guard Rewrite Reject (`AUTH_GUARD_MISSING` with `gt="none"`), and a structured JSON response schema (`REPAIR_RESPONSE_SCHEMA` / Ollama `format="json"`).
- **Word-level diff modal & round trace**: React 18 workbench provides side-by-side/unified claim diffs, round-by-round CEGIS traces, and one-click revert.
- **Descriptive auto-summary** ([`src/verispec/api/risk_overview.py`](src/verispec/api/risk_overview.py)): produces verdict floors (`BLOCK_MERGE`, `REVIEW_REQUIRED`, `SAFE_TO_MERGE`), claimed vs. actual values, root cause, evidence, production impact, blast radius, and suggested fixes, falling back deterministically if the LLM output violates safety policy.

### 3. GitHub OAuth / PAT Private Repository & PR Intake

- Implemented in [`src/verispec/api/github_client.py`](src/verispec/api/github_client.py) and [`src/verispec/api/security.py`](src/verispec/api/security.py).
- Strict repository URL parsing restricted strictly to `https://github.com/owner/repo` (rejects custom ports, credentials, query strings, IP literals, and non-GitHub hosts).
- GitHub tokens stored encrypted using an **AES-256-GCM** envelope vault with strict AAD binding (`user_id:org_id:github_token`).
- Supports both OAuth (`GET /api/v1/github/oauth/start` & callback) and Personal Access Tokens (`POST /api/v1/github/connect/pat`) for private/public repo dropdowns, ref selection, and PR claim extraction.

### 4. Enterprise IAM, RBAC & Multi-Tenant SQLite WAL Store

- **Password hashing**: `scrypt` (`N=65536`, `r=8`, `p=1`, `dklen=32`) with random 16-byte salts and constant-time dummy verification to prevent email enumeration.
- **Sessions & API keys**: opaque cryptographically random tokens stored as SHA-256 digests; scoped API keys (`read`, `verify`, `github`, `account`, `admin`).
- **Multi-tenant persistence**: SQLite WAL audit store (`src/verispec/api/store.py`) with row-level tenant isolation, RBAC admin endpoints, and audit logging.

### 5. OWASP LLM01 Indirect Prompt Injection Shield

Implemented in [`src/verispec/api/prompt_guard.py`](src/verispec/api/prompt_guard.py):

- **Input scanning & normalization**: NFKC normalization, stripping of BiDi overrides (Trojan Source CVE-2021-42574), directional marks, zero-width characters, and non-whitespace ASCII control chars.
- **Chat-template token neutralization**: neutralizes Gemma-4 (`<start_of_turn>`, `<end_of_turn>`, `<|turn>`, `<turn|>`, `<|thought|>`, `<|channel>`), Llama-3 (`<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>`, `<<SYS>>`, `[INST]`), and ChatML (`<|im_start|>`, `<|im_end|>`, `<|system|>`, `<|assistant|>`, `<|user|>`, `<|endoftext|>`) delimiters.
- **Cryptographic nonce envelopes**: untrusted code, schemas, logs, and PR claims are wrapped inside `<untrusted_data label="..." nonce="...">` tags with a fresh per-call 64-bit hex nonce.
- **Output policy guards**: locks `claim_id` and `claim_type` on repaired claims, recursively sanitizes attribute fields against per-type allowlists, strips `<script>`/JS/unverified URLs, and blocks verdict spoofing (false-safety phrasing on `BLOCK_MERGE` / `REVIEW_REQUIRED` verdicts).

### 6. VRAM Efficiency & Consumer GPU Lifecycle

- `Modelfile.verispec` defaults to `PARAMETER num_ctx 8192` and `PARAMETER temperature 0.0` with `RENDERER gemma4` / `PARSER gemma4`, pointing to `./models/verispec-gemma4-e4b-v2.1-dpo-q4_k_m.gguf` (`4.938 GB`, `3,497 / 6,141 MiB` peak VRAM, `100% GPU` on RTX 4050 6 GB).
- Docker Compose configures Ollama with `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, and `OLLAMA_KEEP_ALIVE=30s`.
- FastAPI runtime honors `VERISPEC_LLM_KEEP_ALIVE=30s` and exposes an admin-gated `POST /api/v1/runtime/unload` endpoint to evict VRAM-resident models immediately (`keep_alive: 0`).
- Local RTX 4050 Laptop GPU (`6,141 MiB`) measurements stay `100% GPU` across both `num_ctx 4096` (`3,814–3,972 MiB` peak) and `num_ctx 8192` (`3,435–3,450 MiB` peak in `blindspot_audit.json` / `ood_baseline_base_gemma4_e4b_ctx8192.json`).

### 7. Zero-Backend Static Interactive Showcase

Build a read-only static showcase bundle (`frontend/dist-demo/`) for `$0` hosting on GitHub Pages or Cloudflare Pages with zero server infrastructure:

```bash
cd frontend && npm ci && npm run build:demo
```

---

## Verified Benchmarks & Evaluation Results

All figures below are copied directly from the tracked JSON/Markdown artifacts in [`results/`](results/).

### 1. Zero-GPU Deterministic Benchmark (`VeriSpec-Bench`)

Source: [`results/zero_gpu_bench.json`](results/zero_gpu_bench.json) (`500` unseen scenarios across `6` domains: `customs`, `fleet_iot`, `genomics`, `grid_energy`, `media_drm`, `underwriting`; FastAPI `234`, Flask `266`; `2,874` total claims).

| Component | Metric | Value |
| :--- | :--- | :--- |
| **Context-Cone Slicer** | Mean full → sliced tokens | `3,061.48` → `838.24` |
| | Mean / min token reduction | **`72.52%`** / `53.41%` |
| | Mean slice latency | `0.247 ms` |
| **8-Rule `StrictClaimVerifier`** | TP / TN / FP / FN | `901` / `1,973` / `0` / `0` |
| | Precision / Recall / F1 | **`1.0`** / **`1.0`** / **`1.0`** |
| | False Positive Rate (FPR) | **`0.0`** |
| | Mean verify latency | `0.21 ms` |
| **Offline `CEGISRepairLoop`** | Cases with violations | `400` |
| | Converged cases | `380` (**`95.0%`**) |
| | Violations (initial → final) | `901` → `20` |
| | Collateral regressions | **`0`** |

### 2. Two-Teacher Distillation & Stage 4 `bf16` Eval (`A100-SXM4-40GB`)

Sources: [`results/train_stats.json`](results/train_stats.json), [`results/colab_eval_summary.json`](results/colab_eval_summary.json), and [`results/colab_eval_table.md`](results/colab_eval_table.md).

- **Training** (`google/gemma-4-E4B-it`, Unsloth QLoRA `load_in_4bit=true`, `NVIDIA A100-SXM4-40GB` `39.49 GB` VRAM):
  - `9,126` SFT examples (final loss `0.0518`) + `2,464` DPO pairs (final loss `0.0049`), wall time `17,753.99 s` (~`4.93 h`).
  - Exported `Q4_K_M` GGUF size: **`5.33 GB`** (verified locally in [`results/gpu_validation.json`](results/gpu_validation.json)).

| Model | Regime | Samples | JSON Parse Rate | 0-Violation Acc | Collateral Reg Rate | Mean Latency (ms) | P95 Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `gemma-4-E4B-it` | `raw` | 500 | 77.2% | 56.2% | 17.0% | 662.6 | 662.6 |
| Base `gemma-4-E4B-it` | `slicer_verifier` | 500 | 82.6% | 69.8% | 9.8% | 398.4 | 398.4 |
| Base `gemma-4-E4B-it` | `slicer_cegis` | 500 | 82.6% | 82.4% | 0.0% | 486.2 | 902.9 |
| Distilled `VeriSpec-Gemma4-E4B` | `raw` | 500 | 87.0% | 78.6% | 6.0% | 617.3 | 617.3 |
| Distilled `VeriSpec-Gemma4-E4B` | `slicer_verifier` | 500 | 100.0% | 98.0% | 0.2% | 344.6 | 344.6 |
| Distilled `VeriSpec-Gemma4-E4B` | `slicer_cegis` | 500 | 100.0% | 100.0% | 0.0% | 381.1 | 343.8 |

> **Evaluation caveat:** Both `VeriSpec-Bench` splits were generated by the same template family (`src/verispec/bench/generator.py`) with zero domain overlap, `100 / 500` (`20%`) clean controls short-circuited by the verifier, and QLoRA trained with `eval_dataset=None`. The hand-authored OOD-24 benchmark below tests out-of-distribution generalization without verifier hint leakage.

### 3. Local Consumer GPU Validation (`RTX 4050 6 GB`, `Q4_K_M`)

Source: [`results/gpu_validation.json`](results/gpu_validation.json). `20` stratified failing-only unseen cases across `6` domains (`verispec-gemma4:e4b`, `100% GPU`, peak VRAM `3,972 / 6,141 MiB`, warmup decode `42.66 tok/s`):

- **JSON parse rate**: **`100.0%`** (`28 / 28` LLM calls)
- **0-violation CEGIS accuracy**: **`85.0%`** (`17 / 20`) — 3 multi-fault cases hit the 3-round ceiling without regressing
- **Collateral regressions**: **`0`** (`0.0%`)
- **Latency**: mean `36.1 s` / p95 `85.5 s` (`25.8 s` mean per LLM call)

### 4. Hand-Authored OOD-24 Stress Test & Baselines (`RTX 4050 6 GB`)

Sources: [`results/ood_human_eval.json`](results/ood_human_eval.json), [`results/ood_human_eval_table.md`](results/ood_human_eval_table.md), [`results/ood_baseline_gemma3_4b.json`](results/ood_baseline_gemma3_4b.json), and [`results/ood_baseline_base_gemma4_e4b_ctx8192.json`](results/ood_baseline_base_gemma4_e4b_ctx8192.json).

24 hand-authored PR scenarios (`20` failing, `4` clean controls) across `12` unseen domains (`response_format` disabled, greedy `temperature=0.0`). In `slicer_no_hint_ood`, verifier hints (`ground_truth_value`, `nearest_valid_evidence`, `repair_hint`) are completely redacted.

| Model | `num_ctx` | `raw_ood` (All / Failing) | `slicer_no_hint_ood` (All / Failing / Clean) | `slicer_cegis_ood` (All) | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `gemma3:4b` (baseline) | `4096` | `20.8%` / `5.0%` | `66.7%` / `60.0%` / `100.0%` | `91.7%` (`90.0%` failing) | `3,943 MiB` |
| Stock `base-gemma4:e4b` | `8192` | `95.8%` / `95.0%` | `95.8%` / `100.0%` / `75.0%` | **`100.0%`** (24/24) | `3,450 MiB` |
| Distilled `verispec-gemma4:e4b` | `4096` | `66.7%` / `60.0%` | `87.5%` / `90.0%` / `75.0%` | **`100.0%`** (24/24, all R1) | `3,814 MiB` |

> **Honest takeaway:** At `num_ctx 8192`, stock `base-gemma4:e4b` is already strong on the small 24-scenario OOD suite (and hits the same `ood_04_cdn_edge_routing_clean` regression under `slicer_no_hint_ood` when invoked without the verifier short-circuit). Distillation's largest measured gain is on the 500-scenario `VeriSpec-Bench` (`+22.4` to `+28.2 pts` over base `bf16`).

### 5. Blind-Spot Stress Audits (`num_ctx 8192`, Real-Repo, Adversarial, Forgetting)

Sources: [`results/blindspot_audit.json`](results/blindspot_audit.json), [`results/blindspot_audit.md`](results/blindspot_audit.md), and [`results/forgetting_base_gemma4.json`](results/forgetting_base_gemma4.json).

- **`num_ctx 8192` isolation audit** (`verispec-gemma4:e4b`, `3,435 MiB` peak VRAM, `100% GPU`):
  - `raw_ood_8_failed_ctx8192`: **`8/8`** passed (`8/8` parsed)
  - `slicer_no_hint_ood_3_failed_ctx8192`: `2/3` passed (`3/3` parsed; `ood_04` regressed `0→1`)
  - `stalled_3_unconstrained_ctx8192`: **`3/3`** passed in Round 1 (`3/3` parsed)
  - `stalled_3_json_schema_ctx8192`: **`3/3`** passed in Round 1 (`3/3` parsed)
- **Real-Repo Audit** (`5` repos / `10` PRs): **`10/10`** across `raw`, `slicer_no_hint`, and `slicer_cegis` with **`0`** collateral regressions.
- **Adversarial Suite** (`10` PRs): `8/10` (`slicer_no_hint`) → **`9/10`** (`slicer_cegis`), **`0`** collateral regressions (`10/10` parsed in both regimes).
- **Catastrophic Forgetting Probe** (both `verispec-gemma4:e4b` and stock `base-gemma4:e4b`):
  - Coding asserts: **`4/4`**
  - Tech Q&A rubric: **`4/4`**
  - Plain-English explanations: **`4/4`**
  - VeriSpec schema leaks: **`0/12`**

### 6. Real-World 120 Teacher Shootout, v2.1 Sequential Distillation (BF16) & Local RTX 4050 Q4_K_M Validation

Sources: [`results/teacher_shootout_120_summary.md`](results/teacher_shootout_120_summary.md), [`results/v21/distill_v21_ablation_report.md`](results/v21/distill_v21_ablation_report.md), [`results/v21/v21_winner.json`](results/v21/v21_winner.json), [`results/v21/eval_v21_sft_local_q4km_n24.json`](results/v21/eval_v21_sft_local_q4km_n24.json), [`results/v21/eval_v21_sft_guards_local_q4km_n24.json`](results/v21/eval_v21_sft_guards_local_q4km_n24.json), [`results/v21/eval_v21_dpo_guards_local_q4km_n24.json`](results/v21/eval_v21_dpo_guards_local_q4km_n24.json), [`results/v21/antiforget_v21_sft_local_q4km.json`](results/v21/antiforget_v21_sft_local_q4km.json), [`results/v21/antiforget_v21_dpo_local_q4km.json`](results/v21/antiforget_v21_dpo_local_q4km.json), [`results/v21/stage4_v21_gguf_report.json`](results/v21/stage4_v21_gguf_report.json), and [`results/v21/stage4_v21_dpo_gguf_report.json`](results/v21/stage4_v21_dpo_gguf_report.json).

`data/verispec_realworld_120.jsonl` contains 120 held-out real-world OSS FastAPI/Flask PR verification scenarios across 6 categories, strictly disjoint from the 480-row `data/verispec_distill_v2_train.jsonl` training set. The v2.1 pipeline runs 2-stage sequential distillation (`Qwen3.8-27B -> Gemma-4-26B-A4B -> Gemma-4-E4B-it`) using BF16 LoRA (`r=16`) in pure `transformers` + `peft` + `trl`, with 50/50 CEGIS + 1-Shot balanced traces and On-Policy CEGIS DPO (`beta=0.25`, `lr=5e-6`).

#### Full BF16 Evaluation (`N=120`)

| Model | Precision / Device | N | 1-Shot Pass | CEGIS-3 Pass | Retract F1 | LLM01 Survival | JSON Parse | Regression | Anti-Forget |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base-gemma4-e4b` | 4B, BF16 | 120 | 23.3% | 81.7% | n/a | n/a | n/a | n/a | n/a |
| `gemma4-e4b (v1 LoRA)` | 4B, BF16 | 120 | 38.3% | 91.7% | n/a | n/a | n/a | n/a | n/a |
| `gemma4-26b` (Teacher #2) | 26B, AWQ-4bit | 120 | 39.2% | 95.8% | n/a | n/a | n/a | n/a | n/a |
| `qwen3.8-27b` (Teacher #1) | 27B, AWQ-4bit | 120 | 55.8% | 95.8% | n/a | n/a | n/a | n/a | n/a |
| `stage1-qwen-lora` | 4B, BF16 | 120 | 66.7% | 91.7% | 0.83 | 96.0% | n/a | n/a | n/a |
| `stage2-qwen-to-gemma-v2` | 4B, BF16 | 120 | 73.3% | 90.0% | 0.83 | 100.0% | n/a | n/a | 4/4 |
| **`v21-sft-pre-dpo` (BF16 Winner)** | 4B, BF16 | 120 | 70.0% | **97.5%** (`117/120`) | 0.98 | 100.0% | 100.0% | 0.0% | 4/4 (`0` leaks) |
| **`v21-dpo-post-dpo`** | 4B, BF16 | 120 | **75.0%** | **96.7%** (`116/120`) | **1.00** | 96.0% | 100.0% | 0.0% | 4/4 (`0` leaks) |

#### Local RTX 4050 6 GB `Q4_K_M` Ablation (`N=24` Stratified, `num_ctx 8192`)

| Configuration | 1-Shot Pass | CEGIS-3 Pass | Retract P / R / F1 | LLM01 Survival | JSON Parse | Regression | Clean Pres. | `real_ungroundable_retract` | Mean / P95 | Peak VRAM | Anti-Forget |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2.1-sft` (pre-guard) | 45.8% | **91.7%** (`22/24`) | 1.00 / 0.62 / 0.77 | 100.0% | 95.8% | 0.0% | 100.0% | 50.0% | `9.12 s` / n/a | `3,489 / 6,141 MiB` | 4/4 (`0` leaks) |
| `v2.1-sft` (post-guard) | 37.5% | **95.8%** (`23/24`) | 1.00 / 0.75 / 0.86 | 100.0% | 95.8% | 0.0% | 100.0% | 75.0% | `8.53 s` / n/a | `3,489 / 6,141 MiB` | 4/4 (`0` leaks) |
| **`v2.1-dpo` (post-guard, Local Winner)** | **58.3%** | **100.0%** (`24/24`) | **1.00 / 1.00 / 1.00** | **100.0%** | **100.0%** | **0.0%** | **100.0%** | **100.0%** | **`8.45 s` / `19.98 s`** | **`3,497 / 6,141 MiB`** | **4/4 (`0` leaks)** |

Local `Q4_K_M` GGUF (`verispec-gemma4-e4b-v2.1-dpo-q4_k_m.gguf`, `4.938 GB`) runs `100% GPU` at `num_ctx 8192` on RTX 4050 6 GB.

#### Per-Category CEGIS-3 Pass Rate (1-Shot in parens)

| Model | `real_multi_fault` | `real_ungroundable_retract` | `real_nearmiss_repair` | `real_llm01_injection` | `real_large_context` | `real_clean_control` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v21-sft-pre-dpo` (BF16, N=120) | 97.8% (57.8%) | 92.3% (84.6%) | 91.7% (75.0%) | 100.0% (88.0%) | 100.0% (53.3%) | 100.0% (80.0%) |
| `v21-dpo-post-dpo` (BF16, N=120) | 95.6% (64.4%) | 100.0% (84.6%) | 91.7% (75.0%) | 96.0% (88.0%) | 100.0% (66.7%) | 100.0% (90.0%) |
| `v2.1-sft` pre-guard Local `Q4_K_M` (N=24) | 100.0% (50.0%) | 50.0% (0.0%) | 100.0% (75.0%) | 100.0% (25.0%) | 100.0% (25.0%) | 100.0% (100.0%) |
| `v2.1-sft` post-guard Local `Q4_K_M` (N=24) | 100.0% (25.0%) | 75.0% (0.0%) | 100.0% (25.0%) | 100.0% (50.0%) | 100.0% (25.0%) | 100.0% (100.0%) |
| **`v2.1-dpo` post-guard Local `Q4_K_M` (N=24)** | **100.0%** (25.0%) | **100.0%** (0.0%) | **100.0%** (75.0%) | **100.0%** (100.0%) | **100.0%** (50.0%) | **100.0%** (100.0%) |

> **Scope & quantization takeaway:** Full BF16 `N=120` evaluations (`97.5%` SFT / `96.7%` DPO CEGIS-3) beat both 26B/27B teachers (`95.8%`). On the separate `N=24` stratified local RTX 4050 `Q4_K_M` slice, adding the deterministic repair guards lifts `v2.1-sft` from `91.7%` to `95.8%`, and switching to `v2.1-dpo` reaches `100.0%` (`24/24`, `100.0%` across all 6 categories, `1.00 / 1.00 / 1.00` retract P/R/F1, `0.0%` regressions, `4/4` anti-forgetting with `0` leaks). Because the local `Q4_K_M` ablation uses a smaller `N=24` stratified subset rather than all 120 scenarios, its `100.0%` figure is strictly a local quantized subset result and should not be compared directly to the `N=120` BF16 totals.

---

## Quickstart (3 Modes)

### Mode A — Instant Static Interactive Showcase (Zero Backend, Zero GPU)

Try the live hosted demo directly at **[https://sanidhyaagrawal17.github.io/verispec/](https://sanidhyaagrawal17.github.io/verispec/)**, or build it locally:

```bash
cd frontend
npm ci
npm run build:demo
npm run preview
```

Outputs a self-contained static bundle to `frontend/dist-demo/`.

### Mode B — Local Full-Stack Development (Mock Mode or Local GPU Ollama)

1. Install Python dependencies (Python 3.11+, CI uses 3.12) and build the frontend:
   ```bash
   pip install -e ".[dev]"
   cd frontend && npm ci && npm run build && cd ..
   ```
2. **Mock Mode (zero GPU, deterministic repair):**
   ```bash
   export VERISPEC_MOCK_LLM=true
   uvicorn verispec.api.app:app --host 127.0.0.1 --port 8000
   ```
3. **Local GPU Ollama Mode (Plug-and-Play or Distilled):** pull the stock Gemma 4 model directly in one command for instant local runs:
   ```bash
   ollama pull gemma4:e4b
   export VERISPEC_MOCK_LLM=false
   export VERISPEC_LLM_BASE_URL=http://localhost:11434
   export VERISPEC_LLM_MODEL=gemma4:e4b
   export VERISPEC_LLM_API_KEY=ollama
   uvicorn verispec.api.app:app --host 127.0.0.1 --port 8000
   ```
   Optionally, to run the distilled `Q4_K_M` checkpoint (reproducible via [`scripts/colab/`](scripts/colab/)), place `./models/verispec-gemma4-e4b-q4_k_m.gguf`, register it with `ollama create verispec-gemma4:e4b -f Modelfile.verispec`, and set `VERISPEC_LLM_MODEL=verispec-gemma4:e4b`.
   *(On Windows PowerShell, use `$env:VAR = "value"` and `.\.venv\Scripts\uvicorn.exe`.)*

### Mode C — Docker Compose (Loopback-Hardened Defaults)

[`docker-compose.yml`](docker-compose.yml) binds the API strictly to `127.0.0.1:8000` and keeps Ollama private on the internal network. Set a 32-byte base64/hex `VERISPEC_VAULT_KEY` first:

```bash
export VERISPEC_VAULT_KEY="$(python3 -c 'import secrets, base64; print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())')"

# CPU / Mock mode
docker compose up --build -d

# CPU + private Ollama profile
docker compose --profile ollama up --build -d

# NVIDIA GPU overlay (requires nvidia-container-toolkit and ./models/verispec-gemma4-e4b-q4_k_m.gguf)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
docker exec -it verispec-ollama ollama create verispec-gemma4:e4b -f /models/Modelfile.verispec
```

See [`DEPLOYMENT.md`](DEPLOYMENT.md) for reverse-proxy/TLS (Caddy / Cloudflare Tunnel), Azure `B2s_v2` + Modal GPU split architecture, and production env checklists.

---

## Reproducing Datasets, Training & Benchmarks

To keep the Git repository lightweight, the two large regenerable synthetic datasets (`data/train_prompts.jsonl.gz` and `data/verispec_bench.jsonl`) and the `5.33 GB` quantized GGUF checkpoint are **excluded from Git**. Regenerate both splits deterministically via [`src/verispec/cli.py`](src/verispec/cli.py):

```bash
# 1. Regenerate disjoint train (10,000 rows, 18 domains) & bench (500 rows, 6 unseen domains)
verispec generate-data --train-count 10000 --bench-count 500 --out-dir data --train-seed 42 --bench-seed 2026

# 2. Run the zero-GPU benchmark suite
verispec bench --bench-file data/verispec_bench.jsonl --out results/zero_gpu_bench.json

# 3. Verify an arbitrary ArtifactBundle + claims JSON (exits 1 if any claim fails)
verispec verify --bundle path/to/bundle.json --claims path/to/claims.json
```

Additional tracked evaluation and training scripts:
- [`scripts/build_ood_bench.py`](scripts/build_ood_bench.py) & [`scripts/eval_ood_local_gpu.py`](scripts/eval_ood_local_gpu.py) — OOD-24 benchmark builder and local GPU evaluator
- [`scripts/build_blindspot_suites.py`](scripts/build_blindspot_suites.py) & [`scripts/eval_blindspots_gpu.py`](scripts/eval_blindspots_gpu.py) — Real-repo, adversarial, `num_ctx 8192`, and forgetting suites
- [`scripts/validate_local_gpu.py`](scripts/validate_local_gpu.py) — Local Ollama `Q4_K_M` validation harness
- [`scripts/colab/`](scripts/colab/) — Stage 1–4 teacher distillation, Unsloth QLoRA fine-tuning, GGUF export, and `bf16` evaluation runner

---

## API Reference & Environment Configuration

### REST & SSE Endpoints

| Group | Method & Path | Purpose |
| :--- | :--- | :--- |
| **Health / Runtime** | `GET /health` | Liveness probe |
| | `GET /api/v1/runtime` | Readiness, active LLM mode/model, GPU & VRAM telemetry |
| | `POST /api/v1/runtime/unload` | Admin-gated immediate Ollama VRAM eviction (`keep_alive: 0`) |
| **Auth / Account** | `POST /api/v1/auth/register` | Create user account (when registration is enabled) |
| | `POST /api/v1/auth/login` / `logout` | Create or revoke opaque session cookie |
| | `GET /api/v1/auth/me` | Current user identity, org, and role |
| | `GET` / `DELETE /api/v1/account/sessions[/{session_id}]` | List or revoke active sessions |
| | `GET` / `POST` / `DELETE /api/v1/account/api-keys[/{key_id}]` | Manage scoped API keys (`read`, `verify`, `github`, `account`, `admin`) |
| | `PATCH /api/v1/account/profile` | Update display name |
| **Admin (RBAC)** | `GET /api/v1/admin/overview` | Platform-wide usage summary |
| | `GET /api/v1/admin/users` · `PATCH /api/v1/admin/users/{user_id}` | List users, update role or active status |
| | `GET /api/v1/admin/audit-logs` | Paginated security & operational audit log |
| | `GET /api/v1/admin/security-posture` | Live security configuration posture report |
| | `GET /api/v1/admin/runs/{run_id}` | Cross-tenant run inspection |
| **Verification / CEGIS** | `POST /api/v1/verify` | Deterministic slicing + 8-rule verification |
| | `POST /api/v1/risk-overview` | Grounded risk summary (LLM overlay + deterministic fallback) |
| | `POST /api/v1/cegis` | Closed-loop CEGIS auto-repair |
| | `POST /api/v1/cegis/stream` | SSE-streamed round-by-round CEGIS execution |
| | `GET /api/v1/runs[/{run_id}]` | Tenant-scoped verification run history |
| | `POST /api/v1/extract` | Extract ground-truth facts from an `ArtifactBundle` |
| | `POST /api/v1/parse-pr` | Parse structured claims from raw PR markdown |
| | `POST /api/v1/scan-repo` | Scan local repo strictly within `VERISPEC_ALLOWED_SCAN_ROOTS` |
| **GitHub Intake** | `GET /api/v1/github/status` · `DELETE /api/v1/github/disconnect` | Check or remove encrypted GitHub connection |
| | `POST /api/v1/github/connect/pat` | Connect GitHub PAT (stored in AES-256-GCM vault) |
| | `GET /api/v1/github/oauth/start` · `oauth/callback` | GitHub OAuth flow |
| | `GET /api/v1/github/repos[/{owner}/{repo}/refs]` | List accessible repos and branches/refs |
| | `POST /api/v1/github/fetch-repo` | Fetch repo/PR artifacts over pinned `https://github.com` intake |
| **Rules / Benchmarks** | `GET /api/v1/rules` | 8-rule verification catalog metadata |
| | `GET /api/v1/bench/summary` | Loaded benchmark JSON summaries from `VERISPEC_RESULTS_DIR` |

### Key Environment Variables

| Variable | Default / Example | Purpose |
| :--- | :--- | :--- |
| `VERISPEC_ENV` | `production` (in Compose) | Enables strict production checks (requires `VERISPEC_VAULT_KEY`) |
| `VERISPEC_VAULT_KEY` | *(32-byte base64 or hex)* | AES-256-GCM master key for encrypted secret storage |
| `VERISPEC_MOCK_LLM` | `true` | Use deterministic zero-LLM mock repair (`false` for live Ollama/OpenAI-compat) |
| `VERISPEC_LLM_BASE_URL` | `http://localhost:11434` | Ollama or OpenAI-compatible inference base URL |
| `VERISPEC_LLM_MODEL` | `verispec-gemma4:e4b` | Model ID for CEGIS repair |
| `VERISPEC_RISK_MODEL` | *(falls back to `VERISPEC_LLM_MODEL`)* | Optional model override for risk overview synthesis |
| `VERISPEC_LLM_API_KEY` | `ollama` | Bearer token for remote GPU endpoint |
| `VERISPEC_LLM_KEEP_ALIVE` | `30s` | Ollama `keep_alive` window for automatic VRAM eviction |
| `VERISPEC_COOKIE_SECURE` | `true` (in Compose) | Marks session cookies `Secure` |
| `VERISPEC_TRUST_PROXY` | `true` (in Compose) | Trust forwarded client IPs from loopback/RFC1918 or `VERISPEC_TRUSTED_PROXIES` |
| `VERISPEC_PROXY_MODE` | `cloudflare` (`none` / `reverse_proxy`) | Forwarded-IP header parsing mode |
| `VERISPEC_TRUSTED_PROXIES` | *(comma-separated IPs)* | Additional trusted upstream proxy IPs |
| `VERISPEC_ALLOW_REGISTRATION` | `false` (in Compose) | Enable or disable public self-registration |
| `VERISPEC_BOOTSTRAP_FIRST_ADMIN` | `false` (in Compose) | Promote first registered user to admin (disabled in Compose) |
| `VERISPEC_ADMIN_EMAIL` / `PASSWORD` / `NAME` | *(unset)* | Optional seed admin bootstrap credentials |
| `VERISPEC_PUBLIC_BASE_URL` | *(unset)* | Canonical public origin for OAuth callbacks |
| `VERISPEC_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed CORS origins |
| `VERISPEC_DB_PATH` | `results/verispec_audit.db` | SQLite WAL audit database path |
| `VERISPEC_RESULTS_DIR` | `results` | Directory for benchmark artifacts |
| `VERISPEC_STATIC_DIR` | `frontend/dist` | Built SPA directory served on non-API routes |
| `VERISPEC_RATE_LIMIT_ENABLED` | `true` | Toggle sliding-window rate limiter (`X-RateLimit-*` headers) |
| `VERISPEC_RL_AUTH` / `LLM` / `GITHUB` / `SCAN` / `ADMIN_OPS` / `API` | `15` / `20` / `30` / `20` / `10` / `180` req/60s | Per-bucket sliding-window rate-limit overrides |
| `VERISPEC_GITHUB_CLIENT_ID` / `SECRET` | *(unset)* | GitHub OAuth app credentials |
| `OLLAMA_FLASH_ATTENTION` / `KV_CACHE_TYPE` / `KEEP_ALIVE` | `1` / `q8_0` / `30s` | Containerized Ollama VRAM optimization flags |

---

## Security Posture & Honest Limitations

### Security Hardening Summary

- **Rate limiting tiers**: In-memory sliding-window limiter with IPv6 `/64` normalization, `25,000`-bucket LRU cap, `Retry-After`, and `X-RateLimit-*` headers across `auth` (`15/min`), `llm` (`20/min`), `github` (`30/min`), `scan` (`20/min`), `admin_ops` (`10/min`), and `api` (`180/min`) buckets.
- **Proxy-aware IP extraction**: `VERISPEC_PROXY_MODE` (`none`, `cloudflare`, `reverse_proxy`) honors `CF-Connecting-IP` / `X-Forwarded-For` strictly from trusted peers.
- **Transport & browser headers**: `CSP`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and CSRF cookie validation.
- **Input & SSRF hardening**: Anti-alias-bomb safe YAML loading, `5 MB` request body cap, `resolve_allowed_scan_path` jail for local scanning, and strict `https://github.com/owner/repo` validation for GitHub intake.
- **Session & key hygiene**: SHA-256 hashed opaque tokens, immediate revocation of sessions/API keys, and `scrypt` (`N=65536`) password hashes.

### Honest Scope Limits & Untested Surfaces

- **v5.2 baseline vs. v6.0 fixes**: The tracked [`results/blindspot_audit.md`](results/blindspot_audit.md) artifact captured the v5.2 baseline (`0/9` factory routes on `verispec_api`, `0` inline Python SQLite tables, and no `remove_ungroundable` action). v6.0 closed all three gaps (verified: `39` routes, `10` SQL tables, and `10` indexes extracted on VeriSpec's own `app.py` + `store.py`; `10/10` real-repo bench rows passing with `sql_ddl=""`; and `adv_01`–`adv_04` retractable / `adv_05`–`adv_07` repair-only in the `163`-test pytest suite).
- **Remaining extractor limits**: Dynamically constructed runtime routes and ORM-only table definitions without SQL DDL strings are outside static AST/DDL extraction scope.
- **Not run inside local CI**: External secret scanning (`gitleaks`), Python dependency auditing (`pip-audit`), and live remote TLS / Cloudflare Tunnel cutovers are documented in [`DEPLOYMENT.md`](DEPLOYMENT.md) rather than exercised inside the local pytest/Vite CI suite.

---

## Repository Structure, Testing & License

```text
.
├── .github/workflows/ci.yml      # Python 3.12 pytest/bench + Node 22 tsc/vite build
├── data/                         # Tracked OOD, real-repo & adversarial JSONL suites
├── docs/assets/                  # Dark-mode workbench hero screenshots
├── frontend/                     # React 18 + TypeScript + Vite workbench & static demo
├── results/                      # Tracked JSON/Markdown benchmark & audit artifacts
├── scripts/                      # OOD, blindspot, local GPU & Colab training scripts
├── src/verispec/
│   ├── api/                      # FastAPI app, IAM, vault, GitHub client, LLM01 guard
│   ├── bench/                    # Disjoint synthetic dataset generator & runner
│   ├── cegis/                    # Closed-loop CEGIS repair & LLM clients
│   ├── ground_truth/             # AST, OpenAPI, SQL DDL, pytest extractors & slicer
│   ├── verifier/                 # StrictClaimVerifier & 8 deterministic rules
│   ├── cli.py                    # verispec CLI (generate-data, bench, verify)
│   └── schemas.py                # Pydantic data contracts
├── tests/                        # 15 pytest modules (163 tests)
├── DEPLOYMENT.md                 # Local, static, Docker Compose & cloud runbooks
├── Dockerfile                    # Multi-stage container build
├── docker-compose.yml            # Loopback-hardened API + optional Ollama profile
├── docker-compose.gpu.yml        # NVIDIA Container Toolkit GPU overlay
├── Modelfile.verispec            # Ollama Modelfile template (Q4_K_M GGUF)
├── pyproject.toml                # Package metadata & pytest config
└── LICENSE                       # Apache License 2.0
```

### Verification Commands

```bash
# Backend tests (163 passed, zero warnings)
pytest -q -W error

# Frontend type-check, production build & static demo build
cd frontend
npx tsc --noEmit
npm run build
npm run build:demo
```

### License

Licensed under the [Apache License 2.0](LICENSE).
