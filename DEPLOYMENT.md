# VeriSpec Deployment Blueprint

Production deployment options for VeriSpec (`FastAPI` deterministic verifier + `SQLite WAL` audit store + `React/Vite` SPA + optional OpenAI-compatible/Ollama LLM repair backend).

---

## Local-First Self-Hosted Run (Recommended Default)

Best for maximum privacy and zero cloud exposure (`127.0.0.1:8000` loopback only, never exposed publicly).

### VRAM Budget (6 GB Class GPU, Optional)
- Quantized `verispec-gemma4:e4b` (`Q4_K_M`) weights + KV cache (`num_ctx=6144`): **~3.5–4.8 GB**
- Windows desktop / browser / CUDA context reserve: **~1.2–2.5 GB**
- Verification, slicing, and FastAPI run purely on CPU.

### Steps
1. Place the exported GGUF at `./models/verispec-gemma4-e4b-q4_k_m.gguf` (or update the `FROM` line in `Modelfile.verispec`).
2. Build and register the Ollama model:
   ```powershell
   ollama create verispec-gemma4:e4b -f Modelfile.verispec
   ollama list
   ```
3. Build the SPA once (or run `npm run dev` on port 5173):
   ```powershell
   cd frontend
   npm ci
   npm run build
   cd ..
   ```
4. Launch VeriSpec serving both the API and built SPA bound strictly to loopback:
   ```powershell
   $env:VERISPEC_MOCK_LLM = "false"
   $env:VERISPEC_LLM_BASE_URL = "http://localhost:11434"
   $env:VERISPEC_LLM_MODEL = "verispec-gemma4:e4b"
   $env:VERISPEC_LLM_API_KEY = "ollama"
   .\.venv\Scripts\uvicorn.exe verispec.api.app:app --host 127.0.0.1 --port 8000
   ```
5. Verify runtime telemetry:
   ```powershell
   curl http://127.0.0.1:8000/api/v1/runtime
   ```

---

## Static Interactive Showcase (`$0`, Zero Backend Attack Surface)

Deploy a read-only static demo build to **GitHub Pages** or **Cloudflare Pages** with zero server infrastructure or backend attack surface:

```bash
cd frontend
npm ci
npm run build:demo
```

Publish `frontend/dist-demo/` directly to GitHub Pages or Cloudflare Pages (keep `.env.demo` tracked if present; `frontend/dist-demo/` is gitignored).

---

## Single-Host Docker Compose (Hardened Loopback Defaults)

The default `docker-compose.yml` binds the API strictly to `127.0.0.1:8000` (expecting Caddy/Nginx/Cloudflare Tunnel in front) and keeps Ollama private on the internal Docker network (no host `11434` port).

Provide a 32-byte base64/hex `VERISPEC_VAULT_KEY` via your `.env` file or shell environment before starting:

```bash
export VERISPEC_VAULT_KEY="$(python3 -c 'import secrets, base64; print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())')"
```

### Option A — CPU / Zero-LLM Mock Mode
```bash
docker compose up --build -d
curl http://127.0.0.1:8000/health
```

### Option B — CPU Stack + Private Ollama Profile
```bash
docker compose --profile ollama up --build -d
```

### Option C — NVIDIA Container Toolkit GPU Overlay
Requires `nvidia-container-toolkit` configured for Docker Engine, and the GGUF placed at `./models/verispec-gemma4-e4b-q4_k_m.gguf` (mounted read-only at `/models/models/verispec-gemma4-e4b-q4_k_m.gguf` to match `Modelfile.verispec`'s relative `FROM ./models/...` path):
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
docker exec -it verispec-ollama ollama create verispec-gemma4:e4b -f /models/Modelfile.verispec
```
Verify GPU telemetry inside `/api/v1/runtime` (`gpu.name`, `gpu.vram_used_mb`, `gpu.vram_total_mb`, `gpu.gpu_util_pct`).

---

## Hardened Production Deployment (Azure `Central India` `B2s_v2` + Caddy + Optional Modal GPU)

Recommended cloud topology for low cost, zero idle GPU spend, and minimal attack surface:

```text
[ Browser ]
    │  HTTPS
    ▼
[ Caddy (Automatic TLS) / Cloudflare Tunnel ]
    │  Reverse proxy -> 127.0.0.1:8000
    ▼
[ Azure Central India B2s_v2 (Docker Compose) ]
    ├── FastAPI Deterministic Verifier + Static SPA (bound strictly to 127.0.0.1:8000)
    ├── SQLite WAL audit volume (/app/data/verispec_audit.db)
    └── Defaults to VERISPEC_MOCK_LLM=true (always-on deterministic verification)
            │
            ▼ (optional, on-demand)
    [ Modal Serverless GPU ]
    └── Hosts verispec-gemma4-e4b-q4_k_m.gguf
          • Connected via VERISPEC_LLM_BASE_URL + VERISPEC_LLM_API_KEY
          • Invoked per request via `use_mock_llm: false`
          • Cold/asleep endpoint returns HTTP 503 (or SSE `error`) cleanly
            with automatic UI fallback to deterministic Zero-LLM mode
```

### Required Production Security Env Checklist
| Variable | Required Value | Purpose |
|---|---|---|
| `VERISPEC_ENV` | `production` | Enables hardened production defaults |
| `VERISPEC_VAULT_KEY` | 32-byte base64/hex secret | Encrypts stored secrets (startup fails if unset in Compose) |
| `VERISPEC_COOKIE_SECURE` | `true` | Marks auth cookies `Secure` (HTTPS only) |
| `VERISPEC_TRUST_PROXY` | `true` | Honors forwarded client IP/scheme behind reverse proxy |
| `VERISPEC_PROXY_MODE` | `cloudflare` (or `caddy`/`nginx`) | Proxy header parsing mode matching your edge |
| `VERISPEC_ALLOW_REGISTRATION` | `false` | Disables public self-registration |
| `VERISPEC_BOOTSTRAP_FIRST_ADMIN` | `false` | Prevents unguarded first-user admin escalation |
| `VERISPEC_ALLOWED_SCAN_ROOTS` | `""` | Disables arbitrary host filesystem scanning |
| `VERISPEC_LLM_KEEP_ALIVE` | `30s` | Frees GPU VRAM promptly after idle |
| `VERISPEC_PUBLIC_BASE_URL` | `https://your-domain` | Canonical public origin for links/callbacks |

### Core Service Environment Variables
| Variable | Default | Purpose |
|---|---|---|
| `VERISPEC_MOCK_LLM` | `true` | Server default repair backend (`true` = deterministic mock) |
| `VERISPEC_LLM_BASE_URL` | `http://ollama:11434` | Private Ollama or OpenAI-compatible base URL |
| `VERISPEC_LLM_MODEL` | `verispec-gemma4:e4b` | Default model ID for live repair |
| `VERISPEC_LLM_API_KEY` | `ollama` | Bearer token for remote GPU endpoint |
| `VERISPEC_CORS_ORIGINS` | `http://localhost:8000,http://127.0.0.1:8000` | Comma-separated allowed origins |
| `VERISPEC_DB_PATH` | `/app/data/verispec_audit.db` | SQLite WAL audit database path |
| `VERISPEC_RESULTS_DIR` | `/app/results` | Directory containing benchmark JSON/Markdown artifacts |
| `VERISPEC_STATIC_DIR` | `/app/frontend/dist` | Built SPA directory served on non-API routes |

---

## Security, Observability & CI/CD Checklist

- **CORS Lockdown**: Set `VERISPEC_CORS_ORIGINS` strictly to your deployed origin(s) in production. Do not use `*` when credentials are enabled.
- **Security Headers**: Enabled by default middleware on all responses (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`).
- **Auth & Rate Limiting**: Terminate TLS via Caddy or Nginx in front of Uvicorn; enforce bearer auth and per-IP rate limits on `POST /api/v1/cegis` and `POST /api/v1/cegis/stream` before exposing a paid GPU endpoint.
- **Audit Store Persistence**: Back up the `verispec_audit.db` SQLite WAL volume periodically (`sqlite3 verispec_audit.db ".backup backup.db"`). Move to PostgreSQL if scaling beyond a single writer replica.
- **Probes**:
  - Liveness: `GET /health`
  - Readiness & GPU/model telemetry: `GET /api/v1/runtime` (`nvidia-smi` probe with 4.0s timeout, cached 5s on hit / 2s on miss; 1.5s model probe timeout).
- **CI Pipeline (`.github/workflows/ci.yml`)**:
  - `test-and-bench`: Python 3.12, `pytest -q -W error`, and zero-GPU benchmark smoke check.
  - `frontend-build`: Node.js 22, `npm ci`, `npx tsc --noEmit`, and `npm run build`.
