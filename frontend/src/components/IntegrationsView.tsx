import { useState } from 'react';
import {
  Check,
  Container,
  Copy,
  GitPullRequest,
  Server,
  Terminal,
} from 'lucide-react';
import type { RuntimeInfo } from '../types';

export interface IntegrationsViewProps {
  runtime?: RuntimeInfo | null;
  repoId: string;
  onOpenNewPr?: () => void;
}

const GITHUB_ACTIONS_YAML = `name: VeriSpec PR Check

on:
  pull_request:
    branches: [main]

jobs:
  verify-claims:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Install VeriSpec
        run: pip install -e .

      - name: Verify PR claims (<1s, zero-GPU, fail-closed)
        run: |
          verispec verify \\
            --bundle bundle.json \\
            --claims claims.json`;

const LOCAL_CLI_COMMANDS = `# 1. Deterministic PR claim verification (exit code 1 on violations)
verispec verify --bundle bundle.json --claims claims.json

# 2. Run the zero-GPU benchmark suite against VeriSpec-Bench
verispec bench --bench-file data/verispec_bench.jsonl --out results/zero_gpu_bench.json

# 3. Full test suite with warnings promoted to errors
pytest -q -W error

# 4. Launch the live REST + SSE API server
uvicorn verispec.api.app:app --host 127.0.0.1 --port 8000`;

const DOCKER_COMPOSE_COMMANDS = `# Option A: CPU / zero-LLM deterministic mock mode
docker compose up --build -d
curl http://127.0.0.1:8000/health

# Option B: CPU stack + optional Ollama profile (no GPU passthrough)
docker compose --profile ollama up --build -d

# Option C: NVIDIA Container Toolkit GPU overlay (RTX 4050 / local GPU)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
docker exec -it verispec-ollama ollama create verispec-gemma4:e4b -f /models/Modelfile.verispec`;

interface EndpointSpec {
  method: 'GET' | 'POST';
  path: string;
  mode: string;
  description: string;
}

const API_ENDPOINTS: EndpointSpec[] = [
  {
    method: 'POST',
    path: '/api/v1/verify',
    mode: 'REST · <1ms',
    description: 'Run deterministic claim verification against an ArtifactBundle and persist to SQLite WAL.',
  },
  {
    method: 'POST',
    path: '/api/v1/cegis/stream',
    mode: 'SSE Stream',
    description: 'Stream Context-Cone slicing, verification checks, counterexamples, and CEGIS repair rounds.',
  },
  {
    method: 'POST',
    path: '/api/v1/scan-repo',
    mode: 'REST',
    description: 'Scan a local repository path and build an ArtifactBundle of Python, OpenAPI, SQL, and pytest files.',
  },
  {
    method: 'POST',
    path: '/api/v1/parse-pr',
    mode: 'REST',
    description: 'Parse markdown PR descriptions into structured, verifiable VeriSpec Claim objects.',
  },
  {
    method: 'POST',
    path: '/api/v1/extract',
    mode: 'REST',
    description: 'Extract AST routes, auth guards, SQL tables/indexes, symbols, and test metrics from a bundle.',
  },
  {
    method: 'GET',
    path: '/api/v1/rules',
    mode: 'REST',
    description: 'Return all 8 formal deterministic verifier rule definitions and example catches.',
  },
  {
    method: 'GET',
    path: '/api/v1/runtime',
    mode: 'REST',
    description: 'Inspect live backend status, active LLM model, Ollama availability, and NVIDIA GPU telemetry.',
  },
];

function CopyCodeCard({
  id,
  title,
  subtitle,
  badge,
  icon: Icon,
  code,
  copiedId,
  onCopy,
}: {
  id: string;
  title: string;
  subtitle: string;
  badge: string;
  icon: typeof GitPullRequest;
  code: string;
  copiedId: string | null;
  onCopy: (id: string, text: string) => void;
}) {
  const isCopied = copiedId === id;
  return (
    <section className="overflow-hidden border-t border-[var(--vs-border)] pt-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-3">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] text-[var(--vs-muted)]">
            <Icon className="h-4 w-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-[14px] font-semibold text-[var(--vs-ink)]">{title}</h2>
              <span className="rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[var(--vs-muted)]">
                {badge}
              </span>
            </div>
            <p className="mt-0.5 text-[12px] text-[var(--vs-muted)]">{subtitle}</p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => onCopy(id, code)}
          className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3 text-[12px] font-medium text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]"
        >
          {isCopied ? (
            <>
              <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
              <span className="text-emerald-700 dark:text-emerald-400">Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3.5 w-3.5" />
              Copy
            </>
          )}
        </button>
      </div>

      <pre className="vs-code-surface thin-scroll-dark overflow-x-auto rounded-md border border-[var(--vs-code-border)] px-5 py-4 font-mono text-[12px] leading-relaxed">
        <code>{code}</code>
      </pre>
    </section>
  );
}

export function IntegrationsView({ runtime, repoId }: IntegrationsViewProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
    } catch {
      // Clipboard unavailable
    }
  };

  const isOnline = runtime?.status === 'ok';
  const gpuLabel = runtime?.gpu_name ? runtime.gpu_name : 'CPU / Mock Mode';
  const modelLabel = runtime?.llm_model ?? 'deterministic-mock';
  const baseUrl = 'http://127.0.0.1:8000';

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--vs-border)] pb-5">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight text-[var(--vs-ink)]">
            CI/CD &amp; CLI Integrations
          </h1>
          <p className="mt-1 text-[13px] text-[var(--vs-muted)]">
            Automate deterministic PR verification in GitHub Actions, local terminals, Docker, or
            REST/SSE clients for <span className="font-mono text-[var(--vs-ink)]">{repoId}</span>.
          </p>
        </div>
      </div>

      {/* 3 Copyable Setup Code Cards */}
      <div className="space-y-5">
        <CopyCodeCard
          id="gha"
          title="GitHub Actions PR Gate"
          subtitle="Runs zero-GPU deterministic claim verification on every pull request in <1s and fails closed on violations."
          badge=".github/workflows/verispec-pr-check.yml"
          icon={GitPullRequest}
          code={GITHUB_ACTIONS_YAML}
          copiedId={copiedId}
          onCopy={(id, text) => void handleCopy(id, text)}
        />

        <CopyCodeCard
          id="cli"
          title="Local CLI & Python SDK"
          subtitle="Verify claims directly from your terminal, run zero-GPU benchmarks, or launch the local API server."
          badge="verispec-cli"
          icon={Terminal}
          code={LOCAL_CLI_COMMANDS}
          copiedId={copiedId}
          onCopy={(id, text) => void handleCopy(id, text)}
        />

        <CopyCodeCard
          id="docker"
          title="Docker Compose (CPU & NVIDIA GPU)"
          subtitle="Single-host container deployment matching DEPLOYMENT.md with optional Ollama GPU overlay."
          badge="docker-compose.yml"
          icon={Container}
          code={DOCKER_COMPOSE_COMMANDS}
          copiedId={copiedId}
          onCopy={(id, text) => void handleCopy(id, text)}
        />
      </div>

      {/* Live Local REST & SSE API Reference */}
      <section className="overflow-hidden border-t border-[var(--vs-border)] pt-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] text-[var(--vs-muted)]">
              <Server className="h-4 w-4" aria-hidden="true" />
            </div>
            <div>
              <h2 className="text-[14px] font-semibold text-[var(--vs-ink)]">
                Live Local REST &amp; SSE API Reference
              </h2>
              <p className="mt-0.5 font-mono text-[11px] text-[var(--vs-subtle)]">
                Base URL: <span className="text-[var(--vs-ink)]">{baseUrl}</span>
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
            <span
              className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-medium ${
                isOnline
                  ? 'border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                  : 'border-amber-500/25 bg-amber-500/10 text-amber-800 dark:text-amber-300'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${isOnline ? 'bg-emerald-500' : 'bg-amber-500'}`}
              />
              {isOnline ? 'Online' : 'Offline'}
            </span>
            <span className="rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 py-0.5 text-[var(--vs-muted)]">
              {gpuLabel}
            </span>
            <span className="max-w-[200px] truncate rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 py-0.5 text-[var(--vs-muted)]">
              {modelLabel}
            </span>
          </div>
        </div>

        <div className="border-y border-[var(--vs-border)]">
          <div tabIndex={0} role="region" aria-label="API endpoints table" className="table-wrapper thin-scroll">
            <table className="vs-table">
              <thead>
                <tr>
                  <th>Method</th>
                  <th>Endpoint</th>
                  <th>Transport</th>
                  <th>Description</th>
                </tr>
              </thead>
              <tbody>
                {API_ENDPOINTS.map((ep) => (
                  <tr key={ep.path}>
                    <th className="whitespace-nowrap">
                      <span
                        className={`inline-flex rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                          ep.method === 'POST'
                            ? 'bg-blue-500/10 text-blue-700 dark:text-blue-300'
                            : 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                        }`}
                      >
                        {ep.method}
                      </span>
                    </th>
                    <td className="whitespace-nowrap font-mono text-[11.5px] font-medium text-[var(--vs-ink)]">
                      {ep.path}
                    </td>
                    <td className="whitespace-nowrap font-mono text-[10.5px] text-[var(--vs-subtle)]">
                      {ep.mode}
                    </td>
                    <td className="min-w-0 whitespace-normal break-words text-[12px] text-[var(--vs-muted)]">
                      {ep.description}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
