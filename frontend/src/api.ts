import type {
  AccountApiKeysResponse,
  AccountSessionsResponse,
  AdminAuditLogsResponse,
  AdminOverviewResponse,
  AdminSecurityPostureResponse,
  AdminUsersResponse,
  ArtifactBundle,
  AuditRunDetail,
  AuthMeResponse,
  AuthSessionResponse,
  AuthUser,
  BenchSummaryResponse,
  CEGISRequest,
  CreateApiKeyResponse,
  ExtractResponse,
  GitHubFetchRepoRequest,
  GitHubFetchRepoResponse,
  GitHubRepoRefsResponse,
  GitHubReposResponse,
  GitHubStatusResponse,
  HealthResponse,
  ParsePrResponse,
  RiskOverviewRequest,
  RiskOverviewResponse,
  RulesResponse,
  RunsListResponse,
  RuntimeInfo,
  ScanRepoResponse,
  SSEEventEnvelope,
  UnloadGpuResponse,
  UserRole,
  VerifyRequest,
  VerifyResponse,
} from './types';

import {
  IS_STATIC_DEMO,
  demoAccountApiKeys,
  demoAccountSessions,
  demoAdminAuditLogs,
  demoAdminOverview,
  demoAdminSecurityPosture,
  demoAdminUsers,
  demoGetAuthMe,
  demoGetBenchSummary,
  demoGetHealth,
  demoGetRules,
  demoGetRunDetail,
  demoGetRuns,
  demoGetRuntimeInfo,
  demoGithubRepoRefs,
  demoGithubRepos,
  demoGithubStatus,
  demoPostExtract,
  demoPostParsePr,
  demoPostRiskOverview,
  demoPostScanRepo,
  demoPostUnloadGpu,
  demoPostVerify,
  demoRejectStatic,
  demoStreamCEGIS,
} from './demo/staticDemoApi';

export { IS_STATIC_DEMO };

let memoryCsrfToken: string | null = null;

export function setCsrfToken(token: string | null): void {
  memoryCsrfToken = token && token.trim() ? token.trim() : null;
}

function readCsrfCookie(): string | null {
  if (typeof document === 'undefined') return null;
  const match = document.cookie.match(/(?:^|;\s*)verispec_csrf=([^;]+)/);
  if (!match?.[1]) return null;
  try {
    return decodeURIComponent(match[1]);
  } catch {
    return match[1];
  }
}

export function getCsrfToken(): string | null {
  return readCsrfCookie() || memoryCsrfToken;
}

async function apiFetch(input: string, init: RequestInit = {}): Promise<Response> {
  const method = (init.method ?? 'GET').toUpperCase();
  const headers = new Headers(init.headers ?? {});
  if (
    method === 'POST' ||
    method === 'PUT' ||
    method === 'PATCH' ||
    method === 'DELETE'
  ) {
    const csrf = getCsrfToken();
    if (csrf && !headers.has('X-CSRF-Token')) {
      headers.set('X-CSRF-Token', csrf);
    }
  }
  return fetch(input, {
    ...init,
    headers,
    credentials: 'include',
  });
}

async function readErrorMessage(resp: Response): Promise<string> {
  try {
    const body = await resp.json();
    if (typeof body?.detail === 'string') return body.detail;
    if (body?.detail) return JSON.stringify(body.detail);
  } catch {
    // ignore non-JSON body
  }
  return `HTTP ${resp.status} ${resp.statusText}`;
}

export async function getHealth(): Promise<HealthResponse> {
  if (IS_STATIC_DEMO) return demoGetHealth();
  const resp = await apiFetch('/health');
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function getRuntimeInfo(): Promise<RuntimeInfo> {
  if (IS_STATIC_DEMO) return demoGetRuntimeInfo();
  try {
    const resp = await apiFetch('/api/v1/runtime');
    if (resp.ok) {
      const data = await resp.json();
      const gpu = data?.gpu ?? {};
      const models: string[] = Array.isArray(data?.available_models)
        ? data.available_models.map((m: unknown) => String(m))
        : Array.isArray(data?.models)
          ? data.models.map((m: unknown) => String(m))
          : [];
      const currentModel = String(
        data?.llm_model ?? data?.active_model ?? data?.model ?? models[0] ?? 'deterministic-mock',
      );
      return {
        status: String(data?.status ?? 'ok'),
        version: String(data?.version ?? '0.1.0'),
        llm_mode: String(data?.llm_mode ?? data?.mode ?? 'mock'),
        llm_ready: Boolean(data?.llm_ready ?? true),
        llm_model: currentModel,
        risk_model: typeof data?.risk_model === 'string' ? data.risk_model : currentModel,
        llm_base_url: String(data?.llm_base_url ?? data?.base_url ?? ''),
        ollama_available:
          typeof data?.ollama_available === 'boolean'
            ? data.ollama_available
            : typeof data?.ollama_ready === 'boolean'
              ? data.ollama_ready
              : models.length > 0,
        available_models: models,
        keep_alive: typeof data?.keep_alive === 'string' ? data.keep_alive : undefined,
        loaded_models: Array.isArray(data?.loaded_models)
          ? data.loaded_models.map((m: unknown) => String(m))
          : [],
        gpu_name:
          typeof data?.gpu_name === 'string'
            ? data.gpu_name
            : typeof gpu?.name === 'string'
              ? gpu.name
              : null,
        vram_used_mb:
          typeof data?.vram_used_mb === 'number'
            ? data.vram_used_mb
            : typeof gpu?.vram_used_mb === 'number'
              ? gpu.vram_used_mb
              : null,
        vram_total_mb:
          typeof data?.vram_total_mb === 'number'
            ? data.vram_total_mb
            : typeof gpu?.vram_total_mb === 'number'
              ? gpu.vram_total_mb
              : null,
        gpu_util_pct:
          typeof data?.gpu_util_pct === 'number'
            ? data.gpu_util_pct
            : typeof gpu?.gpu_util_pct === 'number'
              ? gpu.gpu_util_pct
              : null,
        db_journal_mode: String(data?.db_journal_mode ?? 'wal'),
        source: 'runtime',
      };
    }
  } catch {
    // Fall through to /health
  }

  const health = await getHealth();
  return {
    status: health.status,
    version: health.version,
    llm_mode: health.llm_mode,
    llm_ready: health.llm_ready,
    llm_model: health.llm_model,
    llm_base_url: health.llm_base_url,
    ollama_available: health.llm_mode !== 'mock' && health.llm_ready,
    available_models:
      health.llm_model && health.llm_model !== 'deterministic-mock'
        ? [health.llm_model]
        : [],
    gpu_name: null,
    vram_used_mb: null,
    vram_total_mb: null,
    gpu_util_pct: null,
    db_journal_mode: health.db_journal_mode,
    source: 'health_fallback',
  };
}

export async function postUnloadGpu(): Promise<UnloadGpuResponse> {
  if (IS_STATIC_DEMO) return demoPostUnloadGpu();
  const resp = await apiFetch('/api/v1/runtime/unload', {
    method: 'POST',
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function getRules(): Promise<RulesResponse> {
  if (IS_STATIC_DEMO) return demoGetRules();
  const resp = await apiFetch('/api/v1/rules');
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function postExtract(bundle: ArtifactBundle): Promise<ExtractResponse> {
  if (IS_STATIC_DEMO) return demoPostExtract(bundle);
  const resp = await apiFetch('/api/v1/extract', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ bundle }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function postParsePr(prMarkdown: string, repoId?: string): Promise<ParsePrResponse> {
  if (IS_STATIC_DEMO) return demoPostParsePr(prMarkdown);
  const resp = await apiFetch('/api/v1/parse-pr', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      pr_markdown: prMarkdown,
      repo_id: repoId,
    }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function postScanRepo(
  repoPath: string,
  maxPythonFiles = 40,
): Promise<ScanRepoResponse> {
  if (IS_STATIC_DEMO) return demoPostScanRepo();
  const resp = await apiFetch('/api/v1/scan-repo', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      repo_path: repoPath,
      max_python_files: maxPythonFiles,
    }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function postVerify(req: VerifyRequest): Promise<VerifyResponse> {
  if (IS_STATIC_DEMO) return demoPostVerify(req);
  const resp = await apiFetch('/api/v1/verify', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function postRiskOverview(
  req: RiskOverviewRequest,
  signal?: AbortSignal,
): Promise<RiskOverviewResponse> {
  if (IS_STATIC_DEMO) return demoPostRiskOverview(req, signal);
  const resp = await apiFetch('/api/v1/risk-overview', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
    signal,
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function streamCEGIS(
  req: CEGISRequest,
  onEvent: (envelope: SSEEventEnvelope) => void,
  signal?: AbortSignal,
): Promise<void> {
  if (IS_STATIC_DEMO) return demoStreamCEGIS(req, onEvent, signal);
  const resp = await apiFetch('/api/v1/cegis/stream', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify(req),
    signal,
  });

  if (!resp.ok) {
    throw new Error(await readErrorMessage(resp));
  }
  if (!resp.body) {
    throw new Error('Streaming response body is unavailable.');
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const dispatchFrame = (rawFrame: string) => {
    const lines = rawFrame.split(/\r?\n/);
    let eventName = 'message';
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join('\n');
    const parsed = JSON.parse(rawData);

    if (
      eventName === 'slice' ||
      eventName === 'verify' ||
      eventName === 'counterexample' ||
      eventName === 'repair_round' ||
      eventName === 'done' ||
      eventName === 'error'
    ) {
      onEvent({ event: eventName, data: parsed } as SSEEventEnvelope);
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIdx = buffer.search(/\r?\n\r?\n/);
    while (sepIdx !== -1) {
      const frame = buffer.slice(0, sepIdx);
      const match = buffer.slice(sepIdx).match(/^\r?\n\r?\n/);
      buffer = buffer.slice(sepIdx + (match ? match[0].length : 2));
      if (frame.trim()) {
        dispatchFrame(frame);
      }
      sepIdx = buffer.search(/\r?\n\r?\n/);
    }
  }

  if (buffer.trim()) {
    dispatchFrame(buffer);
  }
}

export async function getBenchSummary(): Promise<BenchSummaryResponse> {
  if (IS_STATIC_DEMO) return demoGetBenchSummary();
  const resp = await apiFetch('/api/v1/bench/summary');
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function getRuns(limit = 100): Promise<RunsListResponse> {
  if (IS_STATIC_DEMO) return demoGetRuns();
  const resp = await apiFetch(`/api/v1/runs?limit=${encodeURIComponent(String(limit))}`);
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function getRunDetail(runId: string): Promise<AuditRunDetail> {
  if (IS_STATIC_DEMO) return demoGetRunDetail(runId);
  const resp = await apiFetch(`/api/v1/runs/${encodeURIComponent(runId)}`);
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

/* ---------- Auth API ---------- */

export async function getAuthMe(): Promise<AuthMeResponse> {
  if (IS_STATIC_DEMO) return demoGetAuthMe();
  const resp = await apiFetch('/api/v1/auth/me');
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  const data: AuthMeResponse = await resp.json();
  setCsrfToken(data.csrf_token ?? null);
  return data;
}

export async function postRegister(payload: {
  email: string;
  password: string;
  display_name?: string;
  org_name?: string;
}): Promise<AuthSessionResponse> {
  if (IS_STATIC_DEMO) return demoRejectStatic('Account registration');
  const resp = await apiFetch('/api/v1/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  const data: AuthSessionResponse = await resp.json();
  setCsrfToken(data.csrf_token ?? null);
  return data;
}

export async function postLogin(payload: {
  email: string;
  password: string;
}): Promise<AuthSessionResponse> {
  if (IS_STATIC_DEMO) return demoRejectStatic('Sign in');
  const resp = await apiFetch('/api/v1/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  const data: AuthSessionResponse = await resp.json();
  setCsrfToken(data.csrf_token ?? null);
  return data;
}

export async function postLogout(): Promise<{ ok: boolean }> {
  if (IS_STATIC_DEMO) {
    setCsrfToken(null);
    return { ok: true };
  }
  const resp = await apiFetch('/api/v1/auth/logout', { method: 'POST' });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  setCsrfToken(null);
  return resp.json();
}

/* ---------- Account API ---------- */

export async function getAccountSessions(): Promise<AccountSessionsResponse> {
  if (IS_STATIC_DEMO) return demoAccountSessions();
  const resp = await apiFetch('/api/v1/account/sessions');
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function deleteAccountSession(
  sessionId: string,
): Promise<{ ok: boolean; session_id: string }> {
  if (IS_STATIC_DEMO) return demoRejectStatic('Session management');
  const resp = await apiFetch(`/api/v1/account/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'DELETE',
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function getAccountApiKeys(): Promise<AccountApiKeysResponse> {
  if (IS_STATIC_DEMO) return demoAccountApiKeys();
  const resp = await apiFetch('/api/v1/account/api-keys');
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function postAccountApiKey(payload: {
  name: string;
  scopes?: string[];
}): Promise<CreateApiKeyResponse> {
  if (IS_STATIC_DEMO) return demoRejectStatic('API key creation');
  const resp = await apiFetch('/api/v1/account/api-keys', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function deleteAccountApiKey(
  keyId: string,
): Promise<{ ok: boolean; key_id: string }> {
  if (IS_STATIC_DEMO) return demoRejectStatic('API key revocation');
  const resp = await apiFetch(`/api/v1/account/api-keys/${encodeURIComponent(keyId)}`, {
    method: 'DELETE',
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function patchAccountProfile(payload: {
  display_name: string;
}): Promise<{ user: AuthUser }> {
  if (IS_STATIC_DEMO) return demoRejectStatic('Profile update');
  const resp = await apiFetch('/api/v1/account/profile', {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

/* ---------- GitHub Vault & Repos API ---------- */

export async function getGithubStatus(): Promise<GitHubStatusResponse> {
  if (IS_STATIC_DEMO) return demoGithubStatus();
  const resp = await apiFetch('/api/v1/github/status');
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function postGithubConnectPat(token: string): Promise<GitHubStatusResponse> {
  if (IS_STATIC_DEMO) return demoRejectStatic('GitHub PAT vault');
  const resp = await apiFetch('/api/v1/github/connect/pat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function deleteGithubDisconnect(): Promise<{ ok: boolean; disconnected: boolean }> {
  if (IS_STATIC_DEMO) return demoRejectStatic('GitHub disconnect');
  const resp = await apiFetch('/api/v1/github/disconnect', { method: 'DELETE' });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export function getGithubOAuthStart(): string {
  return '/api/v1/github/oauth/start';
}

export async function getGithubRepos(
  search = '',
  perPage = 100,
): Promise<GitHubReposResponse> {
  if (IS_STATIC_DEMO) return demoGithubRepos();
  const params = new URLSearchParams();
  if (search.trim()) params.set('search', search.trim());
  params.set('per_page', String(perPage));
  const resp = await apiFetch(`/api/v1/github/repos?${params.toString()}`);
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function getGithubRepoRefs(
  owner: string,
  repo: string,
): Promise<GitHubRepoRefsResponse> {
  if (IS_STATIC_DEMO) return demoGithubRepoRefs(owner, repo);
  const resp = await apiFetch(
    `/api/v1/github/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/refs`,
  );
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function postGithubFetchRepo(
  payload: GitHubFetchRepoRequest,
): Promise<GitHubFetchRepoResponse> {
  if (IS_STATIC_DEMO) return demoRejectStatic('GitHub repository fetch');
  const resp = await apiFetch('/api/v1/github/fetch-repo', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

/* ---------- Admin Console API ---------- */

export async function getAdminOverview(): Promise<AdminOverviewResponse> {
  if (IS_STATIC_DEMO) return demoAdminOverview();
  const resp = await apiFetch('/api/v1/admin/overview');
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function getAdminUsers(): Promise<AdminUsersResponse> {
  if (IS_STATIC_DEMO) return demoAdminUsers();
  const resp = await apiFetch('/api/v1/admin/users');
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function patchAdminUser(
  userId: string,
  payload: { role?: UserRole; is_active?: boolean },
): Promise<{ user: AuthUser }> {
  if (IS_STATIC_DEMO) return demoRejectStatic('Admin user update');
  const resp = await apiFetch(`/api/v1/admin/users/${encodeURIComponent(userId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function getAdminAuditLogs(params: {
  action?: string;
  status?: string;
  user_id?: string;
  limit?: number;
} = {}): Promise<AdminAuditLogsResponse> {
  if (IS_STATIC_DEMO) return demoAdminAuditLogs();
  const qs = new URLSearchParams();
  if (params.action?.trim()) qs.set('action', params.action.trim());
  if (params.status?.trim()) qs.set('status', params.status.trim());
  if (params.user_id?.trim()) qs.set('user_id', params.user_id.trim());
  if (params.limit) qs.set('limit', String(params.limit));
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  const resp = await apiFetch(`/api/v1/admin/audit-logs${suffix}`);
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}

export async function getAdminSecurityPosture(): Promise<AdminSecurityPostureResponse> {
  if (IS_STATIC_DEMO) return demoAdminSecurityPosture();
  const resp = await apiFetch('/api/v1/admin/security-posture');
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return resp.json();
}
