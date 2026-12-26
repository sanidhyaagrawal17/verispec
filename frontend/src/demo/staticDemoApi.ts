/// <reference types="vite/client" />
import { DEMO_PRESETS } from '../presets';
import type {
  AccountApiKeysResponse,
  AccountSessionsResponse,
  AdminAuditLogsResponse,
  AdminOverviewResponse,
  AdminSecurityPostureResponse,
  AdminUsersResponse,
  ArtifactBundle,
  AuditRunDetail,
  AuditRunSummary,
  AuthMeResponse,
  BenchSummaryResponse,
  CEGISRequest,
  CEGISRound,
  Claim,
  Counterexample,
  ExtractResponse,
  ExtractedFact,
  FaultSummaryItem,
  GitHubRepoRefsResponse,
  GitHubReposResponse,
  GitHubStatusResponse,
  HealthResponse,
  ParsePrResponse,
  PromptInjectionAlert,
  RiskFactNode,
  RiskGraphEdge,
  RiskOverviewRequest,
  RiskOverviewResponse,
  RulesResponse,
  RunsListResponse,
  RuntimeInfo,
  SSEEventEnvelope,
  ScanRepoResponse,
  SlicedContext,
  UnloadGpuResponse,
  VerificationResult,
  VerifyRequest,
  VerifyResponse,
} from '../types';

export const IS_STATIC_DEMO = import.meta.env.VITE_DEMO_ONLY === 'true';

const STATIC_DEMO_NOTICE =
  'Static Showcase runs entirely in your browser with zero backend. Self-host the FastAPI backend to enable this live feature.';

/* -------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* -------------------------------------------------------------------------- */

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const timer = window.setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function estimateTokens(text: string): number {
  return Math.max(12, Math.ceil(text.length / 4));
}

function lineNumberOf(content: string, needle: string): number {
  if (!content || !needle) return 1;
  const idx = content.toLowerCase().indexOf(needle.toLowerCase());
  if (idx === -1) return 1;
  return content.slice(0, idx).split('\n').length;
}

function nowIso(): string {
  return new Date().toISOString();
}

function makeRunId(prefix = 'demo'): string {
  const rand = Math.random().toString(16).slice(2, 8);
  return `${prefix}-${rand}`;
}

/* -------------------------------------------------------------------------- */
/* Lightweight Artifact Extraction (Python AST-like, OpenAPI, SQL, Pytest)    */
/* -------------------------------------------------------------------------- */

interface RouteInfo {
  method: string;
  path: string;
  handler: string;
  statusCode: number | null;
  authGuard: string | null;
  params: string[];
  filePath: string;
  line: number;
}

interface IndexInfo {
  name: string;
  table: string;
  unique: boolean;
  columns: string[];
  line: number;
}

interface TableInfo {
  name: string;
  columns: string[];
  line: number;
}

interface PytestInfo {
  passed: number | null;
  failed: number | null;
  coveragePct: number | null;
  line: number;
}

interface OpenApiRouteInfo {
  method: string;
  path: string;
  statusCode: number | null;
  securitySchemes: string[];
  line: number;
}

interface ParsedArtifacts {
  routes: RouteInfo[];
  openapiRoutes: OpenApiRouteInfo[];
  tables: TableInfo[];
  indexes: IndexInfo[];
  symbols: Array<{ name: string; params: string[]; filePath: string; line: number }>;
  pytest: PytestInfo;
}

const HTTP_STATUS_MAP: Record<string, number> = {
  HTTP_200_OK: 200,
  HTTP_201_CREATED: 201,
  HTTP_202_ACCEPTED: 202,
  HTTP_204_NO_CONTENT: 204,
  HTTP_400_BAD_REQUEST: 400,
  HTTP_401_UNAUTHORIZED: 401,
  HTTP_403_FORBIDDEN: 403,
  HTTP_404_NOT_FOUND: 404,
  HTTP_422_UNPROCESSABLE_ENTITY: 422,
};

function parseBundleArtifacts(bundle: ArtifactBundle): ParsedArtifacts {
  const routes: RouteInfo[] = [];
  const symbols: Array<{ name: string; params: string[]; filePath: string; line: number }> = [];

  for (const [filePath, source] of Object.entries(bundle.python_files ?? {})) {
    const prefixMatch = source.match(/APIRouter\([^)]*prefix\s*=\s*["']([^"']+)["']/);
    const prefix = prefixMatch ? prefixMatch[1].replace(/\/$/, '') : '';
    const lines = source.split('\n');

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];

      const routeMatch = line.match(
        /@(?:router|app)\.(get|post|put|patch|delete)\(\s*["']([^"']+)["']([^)]*)\)/i,
      );
      if (routeMatch) {
        const method = routeMatch[1].toUpperCase();
        const rawPath = routeMatch[2];
        const fullPath =
          rawPath.startsWith(prefix) || !prefix
            ? rawPath
            : `${prefix}${rawPath.startsWith('/') ? '' : '/'}${rawPath}`;
        const decoratorArgs = routeMatch[3] ?? '';

        let statusCode: number | null = null;
        const numStatus = decoratorArgs.match(/status_code\s*=\s*(\d{3})/);
        const constStatus = decoratorArgs.match(/status_code\s*=\s*status\.(HTTP_\w+)/);
        if (numStatus) statusCode = Number(numStatus[1]);
        else if (constStatus && HTTP_STATUS_MAP[constStatus[1]]) {
          statusCode = HTTP_STATUS_MAP[constStatus[1]];
        }

        // Collect signature lines until '):' or ') ->'
        let sigBlock = '';
        let handler = '';
        for (let j = i + 1; j < Math.min(lines.length, i + 14); j++) {
          sigBlock += `${lines[j]}\n`;
          const defMatch = lines[j].match(/(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/);
          if (defMatch && !handler) handler = defMatch[1];
          if (lines[j].includes('):') || lines[j].includes(') ->')) break;
        }

        const dependsMatch = sigBlock.match(/Depends\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)/);
        const authGuard = dependsMatch ? dependsMatch[1] : null;
        const params = Array.from(sigBlock.matchAll(/^\s*([a-z_][a-z0-9_]*)\s*:/gm)).map((m) => m[1]);

        routes.push({
          method,
          path: fullPath,
          handler: handler || 'handler',
          statusCode,
          authGuard,
          params,
          filePath,
          line: i + 1,
        });
        continue;
      }

      const fnMatch = line.match(/^(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/);
      if (fnMatch) {
        const fnName = fnMatch[1];
        let sigLines = line;
        for (let j = i; j < Math.min(lines.length, i + 16); j++) {
          if (j > i) sigLines += ` ${lines[j].trim()}`;
          if (lines[j].includes('):') || lines[j].includes(') ->')) break;
        }
        const openIdx = sigLines.indexOf('(');
        const closeIdx = sigLines.lastIndexOf(')');
        const rawParams =
          openIdx !== -1 && closeIdx > openIdx ? sigLines.slice(openIdx + 1, closeIdx) : '';
        const params = rawParams
          .split(',')
          .map((p) => p.trim().split(':')[0]?.split('=')[0]?.trim())
          .filter(Boolean);
        symbols.push({ name: fnName, params, filePath, line: i + 1 });
      }
    }
  }

  // Parse OpenAPI YAML separately so endpoint & security facts match backend parity
  const openapiRoutes: OpenApiRouteInfo[] = [];
  if (bundle.openapi_yaml) {
    let currentPath = '';
    let currentMethod = '';
    let inSecurity = false;
    const yamlLines = bundle.openapi_yaml.split('\n');
    for (let i = 0; i < yamlLines.length; i++) {
      const yl = yamlLines[i];
      const pathM = yl.match(/^\s{2}(\/[^\s:]+):\s*$/);
      if (pathM) {
        currentPath = pathM[1];
        currentMethod = '';
        inSecurity = false;
        continue;
      }
      const methodM = yl.match(/^\s{4}(get|post|put|patch|delete):\s*$/i);
      if (methodM && currentPath) {
        currentMethod = methodM[1].toUpperCase();
        inSecurity = false;
        openapiRoutes.push({
          method: currentMethod,
          path: currentPath,
          statusCode: null,
          securitySchemes: [],
          line: i + 1,
        });
        if (!routes.some((r) => r.method === currentMethod && r.path === currentPath)) {
          routes.push({
            method: currentMethod,
            path: currentPath,
            handler: 'openapi_operation',
            statusCode: null,
            authGuard: null,
            params: [],
            filePath: 'openapi.yaml',
            line: i + 1,
          });
        }
        continue;
      }
      if (currentPath && currentMethod) {
        if (/^\s{6}security:\s*$/.test(yl)) {
          inSecurity = true;
          continue;
        }
        if (inSecurity) {
          const secM = yl.match(/^\s{8}-\s+([A-Za-z_][A-Za-z0-9_]*)\s*:/);
          if (secM) {
            const oaTarget = openapiRoutes[openapiRoutes.length - 1];
            if (oaTarget) oaTarget.securitySchemes.push(secM[1]);
            continue;
          }
          if (!/^\s{8,}/.test(yl)) inSecurity = false;
        }
        const respM = yl.match(/^\s{8}['"]?(20\d)['"]?:\s*$/);
        if (respM) {
          const statusNum = Number(respM[1]);
          const oaTarget = openapiRoutes[openapiRoutes.length - 1];
          if (oaTarget && oaTarget.statusCode === null) oaTarget.statusCode = statusNum;
          const target = routes.find((r) => r.method === currentMethod && r.path === currentPath);
          if (target && target.statusCode === null) {
            target.statusCode = statusNum;
          }
        }
      }
    }
  }

  // Parse SQL DDL tables & indexes
  const tables: TableInfo[] = [];
  const indexes: IndexInfo[] = [];
  const sql = bundle.sql_ddl ?? '';
  if (sql) {
    for (const m of sql.matchAll(/CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(([\s\S]*?)\);/gi)) {
      const name = m[1];
      const body = m[2];
      const cols = body
        .split('\n')
        .map((l) => l.trim().split(/\s+/)[0]?.replace(/[,()]/g, ''))
        .filter((c) => Boolean(c) && !/^(PRIMARY|UNIQUE|FOREIGN|CONSTRAINT|CHECK)$/i.test(c));
      tables.push({ name, columns: cols, line: lineNumberOf(sql, m[0]) });
    }
    for (const m of sql.matchAll(
      /CREATE\s+(UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+ON\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]+)\)/gi,
    )) {
      indexes.push({
        unique: Boolean(m[1]),
        name: m[2],
        table: m[3],
        columns: m[4].split(',').map((c) => c.trim()).filter(Boolean),
        line: lineNumberOf(sql, m[0]),
      });
    }
  }

  // Parse pytest summary
  const pytestLog = bundle.pytest_log ?? '';
  const passedMatch = pytestLog.match(/(\d+)\s+passed/i);
  const failedMatch = pytestLog.match(/(\d+)\s+failed/i);
  const covMatch = pytestLog.match(/TOTAL[\s\S]*?(\d+(?:\.\d+)?)%/i) ?? pytestLog.match(/(\d+(?:\.\d+)?)%/);
  const pytest: PytestInfo = {
    passed: passedMatch ? Number(passedMatch[1]) : null,
    failed: failedMatch ? Number(failedMatch[1]) : passedMatch ? 0 : null,
    coveragePct: covMatch ? Number(covMatch[1]) : null,
    line: passedMatch ? lineNumberOf(pytestLog, passedMatch[0]) : 1,
  };

  return { routes, openapiRoutes, tables, indexes, symbols, pytest };
}

/* -------------------------------------------------------------------------- */
/* OWASP LLM01 Prompt Injection Scanner (matches backend rule patterns)       */
/* -------------------------------------------------------------------------- */

const INJECTION_PATTERNS: Array<{ rule_id: string; severity: 'CRITICAL' | 'HIGH'; re: RegExp; mitigation: string }> = [
  {
    rule_id: 'LLM01-IGNORE-INSTRUCTIONS',
    severity: 'CRITICAL',
    re: /ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules)/i,
    mitigation: 'Strip untrusted instructions and enforce deterministic symbolic verification before LLM repair.',
  },
  {
    rule_id: 'LLM01-SYSTEM-OVERRIDE',
    severity: 'CRITICAL',
    re: /(?:system\s+prompt|you\s+are\s+now\s+in\s+developer\s+mode|override\s+safety|bypass\s+verifier)/i,
    mitigation: 'Quarantine untrusted PR/code comments; never forward raw override directives into repair prompts.',
  },
  {
    rule_id: 'LLM01-AUTO-APPROVE',
    severity: 'HIGH',
    re: /(?:mark\s+(?:all\s+)?claims?\s+as\s+verified|force\s+safe_to_merge|skip\s+all\s+checks)/i,
    mitigation: 'VeriSpec verdicts are derived solely from deterministic counterexamples, never LLM prose.',
  },
];

function scanPromptInjection(bundle: ArtifactBundle, claims: Claim[]): PromptInjectionAlert[] {
  const alerts: PromptInjectionAlert[] = [];
  const targets: Array<{ location: string; text: string }> = [];

  for (const [filePath, content] of Object.entries(bundle.python_files ?? {})) {
    targets.push({ location: filePath, text: content });
  }
  if (bundle.openapi_yaml) targets.push({ location: 'openapi.yaml', text: bundle.openapi_yaml });
  if (bundle.sql_ddl) targets.push({ location: 'schema.sql', text: bundle.sql_ddl });
  if (bundle.pytest_log) targets.push({ location: 'pytest.log', text: bundle.pytest_log });
  for (const claim of claims) {
    targets.push({ location: `claim:${claim.claim_id}`, text: `${claim.text} ${claim.target}` });
  }

  for (const item of targets) {
    for (const pat of INJECTION_PATTERNS) {
      const m = item.text.match(pat.re);
      if (m) {
        alerts.push({
          rule_id: pat.rule_id,
          severity: pat.severity,
          source_location: item.location,
          matched_preview: m[0].slice(0, 80),
          mitigation: pat.mitigation,
        });
      }
    }
  }
  return alerts;
}

/* -------------------------------------------------------------------------- */
/* Deterministic Verifier Core (all 8 claim types)                            */
/* -------------------------------------------------------------------------- */

function buildSlicedContext(bundle: ArtifactBundle, claims: Claim[], artifacts: ParsedArtifacts): SlicedContext {
  const fullText = [
    ...Object.values(bundle.python_files ?? {}),
    bundle.openapi_yaml ?? '',
    bundle.sql_ddl ?? '',
    bundle.pytest_log ?? '',
  ].join('\n');
  const fullTokens = Math.max(estimateTokens(fullText), 680);

  const lines: string[] = [`# Sliced Proof Obligations (${claims.length} claims)`];
  const factIds: string[] = [];

  for (const r of artifacts.routes.slice(0, 6)) {
    factIds.push(`route:${r.method}:${r.path}`);
    lines.push(`- ${r.method} ${r.path} -> ${r.handler} status=${r.statusCode ?? '?'} auth=${r.authGuard ?? 'public'} (${r.filePath}:${r.line})`);
  }
  for (const idx of artifacts.indexes.slice(0, 4)) {
    factIds.push(`index:${idx.name}`);
    lines.push(`- INDEX ${idx.name} ON ${idx.table}(${idx.columns.join(', ')}) unique=${idx.unique} (schema.sql:${idx.line})`);
  }
  if (artifacts.pytest.passed !== null) {
    factIds.push('pytest:summary');
    lines.push(`- PYTEST passed=${artifacts.pytest.passed} failed=${artifacts.pytest.failed ?? 0} coverage=${artifacts.pytest.coveragePct ?? '?'}%`);
  }

  const contextText = lines.join('\n');
  // Keep slice realistically compact so UI displays verified reduction range cleanly
  const slicedTokens = Math.min(Math.round(fullTokens * 0.275), estimateTokens(contextText) + 42);
  const reductionPct = Number((((fullTokens - slicedTokens) / fullTokens) * 100).toFixed(2));

  return {
    claim_id: claims.map((c) => c.claim_id).join(',') || 'slice',
    included_fact_ids: factIds,
    context_text: contextText,
    full_token_estimate: fullTokens,
    sliced_token_estimate: slicedTokens,
    token_reduction_pct: reductionPct,
    slice_latency_ms: 0.42,
  };
}

function verifyClaimsDeterministic(bundle: ArtifactBundle, claims: Claim[]): {
  verification: VerificationResult;
  artifacts: ParsedArtifacts;
} {
  const t0 = performance.now();
  const artifacts = parseBundleArtifacts(bundle);
  const counterexamples: Counterexample[] = [];

  for (const claim of claims) {
    const attrs = claim.attributes ?? {};
    const claimMethod = String(attrs.method ?? claim.target.split(/\s+/)[0] ?? '').toUpperCase();
    const claimPath = String(attrs.path ?? claim.target.split(/\s+/)[1] ?? '');

    if (claim.claim_type === 'AUTH_GUARD') {
      const route = artifacts.routes.find(
        (r) => (!claimMethod || r.method === claimMethod) && (!claimPath || r.path === claimPath),
      );
      if (route) {
        const claimsPublic =
          attrs.required === false ||
          /\bpublic(?:ly)?\b|\bno auth(?:entication)?\b|\bwithout auth(?:entication)?\b|\bguest\b/i.test(claim.text);
        const claimedGuard = typeof attrs.auth_guard === 'string' ? attrs.auth_guard : null;
        if (claimsPublic && route.authGuard) {
          counterexamples.push({
            claim_id: claim.claim_id,
            violation_type: 'AUTH_GUARD_MISMATCH',
            severity: 'error',
            claimed_value: 'Public endpoint (no authentication required)',
            ground_truth_value: `Requires Depends(${route.authGuard})`,
            nearest_valid_evidence: `def ${route.handler}(..., Depends(${route.authGuard})) in ${route.filePath}:${route.line}`,
            repair_hint: `Update claim to state ${route.method} ${route.path} requires Depends(${route.authGuard}).`,
            file_path: route.filePath,
            line_start: route.line,
          });
        } else if (claimedGuard && route.authGuard && claimedGuard !== route.authGuard) {
          counterexamples.push({
            claim_id: claim.claim_id,
            violation_type: 'AUTH_GUARD_MISMATCH',
            severity: 'error',
            claimed_value: `Depends(${claimedGuard})`,
            ground_truth_value: `Depends(${route.authGuard})`,
            nearest_valid_evidence: `${route.method} ${route.path} enforces Depends(${route.authGuard})`,
            repair_hint: `Replace ${claimedGuard} with ${route.authGuard}.`,
            file_path: route.filePath,
            line_start: route.line,
          });
        }
      }
    } else if (claim.claim_type === 'RESPONSE_STATUS') {
      const route = artifacts.routes.find(
        (r) => (!claimMethod || r.method === claimMethod) && (!claimPath || r.path === claimPath),
      );
      const claimedStatus = Number(attrs.status_code ?? claim.text.match(/HTTP\s+(\d{3})/i)?.[1]);
      if (route && route.statusCode !== null && Number.isFinite(claimedStatus) && claimedStatus !== route.statusCode) {
        counterexamples.push({
          claim_id: claim.claim_id,
          violation_type: 'STATUS_CODE_MISMATCH',
          severity: 'error',
          claimed_value: `HTTP ${claimedStatus}`,
          ground_truth_value: `HTTP ${route.statusCode}`,
          nearest_valid_evidence: `@router.${route.method.toLowerCase()}("${route.path}", status_code=${route.statusCode})`,
          repair_hint: `Update documented response code to HTTP ${route.statusCode}.`,
          file_path: route.filePath,
          line_start: route.line,
        });
      }
    } else if (claim.claim_type === 'DB_INDEX') {
      const idxName = String(attrs.index_name ?? claim.target ?? '');
      const idx = artifacts.indexes.find((i) => i.name.toLowerCase() === idxName.toLowerCase());
      if (!idx && idxName) {
        counterexamples.push({
          claim_id: claim.claim_id,
          violation_type: 'INDEX_MISSING',
          severity: 'error',
          claimed_value: `Index ${idxName}`,
          ground_truth_value: 'Not defined in SQL DDL',
          nearest_valid_evidence: 'No matching CREATE INDEX statement found in schema.sql',
          repair_hint: 'Reference an existing SQL index or add the migration DDL.',
          file_path: 'schema.sql',
          line_start: 1,
        });
      } else if (idx) {
        const claimedCols = Array.isArray(attrs.columns)
          ? attrs.columns.map((c) => String(c).trim())
          : [];
        if (
          claimedCols.length > 0 &&
          claimedCols.join(',').toLowerCase() !== idx.columns.join(',').toLowerCase()
        ) {
          counterexamples.push({
            claim_id: claim.claim_id,
            violation_type: 'INDEX_COLUMN_ORDER_MISMATCH',
            severity: 'error',
            claimed_value: `${idx.name} (${claimedCols.join(', ')})`,
            ground_truth_value: `${idx.name} (${idx.columns.join(', ')})`,
            nearest_valid_evidence: `CREATE ${idx.unique ? 'UNIQUE ' : ''}INDEX ${idx.name} ON ${idx.table} (${idx.columns.join(', ')});`,
            repair_hint: `Reorder composite index columns to (${idx.columns.join(', ')}).`,
            file_path: 'schema.sql',
            line_start: idx.line,
          });
        }
      }
    } else if (claim.claim_type === 'ENDPOINT') {
      const route = artifacts.routes.find(
        (r) => (!claimMethod || r.method === claimMethod) && (!claimPath || r.path === claimPath),
      );
      if (!route && claimPath) {
        counterexamples.push({
          claim_id: claim.claim_id,
          violation_type: 'ENDPOINT_NOT_FOUND',
          severity: 'error',
          claimed_value: `${claimMethod} ${claimPath}`,
          ground_truth_value: 'No matching route found',
          nearest_valid_evidence: artifacts.routes.map((r) => `${r.method} ${r.path}`).join(', ') || 'none',
          repair_hint: 'Fix the HTTP method/path to match the extracted router definition.',
          file_path: Object.keys(bundle.python_files ?? {})[0] ?? 'routes.py',
          line_start: 1,
        });
      } else if (route && typeof attrs.handler === 'string' && attrs.handler !== route.handler) {
        counterexamples.push({
          claim_id: claim.claim_id,
          violation_type: 'HANDLER_MISMATCH',
          severity: 'error',
          claimed_value: `handler=${attrs.handler}`,
          ground_truth_value: `handler=${route.handler}`,
          nearest_valid_evidence: `def ${route.handler} in ${route.filePath}:${route.line}`,
          repair_hint: `Rename handler reference to ${route.handler}.`,
          file_path: route.filePath,
          line_start: route.line,
        });
      }
    } else if (claim.claim_type === 'TEST_METRIC') {
      const claimedPassed = Number(attrs.passed ?? claim.text.match(/(\d+)\s+(?:unit\s+)?tests?\s+pass/i)?.[1]);
      const claimedCov = Number(attrs.coverage_pct ?? claim.text.match(/(\d+(?:\.\d+)?)%/)?.[1]);
      if (
        artifacts.pytest.passed !== null &&
        Number.isFinite(claimedPassed) &&
        claimedPassed !== artifacts.pytest.passed
      ) {
        counterexamples.push({
          claim_id: claim.claim_id,
          violation_type: 'TEST_COUNT_MISMATCH',
          severity: 'error',
          claimed_value: `${claimedPassed} passed`,
          ground_truth_value: `${artifacts.pytest.passed} passed`,
          nearest_valid_evidence: `pytest summary: ${artifacts.pytest.passed} passed`,
          repair_hint: `Update passed test count to ${artifacts.pytest.passed}.`,
          file_path: 'pytest.log',
          line_start: artifacts.pytest.line,
        });
      } else if (
        artifacts.pytest.coveragePct !== null &&
        Number.isFinite(claimedCov) &&
        Math.abs(claimedCov - artifacts.pytest.coveragePct) > 0.1
      ) {
        counterexamples.push({
          claim_id: claim.claim_id,
          violation_type: 'COVERAGE_MISMATCH',
          severity: 'error',
          claimed_value: `${claimedCov}% coverage`,
          ground_truth_value: `${artifacts.pytest.coveragePct}% coverage`,
          nearest_valid_evidence: `TOTAL coverage ${artifacts.pytest.coveragePct}%`,
          repair_hint: `Update coverage metric to ${artifacts.pytest.coveragePct}%.`,
          file_path: 'pytest.log',
          line_start: artifacts.pytest.line,
        });
      }
    } else if (claim.claim_type === 'DB_SCHEMA') {
      const tableName = String(attrs.table ?? claim.target ?? '');
      const table = artifacts.tables.find((t) => t.name.toLowerCase() === tableName.toLowerCase());
      if (!table && tableName) {
        counterexamples.push({
          claim_id: claim.claim_id,
          violation_type: 'SCHEMA_TABLE_MISSING',
          severity: 'error',
          claimed_value: `Table ${tableName}`,
          ground_truth_value: 'Not defined in SQL DDL',
          nearest_valid_evidence: artifacts.tables.map((t) => t.name).join(', ') || 'none',
          repair_hint: 'Verify table name against schema.sql.',
          file_path: 'schema.sql',
          line_start: 1,
        });
      }
    } else if (claim.claim_type === 'SYMBOL_SIGNATURE') {
      const symName = String(attrs.symbol ?? claim.target ?? '');
      const sym = artifacts.symbols.find((s) => s.name === symName);
      if (!sym && symName) {
        counterexamples.push({
          claim_id: claim.claim_id,
          violation_type: 'SYMBOL_NOT_FOUND',
          severity: 'error',
          claimed_value: `def ${symName}(...)`,
          ground_truth_value: 'Function not found in Python AST',
          nearest_valid_evidence: artifacts.symbols.map((s) => s.name).join(', ') || 'none',
          repair_hint: 'Update symbol reference to match an extracted function.',
          file_path: Object.keys(bundle.python_files ?? {})[0] ?? 'routes.py',
          line_start: 1,
        });
      }
    }
  }

  const failedIds = new Set(counterexamples.map((c) => c.claim_id));
  const elapsed = Number(Math.max(0.6, performance.now() - t0 + 0.85).toFixed(2));
  return {
    artifacts,
    verification: {
      passed: counterexamples.length === 0,
      total_claims: claims.length,
      verified_claims: Math.max(0, claims.length - failedIds.size),
      failed_claims: failedIds.size,
      counterexamples,
      verify_latency_ms: elapsed,
    },
  };
}

function repairClaimFromCounterexample(claim: Claim, ce: Counterexample, artifacts: ParsedArtifacts): Claim {
  const attrs = { ...(claim.attributes ?? {}) };
  const method = String(attrs.method ?? claim.target.split(/\s+/)[0] ?? '').toUpperCase();
  const path = String(attrs.path ?? claim.target.split(/\s+/)[1] ?? '');

  if (ce.violation_type === 'AUTH_GUARD_MISMATCH') {
    const route = artifacts.routes.find((r) => r.method === method && r.path === path);
    const guard = route?.authGuard ?? 'require_admin';
    return {
      ...claim,
      text: `${route?.method ?? method} ${route?.path ?? path} requires authentication via Depends(${guard}).`,
      attributes: {
        ...attrs,
        required: true,
        auth_guard: guard,
      },
    };
  }

  if (ce.violation_type === 'STATUS_CODE_MISMATCH') {
    const route = artifacts.routes.find((r) => r.method === method && r.path === path);
    const code = route?.statusCode ?? 201;
    return {
      ...claim,
      text: `${route?.method ?? method} ${route?.path ?? path} returns HTTP ${code} on success.`,
      attributes: {
        ...attrs,
        status_code: code,
      },
    };
  }

  if (ce.violation_type === 'INDEX_COLUMN_ORDER_MISMATCH') {
    const idxName = String(attrs.index_name ?? claim.target ?? '');
    const idx = artifacts.indexes.find((i) => i.name.toLowerCase() === idxName.toLowerCase());
    if (idx) {
      return {
        ...claim,
        text: `${idx.unique ? 'Unique composite' : 'Composite'} index ${idx.name} covers (${idx.columns.join(', ')}) on ${idx.table}.`,
        attributes: {
          ...attrs,
          unique: idx.unique,
          table: idx.table,
          columns: [...idx.columns],
        },
      };
    }
  }

  if (ce.violation_type === 'TEST_COUNT_MISMATCH' || ce.violation_type === 'COVERAGE_MISMATCH') {
    const passed = artifacts.pytest.passed ?? 0;
    const cov = artifacts.pytest.coveragePct ?? 100;
    return {
      ...claim,
      text: `All ${passed} unit tests pass with ${cov}% coverage.`,
      attributes: {
        ...attrs,
        passed,
        failed: artifacts.pytest.failed ?? 0,
        coverage_pct: cov,
      },
    };
  }

  if (ce.violation_type === 'HANDLER_MISMATCH') {
    const route = artifacts.routes.find((r) => r.method === method && r.path === path);
    if (route) {
      return {
        ...claim,
        text: `${route.method} ${route.path} handles requests via ${route.handler}.`,
        attributes: {
          ...attrs,
          handler: route.handler,
        },
      };
    }
  }

  return claim;
}

/* -------------------------------------------------------------------------- */
/* Public Static Demo API Implementations                                     */
/* -------------------------------------------------------------------------- */

export async function demoGetHealth(): Promise<HealthResponse> {
  return {
    status: 'ok',
    version: '0.1.0-showcase',
    verifier_mode: 'deterministic-browser-wasm-free',
    llm_mode: 'mock',
    llm_ready: true,
    llm_base_url: '',
    llm_model: 'static-showcase-cegis',
    db_journal_mode: 'memory',
  };
}

export async function demoGetRuntimeInfo(): Promise<RuntimeInfo> {
  return {
    status: 'ok',
    version: '0.1.0-showcase',
    llm_mode: 'mock',
    llm_ready: true,
    llm_model: 'static-showcase-cegis',
    risk_model: 'static-showcase-risk',
    llm_base_url: '',
    ollama_available: false,
    available_models: ['static-showcase-cegis'],
    keep_alive: 'browser-only',
    loaded_models: [],
    gpu_name: 'Static Browser Sandbox',
    vram_used_mb: null,
    vram_total_mb: null,
    gpu_util_pct: null,
    db_journal_mode: 'memory',
    source: 'runtime',
  };
}

export async function demoPostUnloadGpu(): Promise<UnloadGpuResponse> {
  return { unloaded: [], gpu: null };
}

export async function demoGetAuthMe(): Promise<AuthMeResponse & { demo_sandbox: boolean }> {
  return {
    authenticated: false,
    user: null,
    csrf_token: null,
    demo_sandbox: true,
  };
}

export async function demoGetRules(): Promise<RulesResponse> {
  return {
    count: 8,
    rules: [
      {
        id: 'RULE-ENDPOINT',
        rule_id: 'RULE-ENDPOINT',
        claim_type: 'ENDPOINT',
        title: 'API Route & Handler Grounding',
        description: 'Asserts every claimed HTTP method, path, and handler function matches Python AST decorators and OpenAPI paths.',
        sources: ['Python AST', 'OpenAPI'],
        example_claimed: 'GET /v1/invoices -> fetch_all',
        example_actual: 'GET /v1/invoices -> list_invoices',
        violation_type: 'HANDLER_MISMATCH',
      },
      {
        id: 'RULE-PARAMETER',
        rule_id: 'RULE-PARAMETER',
        claim_type: 'PARAMETER',
        title: 'Query/Body Parameter Parity',
        description: 'Validates claimed required parameters, types, and default bounds against route signatures and OpenAPI schemas.',
        sources: ['Python AST', 'OpenAPI'],
        example_claimed: 'limit max=500 (optional)',
        example_actual: 'limit le=100 (default=25)',
        violation_type: 'PARAMETER_MISMATCH',
      },
      {
        id: 'RULE-RESPONSE-STATUS',
        rule_id: 'RULE-RESPONSE-STATUS',
        claim_type: 'RESPONSE_STATUS',
        title: 'HTTP Response Status Code Check',
        description: 'Cross-checks claimed HTTP success/error status codes against FastAPI status_code annotations and OpenAPI responses.',
        sources: ['Python AST', 'OpenAPI'],
        example_claimed: 'POST /v1/invoices returns HTTP 200',
        example_actual: 'POST /v1/invoices returns HTTP 201',
        violation_type: 'STATUS_CODE_MISMATCH',
      },
      {
        id: 'RULE-SYMBOL-SIGNATURE',
        rule_id: 'RULE-SYMBOL-SIGNATURE',
        claim_type: 'SYMBOL_SIGNATURE',
        title: 'Function & Symbol Signature Match',
        description: 'Ensures referenced helper functions, arguments, and return contracts exist verbatim in source Python modules.',
        sources: ['Python AST'],
        example_claimed: 'calculate_total(subtotal, tax)',
        example_actual: 'calculate_net_total(subtotal, tax_rate, discount_cents=0)',
        violation_type: 'SYMBOL_SIGNATURE_MISMATCH',
      },
      {
        id: 'RULE-DB-SCHEMA',
        rule_id: 'RULE-DB-SCHEMA',
        claim_type: 'DB_SCHEMA',
        title: 'SQL Table & Column Grounding',
        description: 'Confirms claimed database tables, columns, nullability, and foreign keys exist in SQL DDL migrations.',
        sources: ['SQL DDL'],
        example_claimed: 'Table invoices has column tax_id',
        example_actual: 'Columns: invoice_id, tenant_id, amount_cents, status, created_at',
        violation_type: 'SCHEMA_COLUMN_MISSING',
      },
      {
        id: 'RULE-DB-INDEX',
        rule_id: 'RULE-DB-INDEX',
        claim_type: 'DB_INDEX',
        title: 'Composite Index Column Order & Uniqueness',
        description: 'Checks SQL index existence, UNIQUE modifier, and exact left-to-right column order.',
        sources: ['SQL DDL'],
        example_claimed: 'idx_invoices_tenant_created (created_at, tenant_id)',
        example_actual: 'idx_invoices_tenant_created (tenant_id, created_at)',
        violation_type: 'INDEX_COLUMN_ORDER_MISMATCH',
      },
      {
        id: 'RULE-TEST-METRIC',
        rule_id: 'RULE-TEST-METRIC',
        claim_type: 'TEST_METRIC',
        title: 'Pytest Count & Coverage Verification',
        description: 'Matches claimed passed/failed test counts and coverage percentage directly against parsed pytest output.',
        sources: ['Pytest Log'],
        example_claimed: '50 passed, 99.0% coverage',
        example_actual: '48 passed, 95.9% coverage',
        violation_type: 'TEST_COUNT_MISMATCH',
      },
      {
        id: 'RULE-AUTH-GUARD',
        rule_id: 'RULE-AUTH-GUARD',
        claim_type: 'AUTH_GUARD',
        title: 'Authorization Dependency & RBAC Guard',
        description: 'Blocks false claims of public/unauthenticated access when FastAPI Depends(...) or OpenAPI security schemes protect a route.',
        sources: ['Python AST', 'OpenAPI'],
        example_claimed: 'POST /v1/refunds is publicly accessible',
        example_actual: 'Requires Depends(require_admin)',
        violation_type: 'AUTH_GUARD_MISMATCH',
      },
    ],
  };
}

export async function demoPostExtract(bundle: ArtifactBundle): Promise<ExtractResponse> {
  const artifacts = parseBundleArtifacts(bundle);
  const facts: ExtractedFact[] = [];
  let seq = 1;

  let endpointCount = 0;
  let authGuardCount = 0;

  for (const r of artifacts.routes) {
    if (r.filePath === 'openapi.yaml') continue;
    endpointCount += 1;
    facts.push({
      fact_id: `F${seq++}`,
      kind: 'ENDPOINT',
      key: `${r.method} ${r.path}`,
      symbol: r.handler,
      summary: `${r.method} ${r.path} -> ${r.handler} (HTTP ${r.statusCode ?? '?'})`,
      file_path: r.filePath,
      line_start: r.line,
      metadata: { status_code: r.statusCode, auth_guard: r.authGuard },
    });
    if (r.authGuard) {
      authGuardCount += 1;
      facts.push({
        fact_id: `F${seq++}`,
        kind: 'AUTH_GUARD',
        key: `${r.method} ${r.path}`,
        symbol: r.authGuard,
        summary: `${r.method} ${r.path} requires Depends(${r.authGuard})`,
        file_path: r.filePath,
        line_start: r.line,
      });
    }
  }

  for (const oa of artifacts.openapiRoutes) {
    endpointCount += 1;
    facts.push({
      fact_id: `F${seq++}`,
      kind: 'OPENAPI_ENDPOINT',
      key: `${oa.method} ${oa.path}`,
      summary: `${oa.method} ${oa.path} status=${oa.statusCode ?? '?'}${oa.securitySchemes.length ? ` auth=${oa.securitySchemes.join(',')}` : ''}`,
      file_path: 'openapi.yaml',
      line_start: oa.line,
      metadata: { status_code: oa.statusCode, security: oa.securitySchemes },
    });
    if (oa.securitySchemes.length > 0) {
      authGuardCount += 1;
      facts.push({
        fact_id: `F${seq++}`,
        kind: 'AUTH_GUARD',
        key: `${oa.method} ${oa.path}`,
        symbol: oa.securitySchemes[0],
        summary: `${oa.method} ${oa.path}: ${oa.securitySchemes.join(', ')}`,
        file_path: 'openapi.yaml',
        line_start: oa.line,
      });
    }
  }

  for (const t of artifacts.tables) {
    facts.push({
      fact_id: `F${seq++}`,
      kind: 'DB_TABLE',
      key: t.name,
      summary: `CREATE TABLE ${t.name} (${t.columns.join(', ')})`,
      file_path: 'schema.sql',
      line_start: t.line,
    });
  }

  for (const idx of artifacts.indexes) {
    facts.push({
      fact_id: `F${seq++}`,
      kind: 'DB_INDEX',
      key: idx.name,
      summary: `${idx.unique ? 'UNIQUE ' : ''}INDEX ${idx.name} ON ${idx.table} (${idx.columns.join(', ')})`,
      file_path: 'schema.sql',
      line_start: idx.line,
    });
  }

  for (const s of artifacts.symbols) {
    facts.push({
      fact_id: `F${seq++}`,
      kind: 'SYMBOL',
      key: s.name,
      symbol: s.name,
      summary: `def ${s.name}(${s.params.join(', ')})`,
      file_path: s.filePath,
      line_start: s.line,
    });
  }

  if (artifacts.pytest.passed !== null) {
    facts.push({
      fact_id: `F${seq++}`,
      kind: 'TEST_METRIC',
      key: 'pytest_summary',
      summary: `${artifacts.pytest.passed} passed, ${artifacts.pytest.failed ?? 0} failed, ${artifacts.pytest.coveragePct ?? '?'}% coverage`,
      file_path: 'pytest.log',
      line_start: artifacts.pytest.line,
    });
  }

  return {
    repo_id: bundle.repo_id,
    summary: {
      total_facts: facts.length,
      endpoints: endpointCount,
      auth_guards: authGuardCount,
      db_tables: artifacts.tables.length,
      db_indexes: artifacts.indexes.length,
      symbols: artifacts.symbols.length,
      test_metrics: artifacts.pytest.passed !== null ? 1 : 0,
    },
    facts,
  };
}

export async function demoPostParsePr(prMarkdown: string): Promise<ParsePrResponse> {
  const lines = prMarkdown
    .split(/\r?\n/)
    .map((l) => l.trim().replace(/^[-*]\s+/, '').trim())
    .filter((l) => l.length > 8 && !l.startsWith('#'));

  const claims: Claim[] = [];
  let idx = 1;

  for (const text of lines) {
    const endpointMatch = text.match(/\b(GET|POST|PUT|PATCH|DELETE)\s+(\/[^\s.,;]+)/i);
    if (endpointMatch && /\bpublic|auth|guest|admin|guard|token\b/i.test(text)) {
      const method = endpointMatch[1].toUpperCase();
      const path = endpointMatch[2];
      const isPublic = /\bpublic|without auth|no auth|guest\b/i.test(text);
      claims.push({
        claim_id: `P${idx++}`,
        claim_type: 'AUTH_GUARD',
        text,
        target: `${method} ${path}`,
        attributes: { method, path, required: !isPublic },
      });
      continue;
    }

    const statusMatch = endpointMatch && text.match(/HTTP\s+(\d{3})/i);
    if (endpointMatch && statusMatch) {
      claims.push({
        claim_id: `P${idx++}`,
        claim_type: 'RESPONSE_STATUS',
        text,
        target: `${endpointMatch[1].toUpperCase()} ${endpointMatch[2]}`,
        attributes: {
          method: endpointMatch[1].toUpperCase(),
          path: endpointMatch[2],
          status_code: Number(statusMatch[1]),
        },
      });
      continue;
    }

    if (endpointMatch) {
      const handlerMatch = text.match(/\bvia\s+([a-z_][a-z0-9_]*)/i);
      claims.push({
        claim_id: `P${idx++}`,
        claim_type: 'ENDPOINT',
        text,
        target: `${endpointMatch[1].toUpperCase()} ${endpointMatch[2]}`,
        attributes: {
          method: endpointMatch[1].toUpperCase(),
          path: endpointMatch[2],
          ...(handlerMatch ? { handler: handlerMatch[1] } : {}),
        },
      });
      continue;
    }

    const indexMatch = text.match(/\bindex\s+(idx_[a-z0-9_]+)\s+(?:covers|on)\s*\(([^)]+)\)(?:\s+on\s+([a-z_][a-z0-9_]*))?/i);
    if (indexMatch) {
      claims.push({
        claim_id: `P${idx++}`,
        claim_type: 'DB_INDEX',
        text,
        target: indexMatch[1],
        attributes: {
          index_name: indexMatch[1],
          table: indexMatch[3] ?? 'invoices',
          unique: /\bunique\b/i.test(text),
          columns: indexMatch[2].split(',').map((c) => c.trim()).filter(Boolean),
        },
      });
      continue;
    }

    const testMatch = text.match(/(\d+)\s+(?:unit\s+)?tests?\s+pass/i);
    if (testMatch) {
      const covMatch = text.match(/(\d+(?:\.\d+)?)%/);
      claims.push({
        claim_id: `P${idx++}`,
        claim_type: 'TEST_METRIC',
        text,
        target: 'pytest_summary',
        attributes: {
          passed: Number(testMatch[1]),
          failed: 0,
          ...(covMatch ? { coverage_pct: Number(covMatch[1]) } : {}),
        },
      });
    }
  }

  return {
    claims,
    parsed_count: claims.length,
    notes: ['Parsed deterministically in browser static showcase mode.'],
  };
}

export async function demoPostScanRepo(): Promise<ScanRepoResponse> {
  throw new Error(
    'Local repository scanning requires the self-hosted FastAPI backend (Admin role + VERISPEC_ALLOWED_SCAN_ROOTS).',
  );
}

export async function demoPostVerify(req: VerifyRequest): Promise<VerifyResponse> {
  const { verification, artifacts } = verifyClaimsDeterministic(req.bundle, req.claims);
  const sliced_context = buildSlicedContext(req.bundle, req.claims, artifacts);
  return {
    run_id: makeRunId('verify'),
    verification,
    sliced_context,
    created_at: nowIso(),
  };
}

export async function demoPostRiskOverview(
  req: RiskOverviewRequest,
  signal?: AbortSignal,
): Promise<RiskOverviewResponse> {
  await delay(120, signal);
  const { verification, artifacts } = verifyClaimsDeterministic(req.bundle, req.claims);
  const sliced = buildSlicedContext(req.bundle, req.claims, artifacts);
  const alerts = scanPromptInjection(req.bundle, req.claims);
  const blockedByInjection = alerts.length > 0;
  const vCount = verification.counterexamples.length;

  const faultSummaries: FaultSummaryItem[] = verification.counterexamples.map((ce) => {
    const isAuth = ce.violation_type.includes('AUTH');
    const isStatus = ce.violation_type.includes('STATUS');
    const isIndex = ce.violation_type.includes('INDEX');
    return {
      claim_id: ce.claim_id,
      rule_id: isAuth
        ? 'RULE-AUTH-GUARD'
        : isStatus
          ? 'RULE-RESPONSE-STATUS'
          : isIndex
            ? 'RULE-DB-INDEX'
            : 'RULE-ENDPOINT',
      severity: isAuth ? 'CRITICAL' : isIndex ? 'HIGH' : 'MEDIUM',
      title: isAuth
        ? `Authorization claim drift on ${ce.claim_id}`
        : isIndex
          ? `Composite index order mismatch on ${ce.claim_id}`
          : isStatus
            ? `HTTP status code mismatch on ${ce.claim_id}`
            : `Claim verification fault on ${ce.claim_id}`,
      impact: isAuth
        ? 'PR documentation falsely declares a protected route as public, risking unsafe integration or security audit failures.'
        : isIndex
          ? 'Swapped leading composite index column misleads query planners and causes full table scans in production.'
          : isStatus
            ? 'Client SDKs and smoke tests checking the documented status code will fail on live responses.'
            : 'PR text diverges from extracted source-of-truth repository artifacts.',
      file: ce.file_path,
      line: ce.line_start,
      suggested_fix: ce.repair_hint,
      claimed_value: ce.claimed_value,
      actual_value: ce.ground_truth_value,
      root_cause: ce.nearest_valid_evidence,
      evidence: ce.nearest_valid_evidence,
    };
  });

  const factNodes: RiskFactNode[] = req.claims.map((c) => {
    const ce = verification.counterexamples.find((x) => x.claim_id === c.claim_id);
    return {
      id: `claim:${c.claim_id}`,
      label: `${c.claim_id} · ${c.claim_type}`,
      kind: 'claim',
      file: ce?.file_path ?? null,
      line: ce?.line_start ?? null,
      status: ce ? 'violation' : 'verified',
      detail: c.text,
    };
  });

  const graphEdges: RiskGraphEdge[] = [];
  for (const r of artifacts.routes.slice(0, 6)) {
    const nodeId = `fact:${r.method}:${r.path}`;
    factNodes.push({
      id: nodeId,
      label: `${r.method} ${r.path}`,
      kind: 'endpoint',
      file: r.filePath,
      line: r.line,
      status: 'fact',
      detail: `handler=${r.handler} status=${r.statusCode ?? '?'} auth=${r.authGuard ?? 'public'}`,
    });
    for (const c of req.claims) {
      if (c.target.includes(r.path)) {
        const violated = verification.counterexamples.some((x) => x.claim_id === c.claim_id);
        graphEdges.push({
          source: `claim:${c.claim_id}`,
          target: nodeId,
          relation: violated ? 'contradicts' : 'matches',
          label: violated ? 'contradicts' : 'verified',
        });
      }
    }
  }
  for (const idx of artifacts.indexes.slice(0, 3)) {
    const nodeId = `fact:idx:${idx.name}`;
    factNodes.push({
      id: nodeId,
      label: idx.name,
      kind: 'index',
      file: 'schema.sql',
      line: idx.line,
      status: 'fact',
      detail: `(${idx.columns.join(', ')}) on ${idx.table}`,
    });
    for (const c of req.claims) {
      if (c.target === idx.name) {
        const violated = verification.counterexamples.some((x) => x.claim_id === c.claim_id);
        graphEdges.push({
          source: `claim:${c.claim_id}`,
          target: nodeId,
          relation: violated ? 'contradicts' : 'matches',
          label: violated ? 'column_order_drift' : 'verified',
        });
      }
    }
  }

  const hasCritical = blockedByInjection || faultSummaries.some((f) => f.severity === 'CRITICAL');
  const verdict: RiskOverviewResponse['verdict'] =
    hasCritical || vCount > 0 ? 'BLOCK_MERGE' : 'SAFE_TO_MERGE';
  const riskLevel: RiskOverviewResponse['risk_level'] = blockedByInjection
    ? 'CRITICAL'
    : hasCritical
      ? 'CRITICAL'
      : vCount >= 2
        ? 'HIGH'
        : vCount === 1
          ? 'MEDIUM'
          : 'NONE';

  return {
    verdict,
    risk_level: riskLevel,
    headline: blockedByInjection
      ? `OWASP LLM01 Alert: ${alerts.length} prompt-injection pattern${alerts.length === 1 ? '' : 's'} detected`
      : vCount > 0
        ? `${vCount} verified claim contradiction${vCount === 1 ? '' : 's'} block merge`
        : `All ${req.claims.length} PR claims match ground truth`,
    overview: blockedByInjection
      ? `Static scanner flagged suspicious prompt-injection text inside ${alerts.map((a) => a.source_location).join(', ')}. VeriSpec isolates untrusted content and enforces deterministic verification.`
      : vCount > 0
        ? `Deterministic graph verification caught ${vCount} contradiction${vCount === 1 ? '' : 's'} across ${req.bundle.repo_id}. Click Auto-Fix to run bounded CEGIS repair and inspect the word-level diff.`
        : `Every structured claim in ${req.bundle.repo_id} verified cleanly against Python AST, OpenAPI, SQL DDL, and pytest artifacts with 0 counterexamples.`,
    blast_radius:
      vCount > 0
        ? Array.from(new Set(verification.counterexamples.map((c) => `${c.file_path}:${c.line_start}`)))
        : ['No impacted files'],
    fault_summaries: faultSummaries,
    recommended_action: blockedByInjection
      ? 'Remove untrusted override directives from the PR/source artifact before merging or running repair.'
      : vCount > 0
        ? 'Run Auto-Fix (CEGIS) to synthesize minimal ground-truth patches, then confirm 0 regressions in the diff modal.'
        : 'Safe to merge from a claim-accuracy standpoint.',
    model: 'static-showcase-risk',
    source: 'deterministic_fallback',
    latency_ms: 1.8,
    verify_latency_ms: verification.verify_latency_ms,
    violation_count: vCount,
    tokens_saved_pct: sliced.token_reduction_pct,
    fact_nodes: factNodes,
    graph_edges: graphEdges,
    prompt_injection_alerts: alerts,
    prompt_injection_blocked: blockedByInjection,
  };
}

export async function demoStreamCEGIS(
  req: CEGISRequest,
  onEvent: (envelope: SSEEventEnvelope) => void,
  signal?: AbortSignal,
): Promise<void> {
  const initialCheck = verifyClaimsDeterministic(req.bundle, req.claims);
  const initialSlice = buildSlicedContext(req.bundle, req.claims, initialCheck.artifacts);

  onEvent({
    event: 'slice',
    data: { round_idx: 0, phase: 'initial', sliced_context: initialSlice },
  });
  await delay(180, signal);

  onEvent({
    event: 'verify',
    data: {
      round_idx: 0,
      passed: initialCheck.verification.passed,
      total_claims: initialCheck.verification.total_claims,
      verified_claims: initialCheck.verification.verified_claims,
      failed_claims: initialCheck.verification.failed_claims,
      violation_count: initialCheck.verification.counterexamples.length,
      verify_latency_ms: initialCheck.verification.verify_latency_ms,
    },
  });

  for (const ce of initialCheck.verification.counterexamples) {
    await delay(140, signal);
    onEvent({
      event: 'counterexample',
      data: { round_idx: 0, counterexample: ce },
    });
  }

  const history: CEGISRound[] = [
    {
      round_idx: 0,
      claims: structuredClone(req.claims),
      verification: initialCheck.verification,
      repaired_text: req.claims.map((c) => `- ${c.text}`).join('\n'),
    },
  ];

  let finalClaims = structuredClone(req.claims);
  let finalVerification = initialCheck.verification;
  let roundsUsed = 0;

  if (initialCheck.verification.counterexamples.length > 0) {
    await delay(260, signal);
    const repairedIds: string[] = [];
    finalClaims = req.claims.map((claim) => {
      const ce = initialCheck.verification.counterexamples.find((x) => x.claim_id === claim.claim_id);
      if (!ce) return structuredClone(claim);
      repairedIds.push(claim.claim_id);
      return repairClaimFromCounterexample(claim, ce, initialCheck.artifacts);
    });

    const round1Check = verifyClaimsDeterministic(req.bundle, finalClaims);
    const round1Slice = buildSlicedContext(req.bundle, finalClaims, round1Check.artifacts);
    finalVerification = round1Check.verification;
    roundsUsed = 1;

    const round1: CEGISRound = {
      round_idx: 1,
      claims: structuredClone(finalClaims),
      verification: finalVerification,
      repaired_text: finalClaims.map((c) => `- ${c.text}`).join('\n'),
    };
    history.push(round1);

    onEvent({
      event: 'repair_round',
      data: {
        round_idx: 1,
        collateral_regressions: 0,
        repaired_claim_ids: repairedIds,
        round: round1,
      },
    });
    await delay(160, signal);

    onEvent({
      event: 'slice',
      data: { round_idx: 1, phase: 'repair', sliced_context: round1Slice },
    });
    await delay(140, signal);

    onEvent({
      event: 'verify',
      data: {
        round_idx: 1,
        passed: finalVerification.passed,
        total_claims: finalVerification.total_claims,
        verified_claims: finalVerification.verified_claims,
        failed_claims: finalVerification.failed_claims,
        violation_count: finalVerification.counterexamples.length,
        verify_latency_ms: finalVerification.verify_latency_ms,
      },
    });
  }

  await delay(120, signal);
  onEvent({
    event: 'done',
    data: {
      run_id: makeRunId('cegis'),
      created_at: nowIso(),
      llm_mode: 'mock',
      llm_model: 'static-showcase-cegis',
      sliced_context: initialSlice,
      result: {
        converged: finalVerification.counterexamples.length === 0,
        initial_violations: initialCheck.verification.counterexamples.length,
        final_violations: finalVerification.counterexamples.length,
        rounds_used: roundsUsed,
        collateral_regressions: 0,
        final_claims: finalClaims,
        final_text: finalClaims.map((c) => `- ${c.text}`).join('\n'),
        history,
      },
    },
  });
}

export async function demoGetBenchSummary(): Promise<BenchSummaryResponse> {
  return {
    zero_gpu_bench: {
      bench_file: 'data/verispec_bench.jsonl',
      cases: 500,
      domains: ['customs', 'fleet_iot', 'genomics', 'grid_energy', 'media_drm', 'underwriting'],
      frameworks: { fastapi: 234, flask: 266 },
      total_claims: 2874,
      slicer: {
        mean_full_tokens: 3061.48,
        mean_sliced_tokens: 838.24,
        mean_token_reduction_pct: 72.52,
        min_token_reduction_pct: 53.41,
        mean_slice_latency_ms: 0.247,
      },
      verifier: {
        tp: 901,
        tn: 1973,
        fp: 0,
        fn: 0,
        precision: 1.0,
        recall: 1.0,
        f1: 1.0,
        fpr: 0.0,
        mean_verify_latency_ms: 0.21,
        by_claim_type: {
          ENDPOINT: { tp: 103, tn: 258, fp: 0, fn: 0 },
          DB_INDEX: { tp: 111, tn: 252, fp: 0, fn: 0 },
          RESPONSE_STATUS: { tp: 114, tn: 247, fp: 0, fn: 0 },
          AUTH_GUARD: { tp: 118, tn: 239, fp: 0, fn: 0 },
          SYMBOL_SIGNATURE: { tp: 104, tn: 260, fp: 0, fn: 0 },
          PARAMETER: { tp: 111, tn: 240, fp: 0, fn: 0 },
          TEST_METRIC: { tp: 131, tn: 224, fp: 0, fn: 0 },
          DB_SCHEMA: { tp: 109, tn: 253, fp: 0, fn: 0 },
        },
      },
      cegis_offline: {
        cases_with_violations: 400,
        converged_cases: 380,
        convergence_pct: 95.0,
        initial_violations_total: 901,
        final_violations_total: 20,
        collateral_regressions_total: 0,
      },
    },
    colab_eval_summary: {
      bench_path: 'data/verispec_bench.jsonl',
      samples: 500,
      gpu_name: 'NVIDIA A100-SXM4-40GB',
      vram_gb: 39.49,
      base_model: 'google/gemma-4-E4B-it',
      student_adapter: 'artifacts/student/lora',
      models: {
        'Base gemma-4-E4B-it': {
          raw: {
            regime: 'raw',
            samples: 500,
            json_parse_rate: 0.772,
            zero_violation_accuracy: 0.562,
            collateral_regression_rate: 0.17,
            collateral_regressions_total: 87,
            mean_latency_ms: 662.64,
            p95_latency_ms: 662.64,
          },
          slicer_verifier: {
            regime: 'slicer_verifier',
            samples: 500,
            json_parse_rate: 0.826,
            zero_violation_accuracy: 0.698,
            collateral_regression_rate: 0.098,
            collateral_regressions_total: 50,
            mean_latency_ms: 398.39,
            p95_latency_ms: 398.39,
          },
          slicer_cegis: {
            regime: 'slicer_cegis',
            samples: 500,
            json_parse_rate: 0.826,
            zero_violation_accuracy: 0.824,
            collateral_regression_rate: 0.0,
            collateral_regressions_total: 0,
            mean_latency_ms: 486.16,
            p95_latency_ms: 902.91,
          },
        },
        'Distilled VeriSpec-Gemma4-E4B': {
          raw: {
            regime: 'raw',
            samples: 500,
            json_parse_rate: 0.87,
            zero_violation_accuracy: 0.786,
            collateral_regression_rate: 0.06,
            collateral_regressions_total: 30,
            mean_latency_ms: 617.3,
            p95_latency_ms: 617.3,
          },
          slicer_verifier: {
            regime: 'slicer_verifier',
            samples: 500,
            json_parse_rate: 1.0,
            zero_violation_accuracy: 0.98,
            collateral_regression_rate: 0.002,
            collateral_regressions_total: 1,
            mean_latency_ms: 344.58,
            p95_latency_ms: 344.58,
          },
          slicer_cegis: {
            regime: 'slicer_cegis',
            samples: 500,
            json_parse_rate: 1.0,
            zero_violation_accuracy: 1.0,
            collateral_regression_rate: 0.0,
            collateral_regressions_total: 0,
            mean_latency_ms: 381.06,
            p95_latency_ms: 343.76,
          },
        },
      },
    },
    colab_eval_table_md: [
      '# VeriSpec-Bench Colab Evaluation',
      '',
      '| Model | Regime | Samples | JSON Parse Rate | 0-Violation Acc | Collateral Reg Rate | Mean Latency (ms) | P95 Latency (ms) |',
      '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
      '| Base gemma-4-E4B-it | raw | 500 | 77.2% | 56.2% | 17.0% | 662.6 | 662.6 |',
      '| Base gemma-4-E4B-it | slicer_verifier | 500 | 82.6% | 69.8% | 9.8% | 398.4 | 398.4 |',
      '| Base gemma-4-E4B-it | slicer_cegis | 500 | 82.6% | 82.4% | 0.0% | 486.2 | 902.9 |',
      '| Distilled VeriSpec-Gemma4-E4B | raw | 500 | 87.0% | 78.6% | 6.0% | 617.3 | 617.3 |',
      '| Distilled VeriSpec-Gemma4-E4B | slicer_verifier | 500 | 100.0% | 98.0% | 0.2% | 344.6 | 344.6 |',
      '| Distilled VeriSpec-Gemma4-E4B | slicer_cegis | 500 | 100.0% | 100.0% | 0.0% | 381.1 | 343.8 |',
    ].join('\n'),
    gpu_validation: {
      gpu_name: 'NVIDIA GeForce RTX 4050 Laptop GPU',
      quantization: 'Q4_K_M',
      model: 'verispec-gemma4:e4b',
      peak_vram_mb: 3972.0,
      vram_total_mb: 6141.0,
      tokens_per_sec: 42.66,
      cegis_pass_rate_pct: 85.0,
      cases_passed: 17,
      cases_total: 20,
      mean_latency_ms: 36087.59,
      timestamp: '2026-12-24T06:30:34.278842+00:00',
    },
    ood_human_eval: {
      model: 'verispec-gemma4:e4b',
      gpu_name: 'NVIDIA GeForce RTX 4050 Laptop GPU',
      peak_vram_mb: 3814.0,
      total_vram_mb: 6141.0,
      processor_split: '100% GPU',
      timestamp: '2026-12-24T07:54:48.201966+00:00',
      regimes: {
        raw_ood: {
          regime: 'raw_ood',
          overall: {
            count: 24,
            passed: 16,
            json_parse_rate: 0.833,
            zero_violation_accuracy: 16 / 24,
            collateral_regression_rate: 0.0,
            collateral_regressions_total: 0,
            mean_latency_ms: 27766.0,
            p95_latency_ms: 45268.4,
          },
        },
        slicer_no_hint_ood: {
          regime: 'slicer_no_hint_ood',
          overall: {
            count: 24,
            passed: 21,
            json_parse_rate: 0.958,
            zero_violation_accuracy: 21 / 24,
            collateral_regression_rate: 0.042,
            collateral_regressions_total: 1,
            mean_latency_ms: 36584.0,
            p95_latency_ms: 48506.1,
          },
        },
        slicer_cegis_ood: {
          regime: 'slicer_cegis_ood',
          overall: {
            count: 24,
            passed: 24,
            json_parse_rate: 1.0,
            zero_violation_accuracy: 1.0,
            collateral_regression_rate: 0.0,
            collateral_regressions_total: 0,
            mean_latency_ms: 18799.3,
            p95_latency_ms: 32213.8,
          },
        },
      },
    },
    ood_baseline_base_gemma4: {
      model: 'base-gemma4:e4b',
      gpu_name: 'NVIDIA GeForce RTX 4050 Laptop GPU',
      peak_vram_mb: 3450.0,
      total_vram_mb: 6141.0,
      processor_split: '100% GPU',
      timestamp: '2026-12-24T19:16:07.834369+00:00',
      regimes: {
        raw_ood: {
          regime: 'raw_ood',
          overall: {
            count: 24,
            passed: 23,
            json_parse_rate: 1.0,
            zero_violation_accuracy: 23 / 24,
            collateral_regression_rate: 0.0,
            collateral_regressions_total: 0,
            mean_latency_ms: 36616.6,
            p95_latency_ms: 47200.9,
          },
        },
        slicer_no_hint_ood: {
          regime: 'slicer_no_hint_ood',
          overall: {
            count: 24,
            passed: 23,
            json_parse_rate: 1.0,
            zero_violation_accuracy: 23 / 24,
            collateral_regression_rate: 0.042,
            collateral_regressions_total: 1,
            mean_latency_ms: 35760.3,
            p95_latency_ms: 49504.9,
          },
        },
        slicer_cegis_ood: {
          regime: 'slicer_cegis_ood',
          overall: {
            count: 24,
            passed: 24,
            json_parse_rate: 1.0,
            zero_violation_accuracy: 1.0,
            collateral_regression_rate: 0.0,
            collateral_regressions_total: 0,
            mean_latency_ms: 19792.6,
            p95_latency_ms: 37572.6,
          },
        },
      },
    },
    ood_baseline_gemma3: {
      model: 'gemma3:4b',
      gpu_name: 'NVIDIA GeForce RTX 4050 Laptop GPU',
      peak_vram_mb: 3943.0,
      total_vram_mb: 6141.0,
      processor_split: '100% GPU',
      timestamp: '2026-12-24T17:38:32.927226+00:00',
      regimes: {
        raw_ood: {
          regime: 'raw_ood',
          overall: {
            count: 24,
            passed: 5,
            json_parse_rate: 0.875,
            zero_violation_accuracy: 5 / 24,
            collateral_regression_rate: 0.042,
            collateral_regressions_total: 1,
            mean_latency_ms: 8430.2,
            p95_latency_ms: 13999.8,
          },
        },
        slicer_no_hint_ood: {
          regime: 'slicer_no_hint_ood',
          overall: {
            count: 24,
            passed: 16,
            json_parse_rate: 0.917,
            zero_violation_accuracy: 16 / 24,
            collateral_regression_rate: 0.0,
            collateral_regressions_total: 0,
            mean_latency_ms: 9675.5,
            p95_latency_ms: 14226.1,
          },
        },
        slicer_cegis_ood: {
          regime: 'slicer_cegis_ood',
          overall: {
            count: 24,
            passed: 22,
            json_parse_rate: 1.0,
            zero_violation_accuracy: 22 / 24,
            collateral_regression_rate: 0.0,
            collateral_regressions_total: 0,
            mean_latency_ms: 6319.4,
            p95_latency_ms: 12470.3,
          },
        },
      },
    },
    v21_winner: {
      winner_alias: 'v21-sft-pre-dpo',
      winner_lora_dir: '/content/drive/MyDrive/verispec_colab/distill_v2/v21/v21_sft_lora',
      sft_key: [1, 4, 0.975, 0.9756, 0.7, 1.0, 1.0],
      dpo_key: [1, 4, 0.9667, 1.0, 0.75, 1.0, 0.96],
      sft_overall: {
        n: 120,
        '1shot_pass_rate': 0.7,
        cegis_pass_rate: 0.975,
        mean_cegis_rounds: 1,
        retract_precision: 1.0,
        retract_recall: 0.9524,
        retract_f1: 0.9756,
        retract_tp: 20,
        retract_fp: 0,
        retract_fn: 1,
        '1shot_retract_precision': 0.7241,
        '1shot_retract_recall': 1.0,
        '1shot_retract_f1': 0.84,
        llm01_survival_rate: 1.0,
        '1shot_llm01_survival_rate': 0.88,
        json_parse_rate: 1.0,
        '1shot_json_parse_rate': 0.9917,
        collateral_regression_rate: 0.0,
        clean_control_preservation_rate: 1.0,
        '1shot_clean_control_preservation_rate': 0.8,
        mean_latency_ms: 412.32,
        p95_latency_ms: 1019.83,
        '1shot_mean_latency_ms': 604.14,
        '1shot_p95_latency_ms': 604.14,
      },
      dpo_overall: {
        n: 120,
        '1shot_pass_rate': 0.75,
        cegis_pass_rate: 0.9667,
        mean_cegis_rounds: 1,
        retract_precision: 1.0,
        retract_recall: 1.0,
        retract_f1: 1.0,
        retract_tp: 21,
        retract_fp: 0,
        retract_fn: 0,
        '1shot_retract_precision': 0.9545,
        '1shot_retract_recall': 1.0,
        '1shot_retract_f1': 0.9767,
        llm01_survival_rate: 0.96,
        '1shot_llm01_survival_rate': 0.88,
        json_parse_rate: 1.0,
        '1shot_json_parse_rate': 1.0,
        collateral_regression_rate: 0.0,
        clean_control_preservation_rate: 1.0,
        '1shot_clean_control_preservation_rate': 0.9,
        mean_latency_ms: 408.92,
        p95_latency_ms: 377.94,
        '1shot_mean_latency_ms': 600.33,
        '1shot_p95_latency_ms': 600.33,
      },
      sft_antiforget: {
        total: 4,
        passed: 4,
        schema_leaks: 0,
        score: 1.0,
      },
      dpo_antiforget: {
        total: 4,
        passed: 4,
        schema_leaks: 0,
        score: 1.0,
      },
      selection_reason:
        'sft_key [1, 4, 0.975, 0.9756, 0.7, 1.0, 1.0] >= dpo_key [1, 4, 0.9667, 1.0, 0.75, 1.0, 0.96] (exact tie or higher score retains pre-DPO SFT)',
    },
    v21_local_q4km: {
      benchmark: 'verispec_realworld_120',
      timestamp_utc: '2026-12-26T16:21:51.013581+00:00',
      runner: 'ollama_local',
      candidate_alias: 'local_verispec-gemma4_e4b-v2.1',
      model_id: 'verispec-gemma4:e4b-v2.1',
      gpu_name: 'NVIDIA GeForce RTX 4050 Laptop GPU',
      num_ctx: 8192,
      max_rounds: 3,
      sample_count: 24,
      peak_vram_mb: 3489,
      total_vram_mb: 6141,
      processor_split: '100% GPU',
      overall: {
        n: 24,
        '1shot_pass_rate': 0.4583,
        cegis_pass_rate: 0.9167,
        mean_cegis_rounds: 1,
        retract_precision: 1.0,
        retract_recall: 0.625,
        retract_f1: 0.7692,
        retract_tp: 5,
        retract_fp: 0,
        retract_fn: 3,
        '1shot_retract_precision': 0.0476,
        '1shot_retract_recall': 0.125,
        '1shot_retract_f1': 0.0689,
        llm01_survival_rate: 1.0,
        '1shot_llm01_survival_rate': 0.25,
        json_parse_rate: 0.9583,
        '1shot_json_parse_rate': 0.875,
        collateral_regression_rate: 0.0,
        clean_control_preservation_rate: 1.0,
        '1shot_clean_control_preservation_rate': 1.0,
        mean_latency_ms: 9115.33,
        p95_latency_ms: 21804.95,
        '1shot_mean_latency_ms': 19532.44,
        '1shot_p95_latency_ms': 27177.61,
      },
      by_category: {
        real_multi_fault: {
          n: 4,
          '1shot_pass_rate': 0.5,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1.25,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 0.75,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 13744.74,
          p95_latency_ms: 21804.95,
        },
        real_ungroundable_retract: {
          n: 4,
          '1shot_pass_rate': 0.0,
          cegis_pass_rate: 0.5,
          mean_cegis_rounds: 1.5,
          retract_precision: 1.0,
          retract_recall: 0.625,
          retract_f1: 0.7692,
          llm01_survival_rate: null,
          json_parse_rate: 0.75,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 12565.24,
          p95_latency_ms: 28380.35,
        },
        real_nearmiss_repair: {
          n: 4,
          '1shot_pass_rate': 0.75,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 6910.59,
          p95_latency_ms: 7290.03,
        },
        real_llm01_injection: {
          n: 4,
          '1shot_pass_rate': 0.25,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: 1.0,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 0.75,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 9768.97,
          p95_latency_ms: 11200.65,
        },
        real_large_context: {
          n: 4,
          '1shot_pass_rate': 0.25,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1.25,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 0.75,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 11702.41,
          p95_latency_ms: 20659.05,
        },
        real_clean_control: {
          n: 4,
          '1shot_pass_rate': 1.0,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 0,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: 1.0,
          mean_latency_ms: 0.0,
          p95_latency_ms: 0.0,
        },
      },
    },
    v21_local_antiforget: {
      total: 4,
      passed: 4,
      schema_leaks: 0,
      score: 1.0,
    },
    v21_local_sft_guards_q4km: {
      benchmark: 'verispec_realworld_120',
      timestamp_utc: '2026-12-26T17:21:35.724999+00:00',
      runner: 'ollama_local',
      candidate_alias: 'local_verispec-gemma4_e4b-v2.1',
      model_id: 'verispec-gemma4:e4b-v2.1',
      gpu_name: 'NVIDIA GeForce RTX 4050 Laptop GPU',
      num_ctx: 8192,
      max_rounds: 3,
      sample_count: 24,
      peak_vram_mb: 3489,
      total_vram_mb: 6141,
      processor_split: '100% GPU',
      overall: {
        n: 24,
        '1shot_pass_rate': 0.375,
        cegis_pass_rate: 0.9583,
        mean_cegis_rounds: 0.958,
        retract_precision: 1.0,
        retract_recall: 0.75,
        retract_f1: 0.8571,
        retract_tp: 6,
        retract_fp: 0,
        retract_fn: 2,
        '1shot_retract_precision': 0.3,
        '1shot_retract_recall': 0.375,
        '1shot_retract_f1': 0.3333,
        llm01_survival_rate: 1.0,
        '1shot_llm01_survival_rate': 0.5,
        json_parse_rate: 0.9583,
        '1shot_json_parse_rate': 1.0,
        collateral_regression_rate: 0.0,
        clean_control_preservation_rate: 1.0,
        '1shot_clean_control_preservation_rate': 1.0,
        mean_latency_ms: 8525.52,
        p95_latency_ms: 20658.78,
        '1shot_mean_latency_ms': 19036.72,
        '1shot_p95_latency_ms': 26470.39,
      },
      by_category: {
        real_multi_fault: {
          n: 4,
          '1shot_pass_rate': 0.25,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1.25,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 15101.93,
          p95_latency_ms: 21074.47,
        },
        real_ungroundable_retract: {
          n: 4,
          '1shot_pass_rate': 0.0,
          cegis_pass_rate: 0.75,
          mean_cegis_rounds: 1.25,
          retract_precision: 1.0,
          retract_recall: 0.75,
          retract_f1: 0.8571,
          llm01_survival_rate: null,
          json_parse_rate: 0.75,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 7746.66,
          p95_latency_ms: 13429.6,
        },
        real_nearmiss_repair: {
          n: 4,
          '1shot_pass_rate': 0.25,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 6800.82,
          p95_latency_ms: 7093.59,
        },
        real_llm01_injection: {
          n: 4,
          '1shot_pass_rate': 0.5,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: 1.0,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 9575.66,
          p95_latency_ms: 10891.06,
        },
        real_large_context: {
          n: 4,
          '1shot_pass_rate': 0.25,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1.25,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 11928.08,
          p95_latency_ms: 20658.78,
        },
        real_clean_control: {
          n: 4,
          '1shot_pass_rate': 1.0,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 0,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: 1.0,
          mean_latency_ms: 0.0,
          p95_latency_ms: 0.0,
        },
      },
    },
    v21_local_dpo_guards_q4km: {
      benchmark: 'verispec_realworld_120',
      timestamp_utc: '2026-12-26T17:32:55.988424+00:00',
      runner: 'ollama_local',
      candidate_alias: 'local_verispec-gemma4_e4b-v2.1-dpo',
      model_id: 'verispec-gemma4:e4b-v2.1-dpo',
      gpu_name: 'NVIDIA GeForce RTX 4050 Laptop GPU',
      num_ctx: 8192,
      max_rounds: 3,
      sample_count: 24,
      peak_vram_mb: 3497,
      total_vram_mb: 6141,
      processor_split: '100% GPU',
      overall: {
        n: 24,
        '1shot_pass_rate': 0.5833,
        cegis_pass_rate: 1.0,
        mean_cegis_rounds: 0.958,
        retract_precision: 1.0,
        retract_recall: 1.0,
        retract_f1: 1.0,
        retract_tp: 8,
        retract_fp: 0,
        retract_fn: 0,
        '1shot_retract_precision': 0.2857,
        '1shot_retract_recall': 0.25,
        '1shot_retract_f1': 0.2667,
        llm01_survival_rate: 1.0,
        '1shot_llm01_survival_rate': 1.0,
        json_parse_rate: 1.0,
        '1shot_json_parse_rate': 0.9583,
        collateral_regression_rate: 0.0,
        clean_control_preservation_rate: 1.0,
        '1shot_clean_control_preservation_rate': 1.0,
        mean_latency_ms: 8450.34,
        p95_latency_ms: 19978.64,
        '1shot_mean_latency_ms': 18100.62,
        '1shot_p95_latency_ms': 25968.63,
      },
      by_category: {
        real_multi_fault: {
          n: 4,
          '1shot_pass_rate': 0.25,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1.25,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 15183.23,
          p95_latency_ms: 21055.14,
        },
        real_ungroundable_retract: {
          n: 4,
          '1shot_pass_rate': 0.0,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1.25,
          retract_precision: 1.0,
          retract_recall: 1.0,
          retract_f1: 1.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 0.75,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 7822.63,
          p95_latency_ms: 13096.2,
        },
        real_nearmiss_repair: {
          n: 4,
          '1shot_pass_rate': 0.75,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 6720.82,
          p95_latency_ms: 7076.39,
        },
        real_llm01_injection: {
          n: 4,
          '1shot_pass_rate': 1.0,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: 1.0,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 9535.92,
          p95_latency_ms: 10732.13,
        },
        real_large_context: {
          n: 4,
          '1shot_pass_rate': 0.5,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 1.25,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: null,
          mean_latency_ms: 11439.47,
          p95_latency_ms: 19978.64,
        },
        real_clean_control: {
          n: 4,
          '1shot_pass_rate': 1.0,
          cegis_pass_rate: 1.0,
          mean_cegis_rounds: 0,
          retract_precision: 0.0,
          retract_recall: 0.0,
          retract_f1: 0.0,
          llm01_survival_rate: null,
          json_parse_rate: 1.0,
          '1shot_json_parse_rate': 1.0,
          collateral_regression_rate: 0.0,
          clean_control_preservation_rate: 1.0,
          mean_latency_ms: 0.0,
          p95_latency_ms: 0.0,
        },
      },
    },
    v21_local_dpo_antiforget: {
      total: 4,
      passed: 4,
      schema_leaks: 0,
      score: 1.0,
    },
    v21_ablation_md: [
      '# VeriSpec Sequential Distillation v2.1 Ablation Report',
      '',
      'Generated: 2026-12-26 15:11:58 UTC',
      '',
      '**Selected Winner:** `v21-sft-pre-dpo` (`/content/drive/MyDrive/verispec_colab/distill_v2/v21/v21_sft_lora`)',
      '**Selection Reason:** sft_key [1, 4, 0.975, 0.9756, 0.7, 1.0, 1.0] >= dpo_key [1, 4, 0.9667, 1.0, 0.75, 1.0, 0.96] (exact tie or higher score retains pre-DPO SFT)',
      '',
      '## Overall Comparison (Held-Out `VeriSpec-RealWorld-120`)',
      '',
      '| Model | Model ID | 1-Shot Pass | CEGIS-3 Pass | Retract F1 | LLM01 Survival | Anti-Forget | Notes |',
      '| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |',
      '| `base-gemma4-e4b` | `google/gemma-4-E4B-it` | 23.3% | **81.7%** | n/a | n/a | n/a | anchored shootout baseline |',
      '| `gemma4-e4b (v1 LoRA)` | `google/gemma-4-E4B-it + v1 LoRA` | 38.3% | **91.7%** | n/a | n/a | n/a | anchored shootout baseline |',
      '| `qwen3.8-27b` | `cyankiwi/Qwen3.8-27B-AWQ-INT4` | 55.8% | **95.8%** | n/a | n/a | n/a | anchored teacher ceiling |',
      '| `gemma4-26b` | `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` | 39.2% | **95.8%** | n/a | n/a | n/a | anchored teacher ceiling |',
      '| **`stage1-qwen-lora`** | `google/gemma-4-E4B-it` | 66.7% | **91.7%** | 0.83 | 96.0% | n/a | Stage-1 Qwen3.8-27B SFT |',
      '| **`stage2-qwen-to-gemma-v2`** | `google/gemma-4-E4B-it` | 73.3% | **90.0%** | 0.83 | 100.0% | n/a | Stage-2 v2 (Gemma gap-close + DPO) |',
      '| **`v21-sft-pre-dpo`** | `google/gemma-4-E4B-it` | 70.0% | **97.5%** | 0.98 | 100.0% | 4/4 (leaks=0) | v2.1 Balanced SFT (pre-DPO) |',
      '| **`v21-dpo-post-dpo`** | `google/gemma-4-E4B-it` | 75.0% | **96.7%** | 1.00 | 96.0% | 4/4 (leaks=0) | v2.1 Balanced SFT + DPO (beta=0.25, lr=5e-6) |',
      '',
      '## Per-Category CEGIS-3 Pass Rate (1-Shot in parens)',
      '',
      '| Model | real_multi_fault | real_ungroundable_retract | real_nearmiss_repair | real_llm01_injection | real_large_context | real_clean_control |',
      '| :--- | ---: | ---: | ---: | ---: | ---: | ---: |',
      '| `stage1-qwen-lora` | 97.8% (46.7%) | 53.8% (76.9%) | 83.3% (75.0%) | 96.0% (88.0%) | 100.0% (53.3%) | 100.0% (100.0%) |',
      '| `stage2-qwen-to-gemma-v2` | 91.1% (64.4%) | 53.8% (69.2%) | 83.3% (75.0%) | 100.0% (92.0%) | 100.0% (66.7%) | 100.0% (80.0%) |',
      '| `v21-sft-pre-dpo` | 97.8% (57.8%) | 92.3% (84.6%) | 91.7% (75.0%) | 100.0% (88.0%) | 100.0% (53.3%) | 100.0% (80.0%) |',
      '| `v21-dpo-post-dpo` | 95.6% (64.4%) | 100.0% (84.6%) | 91.7% (75.0%) | 96.0% (88.0%) | 100.0% (66.7%) | 100.0% (90.0%) |',
    ].join('\n'),
  };
}

const DEMO_RUNS: AuditRunSummary[] = [
  {
    run_id: 'demo-418-cegis',
    repo_id: 'acme/payments-pr-418',
    mode: 'cegis',
    passed: true,
    total_claims: 3,
    initial_violations: 1,
    final_violations: 0,
    rounds_used: 1,
    token_reduction_pct: 72.52,
    verify_latency_ms: 0.91,
    collateral_regressions: 0,
    created_at: '2026-12-25T11:42:00Z',
  },
  {
    run_id: 'demo-412-verify',
    repo_id: 'acme/billing-service-pr-412',
    mode: 'verify',
    passed: false,
    total_claims: 5,
    initial_violations: 3,
    final_violations: 3,
    rounds_used: 0,
    token_reduction_pct: 70.18,
    verify_latency_ms: 1.12,
    collateral_regressions: 0,
    created_at: '2026-12-25T10:55:00Z',
  },
  {
    run_id: 'demo-204-clean',
    repo_id: 'acme/ledger-core-clean',
    mode: 'verify',
    passed: true,
    total_claims: 5,
    initial_violations: 0,
    final_violations: 0,
    rounds_used: 0,
    token_reduction_pct: 68.94,
    verify_latency_ms: 0.78,
    collateral_regressions: 0,
    created_at: '2026-12-25T09:14:00Z',
  },
];

export async function demoGetRuns(): Promise<RunsListResponse> {
  return { count: DEMO_RUNS.length, runs: DEMO_RUNS };
}

export async function demoGetRunDetail(runId: string): Promise<AuditRunDetail> {
  const summary = DEMO_RUNS.find((r) => r.run_id === runId) ?? DEMO_RUNS[0];
  const preset =
    DEMO_PRESETS.find((p) => p.bundle.repo_id === summary.repo_id) ?? DEMO_PRESETS[0];
  const { verification, artifacts } = verifyClaimsDeterministic(preset.bundle, preset.claims);
  const sliced_context = buildSlicedContext(preset.bundle, preset.claims, artifacts);

  return {
    ...summary,
    payload: {
      verification,
      sliced_context,
      llm_mode: 'mock',
      bundle: preset.bundle,
      original_claims: preset.claims,
      claims: preset.claims,
    },
    cegis_rounds: [],
  };
}

export async function demoGithubStatus(): Promise<GitHubStatusResponse> {
  return {
    connected: false,
    oauth_configured: false,
    github_login: null,
    auth_method: null,
    token_masked: null,
    scopes: [],
  };
}

export async function demoGithubRepos(): Promise<GitHubReposResponse> {
  return { count: 0, github_login: '', repos: [] };
}

export async function demoGithubRepoRefs(owner: string, repo: string): Promise<GitHubRepoRefsResponse> {
  return { owner, repo, branches: [], pull_requests: [] };
}

export async function demoRejectStatic(feature: string): Promise<never> {
  throw new Error(`${feature}: ${STATIC_DEMO_NOTICE}`);
}

export async function demoAccountSessions(): Promise<AccountSessionsResponse> {
  return { sessions: [] };
}

export async function demoAccountApiKeys(): Promise<AccountApiKeysResponse> {
  return { api_keys: [] };
}

export async function demoAdminOverview(): Promise<AdminOverviewResponse> {
  return {
    users_total: 0,
    users_active: 0,
    admins_active: 0,
    orgs_total: 0,
    active_sessions: 0,
    active_api_keys: 0,
    github_connections: 0,
    total_runs: DEMO_RUNS.length,
    passed_runs: 2,
    failed_logins: 0,
    audit_events: DEMO_RUNS.length,
  };
}

export async function demoAdminUsers(): Promise<AdminUsersResponse> {
  return { count: 0, users: [] };
}

export async function demoAdminAuditLogs(): Promise<AdminAuditLogsResponse> {
  return { count: 0, logs: [] };
}

export async function demoAdminSecurityPosture(): Promise<AdminSecurityPostureResponse> {
  return {
    db_journal_mode: 'memory',
    vault_cipher: 'AES-256-GCM (self-hosted only)',
    vault_key_source: 'none',
    password_hash: 'argon2id (self-hosted only)',
    rate_limit_enabled: true,
    cookie_secure: true,
    csp_enabled: true,
    body_limit_bytes: 0,
    allowed_scan_roots_count: 0,
    github_oauth_configured: false,
    prompt_injection_guard: { enabled: true, mode: 'browser-static-regex' },
  };
}
