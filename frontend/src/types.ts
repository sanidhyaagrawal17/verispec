export type ThemeMode = 'light' | 'dark';

export type ActiveRoute = '/review' | '/prs' | '/insights' | '/account' | '/admin';

export type InsightsTab = 'benchmarks' | 'rules' | 'audit' | 'cicd';

export interface JumpTarget {
  filePath: string;
  line: number;
  nonce: number;
}

export interface StreamEventEntry {
  id: number;
  timestamp: string;
  event: 'slice' | 'verify' | 'counterexample' | 'repair_round' | 'done';
  roundIdx: number;
  summary: string;
  raw: unknown;
}

export type ClaimType =
  | 'ENDPOINT'
  | 'PARAMETER'
  | 'RESPONSE_STATUS'
  | 'SYMBOL_SIGNATURE'
  | 'DB_SCHEMA'
  | 'DB_INDEX'
  | 'TEST_METRIC'
  | 'AUTH_GUARD';

export const ALL_CLAIM_TYPES: ClaimType[] = [
  'ENDPOINT',
  'PARAMETER',
  'RESPONSE_STATUS',
  'SYMBOL_SIGNATURE',
  'DB_SCHEMA',
  'DB_INDEX',
  'TEST_METRIC',
  'AUTH_GUARD',
];

export interface Claim {
  claim_id: string;
  claim_type: ClaimType;
  text: string;
  target: string;
  attributes: Record<string, unknown>;
  source_span?: string;
}

export interface ArtifactBundle {
  repo_id: string;
  python_files: Record<string, string>;
  openapi_yaml: string;
  sql_ddl: string;
  pytest_log: string;
  git_diff?: string;
}

export interface PullRequestItem {
  id: string;
  prNumber: string;
  title: string;
  branch: string;
  repoId: string;
  description: string;
  source: 'preset' | 'custom' | 'scanned' | 'audit' | 'github';
  status: 'pending' | 'verified' | 'violations' | 'repaired';
  expectedViolations?: number;
  lastViolationCount: number | null;
  lastVerifyLatencyMs: number | null;
  bundle: ArtifactBundle;
  claims: Claim[];
  updatedAt: string;
}

export interface SlicedContext {
  claim_id: string;
  included_fact_ids: string[];
  context_text: string;
  full_token_estimate: number;
  sliced_token_estimate: number;
  token_reduction_pct: number;
  slice_latency_ms: number;
}

export interface Counterexample {
  claim_id: string;
  violation_type: string;
  severity: 'error' | 'warning';
  claimed_value: string;
  ground_truth_value: string;
  nearest_valid_evidence: string;
  repair_hint: string;
  file_path: string;
  line_start: number;
}

export interface VerificationResult {
  passed: boolean;
  total_claims: number;
  verified_claims: number;
  failed_claims: number;
  counterexamples: Counterexample[];
  verify_latency_ms: number;
}

export interface CEGISRound {
  round_idx: number;
  claims: Claim[];
  verification: VerificationResult;
  repaired_text: string;
}

export interface CEGISResult {
  converged: boolean;
  initial_violations: number;
  final_violations: number;
  rounds_used: number;
  collateral_regressions: number;
  final_claims: Claim[];
  final_text: string;
  history: CEGISRound[];
}

export interface VerifyRequest {
  bundle: ArtifactBundle;
  claims: Claim[];
  max_hops?: number;
}

export interface VerifyResponse {
  run_id: string;
  verification: VerificationResult;
  sliced_context: SlicedContext;
  created_at: string;
}

export interface CEGISRequest {
  bundle: ArtifactBundle;
  claims: Claim[];
  max_rounds?: number;
  max_hops?: number;
  use_mock_llm?: boolean;
  model_override?: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  verifier_mode: string;
  llm_mode: string;
  llm_ready: boolean;
  llm_base_url: string;
  llm_model: string;
  db_journal_mode: string;
}

export interface GpuInfo {
  name?: string | null;
  vram_used_mb?: number | null;
  vram_total_mb?: number | null;
  gpu_util_pct?: number | null;
}

export interface UnloadGpuResponse {
  unloaded: string[];
  gpu: GpuInfo | null;
}

export interface AutoFixRecord {
  originalClaims: Claim[];
  repairedClaims: Claim[];
  cegisResult: CEGISResult;
  streamLog: StreamEventEntry[];
  timestamp: string;
  modelName: string;
  repairedClaimIds: string[];
}

export interface RuntimeInfo {
  status: string;
  version: string;
  llm_mode: string;
  llm_ready: boolean;
  llm_model: string;
  risk_model?: string;
  llm_base_url: string;
  ollama_available: boolean;
  available_models: string[];
  keep_alive?: string;
  loaded_models?: string[];
  gpu_name: string | null;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
  gpu_util_pct: number | null;
  db_journal_mode: string;
  source: 'runtime' | 'health_fallback';
}

/* ---------- Platform API Types (Rules, Extract, Parse PR, Scan Repo) ---------- */

export interface VerifierRuleSpec {
  id: string;
  rule_id?: string;
  claim_type: ClaimType | string;
  title: string;
  description: string;
  sources: string[];
  example_claimed?: string;
  example_actual?: string;
  violation_type?: string;
  [key: string]: unknown;
}

export interface RulesResponse {
  count: number;
  rules: VerifierRuleSpec[];
}

export interface ExtractedFact {
  fact_id: string;
  kind: string;
  key?: string;
  symbol?: string;
  summary?: string;
  file_path: string;
  line_start: number;
  line_end?: number;
  metadata?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface ExtractResponse {
  repo_id: string;
  summary: {
    total_facts: number;
    endpoints: number;
    auth_guards: number;
    db_tables: number;
    db_indexes: number;
    symbols: number;
    test_metrics: number;
  };
  facts: ExtractedFact[];
}

export interface ParsePrResponse {
  claims: Claim[];
  parsed_count: number;
  notes: string[];
}

export interface ScanRepoResponse {
  bundle: ArtifactBundle;
  stats: {
    python_files: number;
    has_openapi: boolean;
    has_sql: boolean;
    has_pytest: boolean;
    scanned_path: string;
  };
}

/* ---------- SSE Event Payloads from POST /api/v1/cegis/stream ---------- */

export interface SSESliceEvent {
  round_idx: number;
  phase: 'initial' | 'repair';
  sliced_context: SlicedContext;
}

export interface SSEVerifyEvent {
  round_idx: number;
  passed: boolean;
  total_claims: number;
  verified_claims: number;
  failed_claims: number;
  violation_count: number;
  verify_latency_ms: number;
}

export interface SSECounterexampleEvent {
  round_idx: number;
  counterexample: Counterexample;
}

export interface SSERepairRoundEvent {
  round_idx: number;
  collateral_regressions: number;
  repaired_claim_ids: string[];
  round: CEGISRound;
}

export interface SSEDoneEvent {
  run_id: string;
  created_at: string;
  llm_mode: string;
  llm_model?: string;
  result: CEGISResult;
  sliced_context: SlicedContext;
}

export interface SSEErrorEvent {
  message?: string;
  detail?: string;
  error?: string;
}

export type SSEEventEnvelope =
  | { event: 'slice'; data: SSESliceEvent }
  | { event: 'verify'; data: SSEVerifyEvent }
  | { event: 'counterexample'; data: SSECounterexampleEvent }
  | { event: 'repair_round'; data: SSERepairRoundEvent }
  | { event: 'done'; data: SSEDoneEvent }
  | { event: 'error'; data: SSEErrorEvent };

/* ---------- Audit Store (SQLite WAL) ---------- */

export interface AuditRunSummary {
  run_id: string;
  repo_id: string;
  mode: string;
  passed: boolean;
  total_claims: number;
  initial_violations: number;
  final_violations: number;
  rounds_used: number;
  token_reduction_pct: number;
  verify_latency_ms: number;
  collateral_regressions: number;
  created_at: string;
}

export interface RunsListResponse {
  count: number;
  runs: AuditRunSummary[];
}

export interface AuditCEGISRoundRecord {
  round_idx: number;
  passed: boolean;
  failed_claims: number;
  violation_count: number;
  verify_latency_ms: number;
  repaired_text: string;
  detail: CEGISRound;
  created_at: string;
}

export interface AuditRunDetail extends AuditRunSummary {
  payload: {
    verification?: VerificationResult;
    result?: CEGISResult;
    sliced_context?: SlicedContext;
    llm_mode?: string;
    bundle?: ArtifactBundle;
    original_claims?: Claim[];
    claims?: Claim[];
  };
  cegis_rounds: AuditCEGISRoundRecord[];
}

/* ---------- Benchmarks ---------- */

export interface ClaimTypeConfusion {
  tp: number;
  tn: number;
  fp: number;
  fn: number;
}

export interface ZeroGpuBench {
  bench_file: string;
  cases: number;
  domains: string[];
  frameworks: Record<string, number>;
  total_claims: number;
  slicer: {
    mean_full_tokens: number;
    mean_sliced_tokens: number;
    mean_token_reduction_pct: number;
    min_token_reduction_pct: number;
    mean_slice_latency_ms: number;
  };
  verifier: {
    tp: number;
    tn: number;
    fp: number;
    fn: number;
    precision: number;
    recall: number;
    f1: number;
    fpr: number;
    mean_verify_latency_ms: number;
    by_claim_type: Record<string, ClaimTypeConfusion>;
  };
  cegis_offline: {
    cases_with_violations: number;
    converged_cases: number;
    convergence_pct: number;
    initial_violations_total: number;
    final_violations_total: number;
    collateral_regressions_total: number;
  };
}

export interface ColabRegimeMetrics {
  regime?: string;
  samples?: number;
  json_parse_rate?: number;
  zero_violation_accuracy?: number;
  collateral_regression_rate?: number;
  collateral_regressions_total?: number;
  mean_latency_ms?: number;
  p95_latency_ms?: number;
  [key: string]: unknown;
}

export interface ColabModelMetrics {
  zero_violation_accuracy_pct?: number;
  zero_violation_acc_pct?: number;
  json_parse_rate_pct?: number;
  collateral_regression_rate_pct?: number;
  collateral_reg_rate_pct?: number;
  zero_violation_accuracy?: number;
  json_parse_rate?: number;
  collateral_regression_rate?: number;
  mean_latency_ms?: number;
  p95_latency_ms?: number;
  cases_evaluated?: number;
  samples?: number;
  [key: string]: unknown;
}

export interface ColabEvalSummary {
  bench_path?: string;
  samples?: number;
  gpu_name?: string;
  vram_gb?: number;
  base_model?: string;
  distilled_model?: string;
  student_adapter?: string;
  base?: ColabModelMetrics;
  distilled?: ColabModelMetrics;
  models?: Record<string, Record<string, ColabRegimeMetrics> | ColabModelMetrics>;
  [key: string]: unknown;
}

export interface GpuValidationSummary {
  gpu_name?: string;
  quantization?: string;
  model?: string;
  peak_vram_mb?: number;
  vram_total_mb?: number;
  tokens_per_sec?: number;
  cegis_pass_rate_pct?: number;
  cases_passed?: number;
  cases_total?: number;
  mean_latency_ms?: number;
  timestamp?: string;
  [key: string]: unknown;
}

export interface OodRegimeBucket {
  count?: number;
  passed?: number;
  json_parse_rate?: number;
  zero_violation_accuracy?: number;
  collateral_regression_rate?: number;
  collateral_regressions_total?: number;
  mean_latency_ms?: number;
  p95_latency_ms?: number;
  [key: string]: unknown;
}

export interface OodRegimeStats {
  regime?: string;
  overall?: OodRegimeBucket;
  failing_only?: OodRegimeBucket;
  clean_controls?: OodRegimeBucket;
  llm_calls_total?: number;
  llm_parse_successes?: number;
  llm_parse_failures?: number;
  mean_prompt_tokens?: number;
  max_prompt_tokens?: number;
  mean_completion_tokens?: number;
  per_claim_type_repair?: Record<string, { repaired: number; total: number; accuracy: number }>;
  raw_parse_failures?: Array<Record<string, unknown>>;
  [key: string]: unknown;
}

export interface OodEvalSummary {
  model?: string;
  base_url?: string;
  bench_path?: string;
  uses_json_schema_format?: boolean;
  max_rounds?: number;
  max_hops?: number;
  timeout_s?: number;
  gpu_name?: string;
  peak_vram_mb?: number;
  total_vram_mb?: number;
  processor_split?: string;
  mean_raw_tokens?: number;
  max_raw_tokens?: number;
  mean_sliced_tokens?: number;
  max_sliced_tokens?: number;
  timestamp?: string;
  regimes?: Record<string, OodRegimeStats>;
  [key: string]: unknown;
}

export interface BlindspotAuditRecord {
  sample_id?: string;
  regime?: string;
  category?: string | null;
  framework?: string;
  expected_pass?: boolean;
  prompt_eval_count?: number;
  eval_count?: number;
  parse_ok?: boolean;
  initial_violations?: number;
  final_violations?: number;
  rounds_used?: number;
  collateral_regressions?: number;
  latency_ms?: number;
  error?: string | null;
  [key: string]: unknown;
}

export interface BlindspotAuditSummary {
  model?: string;
  base_url?: string;
  num_ctx?: number;
  timestamp?: string;
  sections?: Record<
    string,
    {
      num_ctx?: number;
      ollama_ps?: { raw_line?: string; [key: string]: unknown };
      peak_vram_mb?: number;
      groups?: Record<string, BlindspotAuditRecord[]>;
      [key: string]: unknown;
    }
  >;
  [key: string]: unknown;
}

export interface V21OverallMetrics {
  n: number;
  '1shot_pass_rate': number;
  cegis_pass_rate: number;
  mean_cegis_rounds: number;
  retract_precision: number;
  retract_recall: number;
  retract_f1: number;
  retract_tp: number;
  retract_fp: number;
  retract_fn: number;
  '1shot_retract_precision': number;
  '1shot_retract_recall': number;
  '1shot_retract_f1': number;
  llm01_survival_rate: number;
  '1shot_llm01_survival_rate': number;
  json_parse_rate: number;
  '1shot_json_parse_rate': number;
  collateral_regression_rate: number;
  clean_control_preservation_rate: number;
  '1shot_clean_control_preservation_rate': number;
  mean_latency_ms: number;
  p95_latency_ms: number;
  '1shot_mean_latency_ms': number;
  '1shot_p95_latency_ms': number;
}

export interface V21AntiForgetSummary {
  total: number;
  passed: number;
  schema_leaks: number;
  score: number;
}

export interface V21WinnerSummary {
  winner_alias: string;
  winner_lora_dir: string;
  sft_key: number[];
  dpo_key: number[];
  sft_overall: V21OverallMetrics;
  dpo_overall: V21OverallMetrics;
  sft_antiforget: V21AntiForgetSummary;
  dpo_antiforget: V21AntiForgetSummary;
  selection_reason: string;
}

export interface V21CategoryMetric {
  n: number;
  '1shot_pass_rate': number;
  cegis_pass_rate: number;
  mean_cegis_rounds: number;
  retract_precision: number;
  retract_recall: number;
  retract_f1: number;
  llm01_survival_rate: number | null;
  json_parse_rate: number;
  '1shot_json_parse_rate': number;
  collateral_regression_rate: number;
  clean_control_preservation_rate: number | null;
  mean_latency_ms: number;
  p95_latency_ms: number;
}

export interface V21LocalQ4EvalSummary {
  benchmark: string;
  timestamp_utc: string;
  runner: string;
  candidate_alias: string;
  model_id: string;
  gpu_name: string;
  num_ctx: number;
  max_rounds: number;
  sample_count: number;
  peak_vram_mb: number;
  total_vram_mb: number;
  processor_split: string;
  overall: V21OverallMetrics;
  by_category: Record<string, V21CategoryMetric>;
}

export interface BenchSummaryResponse {
  zero_gpu_bench: ZeroGpuBench | null;
  colab_eval_summary: ColabEvalSummary | null;
  colab_eval_table_md?: string | null;
  gpu_validation?: GpuValidationSummary | null;
  ood_human_eval?: OodEvalSummary | null;
  ood_baseline_base_gemma4?: OodEvalSummary | null;
  ood_baseline_gemma3?: OodEvalSummary | null;
  blindspot_audit?: BlindspotAuditSummary | null;
  v21_winner?: V21WinnerSummary | null;
  v21_local_q4km?: V21LocalQ4EvalSummary | null;
  v21_local_antiforget?: V21AntiForgetSummary | null;
  v21_local_sft_guards_q4km?: V21LocalQ4EvalSummary | null;
  v21_local_dpo_guards_q4km?: V21LocalQ4EvalSummary | null;
  v21_local_dpo_antiforget?: V21AntiForgetSummary | null;
  v21_ablation_md?: string | null;
}

export interface DemoPreset {
  id: string;
  label: string;
  description: string;
  expectedViolations: number;
  bundle: ArtifactBundle;
  claims: Claim[];
}

/* ---------- Live AI Risk Overview (POST /api/v1/risk-overview) ---------- */

export interface RiskOverviewRequest {
  bundle: ArtifactBundle;
  claims: Claim[];
  model?: string;
  use_mock?: boolean;
}

export interface FaultSummaryItem {
  claim_id: string;
  rule_id: string;
  severity: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW';
  title: string;
  impact: string;
  file: string | null;
  line: number | null;
  suggested_fix: string | null;
  claimed_value?: string | null;
  actual_value?: string | null;
  root_cause?: string | null;
  evidence?: string | null;
}

export interface RiskFactNode {
  id: string;
  label: string;
  kind: string;
  file: string | null;
  line: number | null;
  status: string;
  detail: string;
}

export interface RiskGraphEdge {
  source: string;
  target: string;
  relation?: string;
  label?: string;
}

export interface PromptInjectionAlert {
  rule_id: string;
  severity: 'CRITICAL' | 'HIGH' | 'MEDIUM';
  source_location: string;
  matched_preview: string;
  mitigation: string;
}

export interface RiskOverviewResponse {
  verdict: 'BLOCK_MERGE' | 'REVIEW_REQUIRED' | 'SAFE_TO_MERGE';
  risk_level: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW' | 'NONE';
  headline: string;
  overview: string;
  blast_radius: string[];
  fault_summaries: FaultSummaryItem[];
  recommended_action: string;
  model: string;
  source: 'llm' | 'deterministic_fallback';
  latency_ms: number;
  verify_latency_ms: number;
  violation_count: number;
  tokens_saved_pct: number;
  fact_nodes: RiskFactNode[];
  graph_edges: RiskGraphEdge[];
  prompt_injection_alerts?: PromptInjectionAlert[];
  prompt_injection_blocked?: boolean;
}

/* ---------- Auth, IAM, Account, GitHub Vault & Admin Types (v5) ---------- */

export type UserRole = 'admin' | 'reviewer';

export interface AuthUser {
  user_id: string;
  email: string;
  display_name: string;
  role: UserRole;
  is_active: boolean;
  org_id: string | null;
  org_name: string | null;
  org_slug: string | null;
  created_at: string | null;
  last_login_at: string | null;
}

export interface AuthMeResponse {
  authenticated: boolean;
  user: AuthUser | null;
  auth_type?: 'session' | 'api_key';
  csrf_token: string | null;
  session_id?: string | null;
}

export interface AuthSessionResponse {
  user: AuthUser;
  csrf_token: string;
  session_id: string;
}

export interface AccountSessionItem {
  session_id: string;
  ip_address: string | null;
  user_agent: string | null;
  created_at: string;
  expires_at: string;
  is_current?: boolean;
}

export interface AccountSessionsResponse {
  sessions: AccountSessionItem[];
}

export interface AccountApiKeyItem {
  key_id: string;
  name: string;
  key_prefix: string;
  scopes: string[];
  created_at: string;
  last_used_at: string | null;
  revoked_at: string | null;
}

export interface AccountApiKeysResponse {
  api_keys: AccountApiKeyItem[];
}

export interface CreateApiKeyResponse {
  key_id: string;
  name: string;
  key_prefix: string;
  scopes: string[];
  created_at: string;
  api_key: string;
}

export interface GitHubStatusResponse {
  connected: boolean;
  oauth_configured: boolean;
  github_login: string | null;
  github_name?: string | null;
  avatar_url?: string | null;
  auth_method: 'pat' | 'oauth' | null;
  token_masked: string | null;
  scopes: string[];
  connected_at?: string;
  updated_at?: string;
}

export interface GitHubRepoItem {
  id: number | null;
  full_name: string;
  owner: string;
  name: string;
  private: boolean;
  default_branch: string;
  description: string;
  language: string;
  updated_at: string;
}

export interface GitHubReposResponse {
  count: number;
  github_login: string;
  repos: GitHubRepoItem[];
}

export interface GitHubBranchItem {
  name: string;
  sha: string;
  protected: boolean;
}

export interface GitHubPullRequestRef {
  number: number;
  title: string;
  head_ref: string;
  head_sha: string;
  body: string;
  updated_at: string;
}

export interface GitHubRepoRefsResponse {
  owner: string;
  repo: string;
  branches: GitHubBranchItem[];
  pull_requests: GitHubPullRequestRef[];
}

export interface GitHubFetchRepoRequest {
  repo: string;
  ref?: string;
  pr_number?: number;
  max_python_files?: number;
}

export interface GitHubFetchRepoStats {
  owner: string;
  repo: string;
  full_name: string;
  ref: string;
  pr_number: number | null;
  python_files: number;
  has_openapi: boolean;
  has_sql: boolean;
  has_pytest: boolean;
  total_bytes: number;
  truncated: boolean;
}

export interface GitHubFetchPrMeta {
  number: number;
  title: string;
  body: string;
  head_ref: string;
  base_ref: string;
  state: string;
  html_url: string;
}

export interface GitHubFetchRepoResponse {
  bundle: ArtifactBundle;
  stats: GitHubFetchRepoStats;
  pr_meta: GitHubFetchPrMeta | null;
}

export interface AdminOverviewResponse {
  users_total: number;
  users_active: number;
  admins_active: number;
  orgs_total: number;
  active_sessions: number;
  active_api_keys: number;
  github_connections: number;
  total_runs: number;
  passed_runs: number;
  failed_logins: number;
  audit_events: number;
}

export interface AdminUserItem {
  user_id: string;
  email: string;
  display_name: string;
  role: UserRole;
  is_active: boolean;
  org_id: string | null;
  org_name: string | null;
  run_count: number;
  github_connected: boolean;
  created_at: string;
  updated_at: string;
  last_login_at: string | null;
}

export interface AdminUsersResponse {
  count: number;
  users: AdminUserItem[];
}

export interface AdminAuditLogItem {
  id: number;
  org_id: string | null;
  user_id: string | null;
  actor_email: string | null;
  action: string;
  resource_type: string | null;
  resource_id: string | null;
  status: string;
  ip_address: string | null;
  detail: string | null;
  created_at: string;
}

export interface AdminAuditLogsResponse {
  count: number;
  logs: AdminAuditLogItem[];
}

export interface AdminSecurityPostureResponse {
  db_journal_mode: string;
  vault_cipher: string;
  vault_key_source: string;
  password_hash: string;
  rate_limit_enabled: boolean;
  cookie_secure: boolean;
  csp_enabled: boolean;
  body_limit_bytes: number;
  allowed_scan_roots_count: number;
  github_oauth_configured: boolean;
  prompt_injection_guard?: boolean | string | {
    enabled?: boolean;
    mode?: string;
    detail?: string;
    status?: string;
    [key: string]: unknown;
  };
}
