import { useState } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  PanelRightOpen,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Wrench,
} from 'lucide-react';
import type { FaultSummaryItem, PromptInjectionAlert, RiskOverviewResponse } from '../types';

export interface AiRiskOverviewProps {
  overview: RiskOverviewResponse | null;
  loading: boolean;
  error: string | null;
  activeModelName: string;
  onRegenerate: () => void;
  onJumpToLocation: (filePath: string, line: number) => void;
  mode?: 'strip' | 'panel';
  summaryOpen?: boolean;
  onToggleSummary?: () => void;
  onOpenSecurity?: () => void;
}

function severityBadgeClass(sev: FaultSummaryItem['severity']): string {
  switch (sev) {
    case 'CRITICAL':
      return 'bg-rose-600/10 text-rose-700 ring-rose-600/25 dark:bg-rose-500/15 dark:text-rose-300 dark:ring-rose-500/30';
    case 'HIGH':
      return 'bg-orange-600/10 text-orange-700 ring-orange-600/25 dark:bg-orange-500/15 dark:text-orange-300 dark:ring-orange-500/30';
    case 'MEDIUM':
      return 'bg-amber-600/10 text-amber-800 ring-amber-600/25 dark:bg-amber-500/15 dark:text-amber-300 dark:ring-amber-500/30';
    default:
      return 'bg-[var(--vs-hover)] text-[var(--vs-muted)] ring-[var(--vs-border-strong)]';
  }
}

function getVerdictBandStyle(verdict: RiskOverviewResponse['verdict'] | undefined): string {
  if (verdict === 'BLOCK_MERGE') {
    return 'border-l-rose-500 bg-rose-50/70 dark:bg-rose-950/20';
  }
  if (verdict === 'REVIEW_REQUIRED') {
    return 'border-l-amber-500 bg-amber-50/70 dark:bg-amber-950/20';
  }
  if (verdict === 'SAFE_TO_MERGE') {
    return 'border-l-emerald-500 bg-emerald-50/70 dark:bg-emerald-950/20';
  }
  return 'border-l-[var(--vs-border-strong)] bg-[var(--vs-surface)]';
}

function renderVerdictBadge(
  overview: RiskOverviewResponse | null,
  loading: boolean,
) {
  const verdict = overview?.verdict;
  if (loading && !overview) {
    return (
      <span className="inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide text-[var(--vs-muted)] ring-1 ring-inset ring-[var(--vs-border-strong)]">
        <Sparkles className="h-3 w-3 vs-pulse" />
        Analyzing
      </span>
    );
  }
  if (verdict === 'BLOCK_MERGE') {
    return (
      <span className="inline-flex shrink-0 items-center gap-1 rounded bg-rose-600/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide text-rose-700 ring-1 ring-inset ring-rose-600/25 dark:bg-rose-500/15 dark:text-rose-300 dark:ring-rose-500/30">
        <ShieldAlert className="h-3 w-3" />
        Block Merge
      </span>
    );
  }
  if (verdict === 'REVIEW_REQUIRED') {
    return (
      <span className="inline-flex shrink-0 items-center gap-1 rounded bg-amber-600/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide text-amber-800 ring-1 ring-inset ring-amber-600/25 dark:bg-amber-500/15 dark:text-amber-300 dark:ring-amber-500/30">
        <AlertTriangle className="h-3 w-3" />
        Review Required
      </span>
    );
  }
  if (verdict === 'SAFE_TO_MERGE') {
    return (
      <span className="inline-flex shrink-0 items-center gap-1 rounded bg-emerald-600/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide text-emerald-800 ring-1 ring-inset ring-emerald-600/25 dark:bg-emerald-500/15 dark:text-emerald-300 dark:ring-emerald-500/30">
        <ShieldCheck className="h-3 w-3" />
        Safe to Merge
      </span>
    );
  }
  return (
    <span className="inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide text-[var(--vs-muted)] ring-1 ring-inset ring-[var(--vs-border)]">
      AI Summary
    </span>
  );
}

function getHeadline(
  overview: RiskOverviewResponse | null,
  loading: boolean,
  error: string | null,
  activeModelName: string,
): string {
  if (overview) return overview.headline;
  if (loading) return `Synthesizing risk overview with ${activeModelName}...`;
  if (error) return `Risk overview unavailable (${error})`;
  return 'Ready to evaluate PR claims against ground-truth code.';
}

export function AiRiskSummaryStrip({
  overview,
  loading,
  error,
  activeModelName,
  onRegenerate,
  summaryOpen = false,
  onToggleSummary,
  onOpenSecurity,
}: Omit<AiRiskOverviewProps, 'mode' | 'onJumpToLocation'>) {
  const injectionAlerts: PromptInjectionAlert[] = overview?.prompt_injection_alerts ?? [];
  const injectionBlocked = Boolean(overview?.prompt_injection_blocked);
  const hasInjection = injectionAlerts.length > 0 || injectionBlocked;
  const headline = getHeadline(overview, loading, error, activeModelName);
  const bandStyle = getVerdictBandStyle(overview?.verdict);

  return (
    <section
      aria-label="AI Risk Verdict Strip"
      className={`flex min-h-[36px] shrink-0 flex-wrap items-center justify-between gap-x-2.5 gap-y-1 overflow-hidden border-b border-l-[3px] border-b-[var(--vs-border)] px-4 py-1 transition-colors sm:flex-nowrap ${bandStyle}`}
    >
      <div className="flex min-w-0 flex-1 basis-[180px] items-center gap-2">
        {renderVerdictBadge(overview, loading)}
        <p className="min-w-0 flex-1 truncate text-[12.5px] font-medium text-[var(--vs-ink)]">
          {headline}
        </p>
        {hasInjection && (
          <button
            type="button"
            onClick={onOpenSecurity ?? onToggleSummary}
            className="inline-flex h-[22px] shrink-0 items-center gap-1 whitespace-nowrap rounded border border-amber-500/40 bg-amber-500/10 px-1.5 font-mono text-[10px] font-semibold text-amber-800 transition-colors hover:bg-amber-500/20 dark:text-amber-300"
            title="View OWASP LLM01 prompt injection findings in Summary inspector"
          >
            <ShieldAlert className="h-3 w-3" />
            <span>
              LLM01{injectionAlerts.length > 0 ? ` · ${injectionAlerts.length}` : ''}
            </span>
          </button>
        )}
      </div>

      <div className="flex shrink-0 items-center gap-1.5">
        {loading && (
          <span className="hidden items-center gap-1 font-mono text-[10.5px] text-[var(--vs-muted)] md:inline-flex">
            <span className="h-1.5 w-1.5 rounded-full bg-amber-500 vs-pulse" />
            <span>{activeModelName}</span>
          </span>
        )}

        <button
          type="button"
          onClick={onRegenerate}
          disabled={loading}
          className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)] disabled:opacity-40"
          title="Regenerate AI Summary"
          aria-label="Regenerate AI Summary"
        >
          <RefreshCw className={`h-3 w-3 ${loading ? 'animate-spin' : ''}`} />
        </button>

        <button
          type="button"
          onClick={onToggleSummary}
          aria-expanded={summaryOpen}
          className={`inline-flex h-6 shrink-0 items-center gap-1 whitespace-nowrap rounded border px-2 text-[11px] font-medium transition-colors ${
            summaryOpen
              ? 'border-[var(--vs-border-strong)] bg-[var(--vs-surface)] text-[var(--vs-ink)]'
              : 'border-transparent text-[var(--vs-muted)] hover:border-[var(--vs-border)] hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]'
          }`}
          title={summaryOpen ? 'Switch away from AI Summary tab' : 'Open AI Summary in side inspector'}
        >
          <PanelRightOpen className="h-3 w-3" />
          <span>AI Summary</span>
        </button>
      </div>
    </section>
  );
}

export function AiRiskSummaryPanel({
  overview,
  loading,
  error,
  activeModelName,
  onRegenerate,
  onJumpToLocation,
}: Omit<AiRiskOverviewProps, 'mode' | 'summaryOpen' | 'onToggleSummary' | 'onOpenSecurity'>) {
  const [showAllInjections, setShowAllInjections] = useState(false);

  const injectionAlerts: PromptInjectionAlert[] = overview?.prompt_injection_alerts ?? [];
  const injectionBlocked = Boolean(overview?.prompt_injection_blocked);
  const showInjectionCallout = injectionAlerts.length > 0 || injectionBlocked;
  const visibleInjectionAlerts = showAllInjections
    ? injectionAlerts
    : injectionAlerts.slice(0, 4);
  const hiddenInjectionCount = Math.max(0, injectionAlerts.length - visibleInjectionAlerts.length);

  const verdict = overview?.verdict;
  const headline = getHeadline(overview, loading, error, activeModelName);
  const latencySec = overview ? `${(overview.latency_ms / 1000).toFixed(1)}s` : null;

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-[var(--vs-surface)]">
      {/* Compact Inspector Panel Header */}
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--vs-border)] px-3.5 py-2">
        <div className="flex min-w-0 items-center gap-2">
          {renderVerdictBadge(overview, loading)}
          <span className="truncate font-mono text-[10.5px] tabular-nums text-[var(--vs-subtle)]">
            {loading
              ? `Analyzing…`
              : overview
                ? `${overview.model}${latencySec ? ` · ${latencySec}` : ''}${
                    overview.source === 'deterministic_fallback' ? ' · fallback' : ' · live'
                  }`
                : activeModelName}
          </span>
        </div>

        <button
          type="button"
          onClick={onRegenerate}
          disabled={loading}
          className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)] disabled:opacity-40"
          title="Regenerate AI Risk Overview"
          aria-label="Regenerate AI Risk Overview"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
        </button>
      </div>

      {/* Scrollable Summary Content */}
      <div className="thin-scroll min-h-0 flex-1 space-y-3 overflow-y-auto px-3.5 py-3">
        {/* Headline & Executive Narrative */}
        <div className="space-y-1.5">
          <h2 className="min-w-0 text-[13px] font-semibold leading-snug text-[var(--vs-ink)] [overflow-wrap:anywhere]">
            {headline}
          </h2>
          {overview?.overview && (
            <p className="min-w-0 text-[12px] leading-[1.55] text-[var(--vs-muted)] [overflow-wrap:anywhere]">
              {overview.overview}
            </p>
          )}
        </div>

        {/* Blast Radius Tags */}
        {overview && overview.blast_radius.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5">
            {overview.blast_radius.map((item, idx) => (
              <span
                key={`${item}-${idx}`}
                className="min-w-0 rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--vs-muted)] [overflow-wrap:anywhere]"
              >
                {item}
              </span>
            ))}
          </div>
        )}

        {/* OWASP LLM01 Indirect Prompt Injection Neutralization Callout */}
        {showInjectionCallout && (
          <div
            role="alert"
            aria-label="Indirect Prompt Injection Neutralized"
            className="rounded-md border border-amber-500/35 bg-amber-50/40 px-3 py-2.5 dark:bg-amber-950/15"
          >
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
                <span className="text-[11.5px] font-semibold text-[var(--vs-ink)]">
                  Prompt Injection Neutralized (OWASP LLM01)
                </span>
              </div>
              {injectionAlerts.length > 4 && (
                <button
                  type="button"
                  onClick={() => setShowAllInjections((prev) => !prev)}
                  className="inline-flex items-center rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]"
                >
                  {showAllInjections ? 'Show less' : `+${hiddenInjectionCount} more`}
                </button>
              )}
            </div>

            <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
              {injectionAlerts.length > 0 && (
                <span className="inline-flex shrink-0 items-center rounded bg-amber-600/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-800 ring-1 ring-inset ring-amber-600/25 dark:bg-amber-500/15 dark:text-amber-300 dark:ring-amber-500/30">
                  {injectionAlerts.length} pattern(s) isolated
                </span>
              )}
              {injectionBlocked && (
                <span className="inline-flex shrink-0 items-center rounded bg-rose-600/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-rose-700 ring-1 ring-inset ring-rose-600/25 dark:bg-rose-500/15 dark:text-rose-300 dark:ring-rose-500/30">
                  Output Spoof Blocked
                </span>
              )}
            </div>

            <p className="mt-1.5 text-[11px] leading-[1.45] text-[var(--vs-muted)] [overflow-wrap:anywhere]">
              Suspicious instruction patterns were detected in uploaded artifacts. Untrusted inputs
              were isolated inside a nonce-delimited envelope while deterministic checks stayed
              protected.
            </p>

            {visibleInjectionAlerts.length > 0 && (
              <ul className="mt-2 space-y-1.5">
                {visibleInjectionAlerts.map((alert, idx) => (
                  <li
                    key={`${alert.rule_id}-${alert.source_location}-${idx}`}
                    className="space-y-1 rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 py-1.5"
                  >
                    <div className="flex min-w-0 flex-wrap items-center gap-1.5 font-mono text-[10px]">
                      <span
                        className={`inline-flex shrink-0 rounded px-1 py-0.5 text-[9.5px] font-semibold uppercase tracking-wide ring-1 ring-inset ${severityBadgeClass(alert.severity)}`}
                      >
                        {alert.severity}
                      </span>
                      <span className="min-w-0 max-w-full font-semibold text-[var(--vs-ink)] [overflow-wrap:anywhere]">{alert.rule_id}</span>
                      <span className="text-[var(--vs-subtle)]">·</span>
                      <span className="min-w-0 text-[var(--vs-muted)] [overflow-wrap:anywhere]">
                        {alert.source_location}
                      </span>
                    </div>
                    {alert.matched_preview && (
                      <code className="block w-full rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--vs-ink)] [overflow-wrap:anywhere]">
                        {alert.matched_preview}
                      </code>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}

        {/* Fault Cards */}
        {overview && overview.fault_summaries.length > 0 ? (
          <div className="space-y-2.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-mono uppercase tracking-wide text-[var(--vs-subtle)]">
                Fault Diagnostics
              </span>
              <span className="font-mono tabular-nums text-[var(--vs-subtle)]">
                {overview.fault_summaries.length}
              </span>
            </div>

            {overview.fault_summaries.map((fault, idx) => {
              const hasLoc = Boolean(
                fault.file && Number.isSafeInteger(fault.line) && (fault.line as number) > 0,
              );
              const hasClaimActual = Boolean(fault.claimed_value || fault.actual_value);
              const showRootCause = Boolean(
                fault.root_cause &&
                  fault.root_cause.trim() &&
                  fault.root_cause.trim() !== fault.impact.trim(),
              );

              return (
                <article
                  key={`${fault.claim_id}-${fault.rule_id}-${idx}`}
                  className="flex min-w-0 flex-col gap-2 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)]/55 p-2.5"
                >
                  <div className="flex flex-wrap items-start justify-between gap-1.5">
                    <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1.5">
                      <span
                        className={`inline-flex shrink-0 rounded px-1.5 py-0.5 font-mono text-[9.5px] font-semibold uppercase tracking-wide ring-1 ring-inset ${severityBadgeClass(fault.severity)}`}
                      >
                        {fault.severity}
                      </span>
                      <span className="min-w-0 max-w-full font-mono text-[11px] font-semibold text-[var(--vs-ink)] [overflow-wrap:anywhere]">
                        {fault.claim_id}
                      </span>
                      <span className="min-w-0 font-mono text-[10px] text-[var(--vs-subtle)] [overflow-wrap:anywhere]">
                        {fault.rule_id}
                      </span>
                    </div>

                    {hasLoc && (
                      <button
                        type="button"
                        onClick={() => {
                          if (
                            fault.file &&
                            Number.isSafeInteger(fault.line) &&
                            (fault.line as number) > 0
                          ) {
                            onJumpToLocation(fault.file, fault.line as number);
                          }
                        }}
                        className="inline-flex max-w-full shrink-0 items-center gap-1 rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--vs-ink)] transition-colors hover:border-[var(--vs-border-strong)] hover:bg-[var(--vs-hover)]"
                        title="Jump to source line in Code Canvas"
                      >
                        <span className="truncate">
                          {fault.file}:{fault.line}
                        </span>
                        <ArrowUpRight className="h-3 w-3 shrink-0" />
                      </button>
                    )}
                  </div>

                  <h3 className="min-w-0 text-[12px] font-semibold leading-snug text-[var(--vs-ink)] [overflow-wrap:anywhere]">
                    {fault.title}
                  </h3>

                  {hasClaimActual && (
                    <div className="space-y-1.5">
                      {fault.claimed_value && (
                        <div className="rounded border border-rose-500/25 bg-rose-500/10 px-2 py-1.5 text-[11px] leading-snug text-rose-800 dark:text-rose-200">
                          <div className="font-mono text-[9.5px] font-semibold uppercase tracking-wide opacity-80">
                            - Claimed
                          </div>
                          <div className="mt-0.5 font-mono text-[10.5px] [overflow-wrap:anywhere]">
                            {fault.claimed_value}
                          </div>
                        </div>
                      )}
                      {fault.actual_value && (
                        <div className="rounded border border-emerald-500/25 bg-emerald-500/10 px-2 py-1.5 text-[11px] leading-snug text-emerald-900 dark:text-emerald-200">
                          <div className="font-mono text-[9.5px] font-semibold uppercase tracking-wide opacity-80">
                            + Actual Code
                          </div>
                          <div className="mt-0.5 font-mono text-[10.5px] [overflow-wrap:anywhere]">
                            {fault.actual_value}
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  <div className="space-y-1 text-[11.5px] leading-[1.45] text-[var(--vs-muted)] [overflow-wrap:anywhere]">
                    <p>
                      <span className="font-semibold text-[var(--vs-ink)]">Impact: </span>
                      {fault.impact}
                    </p>
                    {showRootCause && (
                      <p>
                        <span className="font-semibold text-[var(--vs-ink)]">Root cause: </span>
                        {fault.root_cause}
                      </p>
                    )}
                    {fault.evidence && (
                      <div className="rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 py-1 font-mono text-[10px] text-[var(--vs-muted)] [overflow-wrap:anywhere]">
                        {fault.evidence}
                      </div>
                    )}
                  </div>

                  {fault.suggested_fix && (
                    <div className="flex items-start gap-1.5 rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 py-1.5 text-[11px] leading-snug text-[var(--vs-ink)]">
                      <Wrench className="mt-0.5 h-3 w-3 shrink-0 text-[var(--vs-subtle)]" />
                      <span className="min-w-0 [overflow-wrap:anywhere]">
                        <span className="font-semibold">Fix: </span>
                        <span className="text-[var(--vs-muted)]">{fault.suggested_fix}</span>
                      </span>
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        ) : verdict === 'SAFE_TO_MERGE' ? (
          <div className="flex items-start gap-2 rounded-md border border-emerald-500/25 bg-emerald-500/5 px-3 py-2 text-[11.5px] leading-snug text-emerald-800 dark:text-emerald-200">
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400" />
            <span>All PR claims match verified ground-truth artifacts with zero detected faults.</span>
          </div>
        ) : null}

        {/* Overall Recommended Action Callout */}
        {overview?.recommended_action && (
          <div className="flex items-start gap-2 rounded-md border border-[var(--vs-border-strong)] bg-[var(--vs-canvas)] px-3 py-2.5 text-[11.5px] leading-[1.45]">
            <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--vs-ink)]" />
            <div className="min-w-0 [overflow-wrap:anywhere]">
              <span className="font-semibold text-[var(--vs-ink)]">Recommended Action: </span>
              <span className="text-[var(--vs-muted)]">{overview.recommended_action}</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export function AiRiskOverview({ mode = 'panel', ...props }: AiRiskOverviewProps) {
  if (mode === 'strip') {
    return (
      <AiRiskSummaryStrip
        overview={props.overview}
        loading={props.loading}
        error={props.error}
        activeModelName={props.activeModelName}
        onRegenerate={props.onRegenerate}
        summaryOpen={props.summaryOpen}
        onToggleSummary={props.onToggleSummary}
        onOpenSecurity={props.onOpenSecurity}
      />
    );
  }
  return (
    <AiRiskSummaryPanel
      overview={props.overview}
      loading={props.loading}
      error={props.error}
      activeModelName={props.activeModelName}
      onRegenerate={props.onRegenerate}
      onJumpToLocation={props.onJumpToLocation}
    />
  );
}
