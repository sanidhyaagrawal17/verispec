import { useState } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  ChevronDown,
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

export function AiRiskOverview({
  overview,
  loading,
  error,
  activeModelName,
  onRegenerate,
  onJumpToLocation,
}: AiRiskOverviewProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [showAllInjections, setShowAllInjections] = useState(false);

  const injectionAlerts: PromptInjectionAlert[] = overview?.prompt_injection_alerts ?? [];
  const injectionBlocked = Boolean(overview?.prompt_injection_blocked);
  const showInjectionCallout = injectionAlerts.length > 0 || injectionBlocked;
  const visibleInjectionAlerts = showAllInjections
    ? injectionAlerts
    : injectionAlerts.slice(0, 4);
  const hiddenInjectionCount = Math.max(0, injectionAlerts.length - visibleInjectionAlerts.length);

  const verdict = overview?.verdict;
  const bandStyle =
    verdict === 'BLOCK_MERGE'
      ? 'border-l-rose-500 bg-rose-50/70 dark:bg-rose-950/20'
      : verdict === 'REVIEW_REQUIRED'
        ? 'border-l-amber-500 bg-amber-50/70 dark:bg-amber-950/20'
        : verdict === 'SAFE_TO_MERGE'
          ? 'border-l-emerald-500 bg-emerald-50/70 dark:bg-emerald-950/20'
          : 'border-l-[var(--vs-border-strong)] bg-[var(--vs-surface)]';

  const verdictBadge = (() => {
    if (loading && !overview) {
      return (
        <span className="inline-flex shrink-0 items-center gap-1.5 rounded px-1.5 py-0.5 font-mono text-[10.5px] font-semibold uppercase tracking-wide text-[var(--vs-muted)] ring-1 ring-inset ring-[var(--vs-border-strong)]">
          <Sparkles className="h-3 w-3 vs-pulse" />
          Analyzing
        </span>
      );
    }
    if (verdict === 'BLOCK_MERGE') {
      return (
        <span className="inline-flex shrink-0 items-center gap-1 rounded bg-rose-600/10 px-1.5 py-0.5 font-mono text-[10.5px] font-semibold uppercase tracking-wide text-rose-700 ring-1 ring-inset ring-rose-600/25 dark:bg-rose-500/15 dark:text-rose-300 dark:ring-rose-500/30">
          <ShieldAlert className="h-3 w-3" />
          Block Merge
        </span>
      );
    }
    if (verdict === 'REVIEW_REQUIRED') {
      return (
        <span className="inline-flex shrink-0 items-center gap-1 rounded bg-amber-600/10 px-1.5 py-0.5 font-mono text-[10.5px] font-semibold uppercase tracking-wide text-amber-800 ring-1 ring-inset ring-amber-600/25 dark:bg-amber-500/15 dark:text-amber-300 dark:ring-amber-500/30">
          <AlertTriangle className="h-3 w-3" />
          Review Required
        </span>
      );
    }
    if (verdict === 'SAFE_TO_MERGE') {
      return (
        <span className="inline-flex shrink-0 items-center gap-1 rounded bg-emerald-600/10 px-1.5 py-0.5 font-mono text-[10.5px] font-semibold uppercase tracking-wide text-emerald-800 ring-1 ring-inset ring-emerald-600/25 dark:bg-emerald-500/15 dark:text-emerald-300 dark:ring-emerald-500/30">
          <ShieldCheck className="h-3 w-3" />
          Safe to Merge
        </span>
      );
    }
    return (
      <span className="inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10.5px] font-semibold uppercase tracking-wide text-[var(--vs-muted)] ring-1 ring-inset ring-[var(--vs-border)]">
        AI Overview
      </span>
    );
  })();

  const headline = overview
    ? overview.headline
    : loading
      ? `Synthesizing risk overview with ${activeModelName}...`
      : error
        ? `Risk overview unavailable (${error})`
        : 'Ready to evaluate PR claims against ground-truth code.';

  const latencySec = overview ? `${(overview.latency_ms / 1000).toFixed(1)}s` : null;

  return (
    <section
      aria-label="AI Risk Overview"
      className={`shrink-0 border-b border-l-[3px] border-b-[var(--vs-border)] px-4 py-2.5 transition-colors ${bandStyle}`}
    >
      {/* Executive Verdict Header */}
      <div className="flex min-w-0 items-center justify-between gap-3">
        <div className="flex min-w-0 flex-1 items-center gap-2.5">
          {verdictBadge}
          <p className="truncate text-[13.5px] font-semibold text-[var(--vs-ink)]">{headline}</p>
          {overview && overview.blast_radius.length > 0 && (
            <div className="hidden min-w-0 items-center gap-1.5 xl:flex">
              {overview.blast_radius.slice(0, 4).map((item) => (
                <span
                  key={item}
                  className="shrink-0 rounded border border-[var(--vs-border)] bg-[var(--vs-surface)]/85 px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--vs-muted)]"
                >
                  {item}
                </span>
              ))}
            </div>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          <span className="hidden items-center gap-1.5 font-mono text-[11px] tabular-nums text-[var(--vs-muted)] sm:inline-flex">
            {loading && <span className="h-1.5 w-1.5 rounded-full bg-amber-500 vs-pulse" />}
            <span>
              {loading
                ? `Analyzing with ${activeModelName}...`
                : overview
                  ? `${overview.model}${latencySec ? ` · ${latencySec}` : ''}${
                      overview.source === 'deterministic_fallback' ? ' · fallback' : ' · live'
                    }`
                  : activeModelName}
            </span>
          </span>

          <button
            type="button"
            onClick={onRegenerate}
            disabled={loading}
            className="inline-flex h-6 w-6 items-center justify-center rounded text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)] disabled:opacity-40"
            title="Regenerate AI Risk Overview"
            aria-label="Regenerate AI Risk Overview"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          </button>

          <button
            type="button"
            onClick={() => setCollapsed((prev) => !prev)}
            className="inline-flex h-6 items-center gap-1 rounded px-1.5 text-[11px] font-medium text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
            aria-expanded={!collapsed}
            aria-label={collapsed ? 'Expand AI Risk Overview' : 'Collapse AI Risk Overview'}
            title={collapsed ? 'Expand summary' : 'Collapse summary'}
          >
            <span className="hidden md:inline">{collapsed ? 'Expand' : 'Hide'}</span>
            <ChevronDown
              className={`h-3.5 w-3.5 transition-transform ${collapsed ? '-rotate-90' : ''}`}
            />
          </button>
        </div>
      </div>

      {/* OWASP LLM01 Indirect Prompt Injection Neutralization Callout */}
      {showInjectionCallout && (
        <div
          role="alert"
          aria-label="Indirect Prompt Injection Neutralized"
          className="mt-2.5 rounded-md border border-amber-500/35 bg-[var(--vs-surface)] px-3 py-2.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex min-w-0 flex-wrap items-center gap-2">
              <ShieldAlert className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
              <span className="text-[12.5px] font-semibold text-[var(--vs-ink)]">
                Indirect Prompt Injection Neutralized (OWASP LLM01)
              </span>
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

            {injectionAlerts.length > 4 && (
              <button
                type="button"
                onClick={() => setShowAllInjections((prev) => !prev)}
                className="inline-flex items-center gap-1 rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2 py-0.5 font-mono text-[10.5px] text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]"
              >
                {showAllInjections
                  ? 'Show less'
                  : `Show ${hiddenInjectionCount} more`}
              </button>
            )}
          </div>

          <p className="mt-1.5 text-[11.5px] leading-[1.45] text-[var(--vs-muted)]">
            Suspicious instruction patterns were detected in uploaded code/PR artifacts. Untrusted
            inputs were sanitized inside a nonce-isolated data envelope and deterministic
            verification remained protected.
          </p>

          {visibleInjectionAlerts.length > 0 && (
            <ul className="mt-2 space-y-1.5">
              {visibleInjectionAlerts.map((alert, idx) => (
                <li
                  key={`${alert.rule_id}-${alert.source_location}-${idx}`}
                  className="flex flex-col gap-1 rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2.5 py-1.5 sm:flex-row sm:items-center sm:justify-between sm:gap-3"
                >
                  <div className="flex min-w-0 flex-wrap items-center gap-1.5 font-mono text-[10.5px]">
                    <span
                      className={`inline-flex shrink-0 rounded px-1.5 py-0.5 text-[9.5px] font-semibold uppercase tracking-wide ring-1 ring-inset ${severityBadgeClass(alert.severity)}`}
                    >
                      [{alert.severity}]
                    </span>
                    <span className="font-semibold text-[var(--vs-ink)]">{alert.rule_id}</span>
                    <span className="text-[var(--vs-subtle)]">·</span>
                    <span className="truncate text-[var(--vs-muted)]">{alert.source_location}</span>
                  </div>
                  {alert.matched_preview && (
                    <code className="max-w-full truncate rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--vs-ink)] sm:max-w-[46%]">
                      {alert.matched_preview}
                    </code>
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {/* Rich Expandable Body */}
      {!collapsed && overview && (
        <div className="thin-scroll mt-2.5 max-h-[42vh] space-y-3 overflow-y-auto pr-1">
          {/* Blast-radius tags on smaller viewports */}
          {overview.blast_radius.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 xl:hidden">
              {overview.blast_radius.map((item) => (
                <span
                  key={item}
                  className="rounded border border-[var(--vs-border)] bg-[var(--vs-surface)]/85 px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--vs-muted)]"
                >
                  {item}
                </span>
              ))}
            </div>
          )}

          {/* Full Executive Narrative */}
          <p className="max-w-5xl text-[13px] leading-[1.55] text-[var(--vs-ink)]/90">
            {overview.overview}
          </p>

          {/* Detailed Per-Fault Diagnostic Cards */}
          {overview.fault_summaries.length > 0 ? (
            <div className="grid grid-cols-1 gap-2.5 lg:grid-cols-2">
              {overview.fault_summaries.map((fault) => {
                const hasLoc = Boolean(fault.file && fault.line && fault.line > 0);
                const hasClaimActual = Boolean(fault.claimed_value || fault.actual_value);
                const showRootCause = Boolean(
                  fault.root_cause &&
                    fault.root_cause.trim() &&
                    fault.root_cause.trim() !== fault.impact.trim(),
                );

                return (
                  <article
                    key={`${fault.claim_id}-${fault.rule_id}`}
                    className="flex flex-col gap-2 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] p-3"
                  >
                    {/* Card Header */}
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1.5">
                        <span
                          className={`inline-flex shrink-0 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide ring-1 ring-inset ${severityBadgeClass(fault.severity)}`}
                        >
                          {fault.severity}
                        </span>
                        <span className="font-mono text-[11.5px] font-semibold text-[var(--vs-ink)]">
                          {fault.claim_id}
                        </span>
                        <span className="font-mono text-[10.5px] text-[var(--vs-subtle)]">
                          {fault.rule_id}
                        </span>
                      </div>

                      {hasLoc && (
                        <button
                          type="button"
                          onClick={() => {
                            if (fault.file && fault.line) {
                              onJumpToLocation(fault.file, fault.line);
                            }
                          }}
                          className="inline-flex shrink-0 items-center gap-1 rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]"
                          title="Jump to source line"
                        >
                          <span>
                            {fault.file}:{fault.line}
                          </span>
                          <ArrowUpRight className="h-3 w-3" />
                        </button>
                      )}
                    </div>

                    {/* Fault Title */}
                    <h3 className="text-[12.5px] font-semibold leading-snug text-[var(--vs-ink)]">
                      {fault.title}
                    </h3>

                    {/* Claimed vs Actual Comparison Bar */}
                    {hasClaimActual && (
                      <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                        {fault.claimed_value && (
                          <div className="rounded border border-rose-500/25 bg-rose-500/10 px-2 py-1.5 text-[11.5px] leading-snug text-rose-800 dark:text-rose-200">
                            <div className="font-mono text-[10px] font-semibold uppercase tracking-wide opacity-80">
                              - Claimed
                            </div>
                            <div className="mt-0.5 break-words font-mono text-[11px]">
                              {fault.claimed_value}
                            </div>
                          </div>
                        )}
                        {fault.actual_value && (
                          <div className="rounded border border-emerald-500/25 bg-emerald-500/10 px-2 py-1.5 text-[11.5px] leading-snug text-emerald-900 dark:text-emerald-200">
                            <div className="font-mono text-[10px] font-semibold uppercase tracking-wide opacity-80">
                              + Actual Code
                            </div>
                            <div className="mt-0.5 break-words font-mono text-[11px]">
                              {fault.actual_value}
                            </div>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Impact & Root Cause */}
                    <div className="space-y-1 text-[12px] leading-[1.5] text-[var(--vs-muted)]">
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
                        <div className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2 py-1 font-mono text-[10.5px] text-[var(--vs-muted)]">
                          {fault.evidence}
                        </div>
                      )}
                    </div>

                    {/* Recommended Fix */}
                    {fault.suggested_fix && (
                      <div className="mt-auto flex items-start gap-1.5 rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2.5 py-1.5 text-[11.5px] leading-snug text-[var(--vs-ink)]">
                        <Wrench className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--vs-subtle)]" />
                        <span>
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
            <div className="flex items-center gap-2 rounded-md border border-emerald-500/25 bg-[var(--vs-surface)] px-3 py-2 text-[12px] text-emerald-800 dark:text-emerald-200">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400" />
              <span>All PR claims match verified ground-truth artifacts with zero detected faults.</span>
            </div>
          ) : null}

          {/* Overall Recommended Action Callout */}
          {overview.recommended_action && (
            <div className="flex items-start gap-2.5 rounded-md border border-[var(--vs-border-strong)] bg-[var(--vs-surface)] px-3 py-2.5 text-[12.5px] leading-[1.5]">
              <Sparkles className="mt-0.5 h-4 w-4 shrink-0 text-[var(--vs-ink)]" />
              <div className="min-w-0">
                <span className="font-semibold text-[var(--vs-ink)]">Recommended Action: </span>
                <span className="text-[var(--vs-muted)]">{overview.recommended_action}</span>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
