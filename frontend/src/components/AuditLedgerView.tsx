import { useCallback, useEffect, useId, useMemo, useState } from 'react';
import {
  Check,
  CheckCircle2,
  ChevronRight,
  Copy,
  RefreshCw,
  RotateCcw,
  Search,
  X,
  XCircle,
} from 'lucide-react';
import { getRunDetail, getRuns } from '../api';
import type { ArtifactBundle, AuditRunDetail, AuditRunSummary, Claim } from '../types';

type StatusFilter = 'all' | 'passed' | 'failed';

export interface AuditLedgerViewProps {
  onReplayRun: (payload: {
    repoId: string;
    bundle?: ArtifactBundle;
    claims?: Claim[];
  }) => void;
}

function formatViolationsCell(run: AuditRunSummary): string {
  const isCegis = run.mode.toLowerCase().includes('cegis');
  if (isCegis) {
    return `${run.initial_violations} → ${run.final_violations}`;
  }
  const count = run.final_violations;
  return `${count} viol.`;
}

function formatShortTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString('en-US', {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
}

export function AuditLedgerView({ onReplayRun }: AuditLedgerViewProps) {
  const [runs, setRuns] = useState<AuditRunSummary[]>([]);
  const [selectedRun, setSelectedRun] = useState<AuditRunDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [query, setQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const tableHeadingId = useId();

  const loadRuns = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await getRuns(100);
      setRuns(res.runs);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load audit runs.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadRuns();
  }, [loadRuns]);

  const handleSelectRun = async (runId: string) => {
    setDetailLoading(true);
    setError(null);
    try {
      const detail = await getRunDetail(runId);
      setSelectedRun(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load run details.');
    } finally {
      setDetailLoading(false);
    }
  };

  const filteredRuns = useMemo(() => {
    const q = query.trim().toLowerCase();
    return runs.filter((run) => {
      if (statusFilter === 'passed' && !run.passed) return false;
      if (statusFilter === 'failed' && run.passed) return false;
      if (!q) return true;
      return (
        run.run_id.toLowerCase().includes(q) ||
        run.repo_id.toLowerCase().includes(q) ||
        run.mode.toLowerCase().includes(q)
      );
    });
  }, [runs, query, statusFilter]);

  const handleCopyPayload = async (run: AuditRunDetail) => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(run.payload, null, 2));
      setCopiedId(run.run_id);
      window.setTimeout(() => setCopiedId(null), 1400);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleReplay = (run: AuditRunDetail) => {
    const storedClaims =
      run.payload.original_claims ??
      run.payload.claims ??
      run.payload.result?.final_claims ??
      run.cegis_rounds?.[0]?.detail?.claims;
    onReplayRun({
      repoId: run.repo_id,
      bundle: run.payload.bundle,
      claims: storedClaims,
    });
  };

  const selectedCounterexamples =
    selectedRun?.payload.verification?.counterexamples ??
    selectedRun?.payload.result?.history?.[0]?.verification?.counterexamples ??
    [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--vs-border)] pb-5">
        <div>
          <h1
            id={tableHeadingId}
            className="text-[20px] font-semibold tracking-tight text-[var(--vs-ink)]"
          >
            Audit Ledger
          </h1>
          <p className="mt-1 text-[13px] text-[var(--vs-muted)]">
            History of completed verification checks and auto-repair runs.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadRuns()}
          className="inline-flex h-8 items-center gap-1.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3 text-[12px] font-medium text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/30 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-700 dark:text-rose-300">
          {error}
        </div>
      )}

      {/* Search & Status Filter Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="relative min-w-[220px] max-w-sm flex-1">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--vs-subtle)]" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search run ID, repo, or mode…"
            aria-label="Search audit runs"
            className="h-8 w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] pl-8 pr-3 text-[12px] text-[var(--vs-ink)] outline-none placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)]"
          />
        </div>

        <div className="inline-flex items-center gap-0.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] p-0.5 text-[12px]">
          {(['all', 'passed', 'failed'] as StatusFilter[]).map((status) => (
            <button
              key={status}
              type="button"
              onClick={() => setStatusFilter(status)}
              className={`rounded px-2.5 py-1 capitalize transition-colors ${
                statusFilter === status
                  ? 'bg-[var(--vs-hover)] font-medium text-[var(--vs-ink)]'
                  : 'text-[var(--vs-muted)] hover:text-[var(--vs-ink)]'
              }`}
            >
              {status}
            </button>
          ))}
        </div>
      </div>

      {/* Table + Detail Drawer (natural page scroll on table, zero inner scroll trap) */}
      <div className="grid grid-cols-1 items-start gap-6 xl:grid-cols-12">
        <div
          className={`border-y border-[var(--vs-border)] ${
            selectedRun || detailLoading ? 'xl:col-span-7' : 'xl:col-span-12'
          }`}
        >
          {filteredRuns.length === 0 ? (
            <div className="px-6 py-14 text-center text-[13px] text-[var(--vs-muted)]">
              {loading
                ? 'Loading audit runs…'
                : runs.length === 0
                  ? 'No verification runs recorded yet.'
                  : 'No runs match the current search or filter.'}
            </div>
          ) : (
            <div
              tabIndex={0}
              role="region"
              aria-labelledby={tableHeadingId}
              className="table-wrapper thin-scroll"
            >
              <table className="vs-table vs-table-audit">
                <thead>
                  <tr>
                    <th>Status</th>
                    <th>Run ID</th>
                    <th>Repo</th>
                    {!(selectedRun || detailLoading) && <th>Mode</th>}
                    <th className="text-right">Violations</th>
                    <th className="text-right">Latency</th>
                    <th className="text-right">Time</th>
                  </tr>
                </thead>
                <tbody className="font-mono tabular-nums">
                  {filteredRuns.map((run) => {
                    const selected = selectedRun?.run_id === run.run_id;
                    return (
                      <tr
                        key={run.run_id}
                        data-selected={selected}
                        onClick={() => void handleSelectRun(run.run_id)}
                        className="cursor-pointer transition-colors"
                      >
                        <th className="whitespace-nowrap font-sans">
                          {run.passed ? (
                            <span className="inline-flex items-center gap-1 rounded border border-emerald-500/25 bg-emerald-500/10 px-1.5 py-0.5 text-[10.5px] font-medium text-emerald-700 dark:text-emerald-300">
                              <CheckCircle2 className="h-3 w-3 shrink-0" />
                              OK
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 rounded border border-rose-500/25 bg-rose-500/10 px-1.5 py-0.5 text-[10.5px] font-medium text-rose-700 dark:text-rose-300">
                              <XCircle className="h-3 w-3 shrink-0" />
                              Fail
                            </span>
                          )}
                        </th>
                        <td className="whitespace-nowrap text-[11.5px] font-medium text-[var(--vs-ink)]">
                          <div>{run.run_id.slice(0, 8)}</div>
                          {(selectedRun || detailLoading) && (
                            <div className="text-[10px] font-normal text-[var(--vs-subtle)]">
                              {run.mode}
                            </div>
                          )}
                        </td>
                        <td
                          className="max-w-[180px] truncate text-[11.5px] text-[var(--vs-ink)]"
                          title={run.repo_id}
                        >
                          {run.repo_id}
                        </td>
                        {!(selectedRun || detailLoading) && (
                          <td className="whitespace-nowrap text-[11.5px] text-[var(--vs-muted)]">
                            {run.mode}
                          </td>
                        )}
                        <td className="whitespace-nowrap text-right text-[11.5px] text-[var(--vs-ink)]">
                          {formatViolationsCell(run)}
                        </td>
                        <td className="whitespace-nowrap text-right text-[11.5px] text-[var(--vs-muted)]">
                          {run.verify_latency_ms.toFixed(1)}ms
                        </td>
                        <td className="whitespace-nowrap text-right text-[11.5px] text-[var(--vs-subtle)]">
                          {formatShortTimestamp(run.created_at)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Structured Detail Drawer */}
        {(selectedRun || detailLoading) && (
          <aside className="sticky top-16 overflow-hidden rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] xl:col-span-5">
            <div className="flex items-center justify-between border-b border-[var(--vs-border)] px-4 py-3">
              <div className="min-w-0">
                <h2 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
                  Run Detail
                </h2>
                {selectedRun && (
                  <div className="truncate font-mono text-[10.5px] text-[var(--vs-subtle)]">
                    {selectedRun.run_id}
                  </div>
                )}
              </div>
              <button
                type="button"
                onClick={() => setSelectedRun(null)}
                aria-label="Close run detail"
                className="inline-flex h-7 w-7 items-center justify-center rounded text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {detailLoading ? (
              <div className="px-4 py-12 text-center text-xs text-[var(--vs-muted)]">
                Loading run details…
              </div>
            ) : (
              selectedRun && (
                <div className="thin-scroll max-h-[72vh] space-y-5 overflow-auto p-4">
                  {/* Summary Header */}
                  <div className="space-y-3 border-b border-[var(--vs-border)] pb-4">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-[13.5px] font-semibold text-[var(--vs-ink)]">
                        {selectedRun.repo_id}
                      </span>
                      {selectedRun.passed ? (
                        <span className="rounded border border-emerald-500/25 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-700 dark:text-emerald-300">
                          Verified
                        </span>
                      ) : (
                        <span className="rounded border border-rose-500/25 bg-rose-500/10 px-2 py-0.5 text-[11px] font-medium text-rose-700 dark:text-rose-300">
                          Violations
                        </span>
                      )}
                    </div>

                    <div className="grid grid-cols-2 gap-2 font-mono text-[11px] tabular-nums sm:grid-cols-4">
                      <div className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-2">
                        <div className="text-[10px] text-[var(--vs-subtle)]">Mode</div>
                        <div className="mt-0.5 font-semibold text-[var(--vs-ink)]">
                          {selectedRun.mode}
                        </div>
                      </div>
                      <div className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-2">
                        <div className="text-[10px] text-[var(--vs-subtle)]">Rounds</div>
                        <div className="mt-0.5 font-semibold text-[var(--vs-ink)]">
                          {selectedRun.rounds_used}
                        </div>
                      </div>
                      <div className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-2">
                        <div className="text-[10px] text-[var(--vs-subtle)]">Regressions</div>
                        <div className="mt-0.5 font-semibold text-[var(--vs-ink)]">
                          {selectedRun.collateral_regressions}
                        </div>
                      </div>
                      <div className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-2">
                        <div className="text-[10px] text-[var(--vs-subtle)]">Context Cut</div>
                        <div
                          className={`mt-0.5 font-semibold ${
                            selectedRun.token_reduction_pct > 0
                              ? 'text-emerald-700 dark:text-emerald-400'
                              : 'text-[var(--vs-muted)]'
                          }`}
                        >
                          {selectedRun.token_reduction_pct.toFixed(1)}%
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Actions */}
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => handleReplay(selectedRun)}
                      className="inline-flex h-8 items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-3 text-xs font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      Replay in Review
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleCopyPayload(selectedRun)}
                      className="inline-flex h-8 items-center gap-1.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 text-xs font-medium text-[var(--vs-ink)] transition-colors hover:border-[var(--vs-border-strong)] hover:bg-[var(--vs-hover)]"
                    >
                      {copiedId === selectedRun.run_id ? (
                        <>
                          <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                          <span className="text-emerald-700 dark:text-emerald-400">Copied</span>
                        </>
                      ) : (
                        <>
                          <Copy className="h-3.5 w-3.5" />
                          Copy JSON
                        </>
                      )}
                    </button>
                  </div>

                  {/* Structured Counterexamples */}
                  {selectedCounterexamples.length > 0 && (
                    <div className="space-y-2">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--vs-subtle)]">
                        Counterexamples ({selectedCounterexamples.length})
                      </div>
                      <div className="space-y-2">
                        {selectedCounterexamples.map((cx, idx) => (
                          <div
                            key={`${cx.claim_id}-${idx}`}
                            className="rounded-md border border-rose-500/25 bg-rose-500/[0.06] p-3 text-xs"
                          >
                            <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                              <span className="font-semibold text-rose-700 dark:text-rose-300">
                                {cx.claim_id} · {cx.violation_type}
                              </span>
                              {cx.file_path && (
                                <span className="truncate text-[var(--vs-subtle)]">
                                  {cx.file_path}:{cx.line_start}
                                </span>
                              )}
                            </div>
                            <div className="mt-1.5 space-y-0.5 text-[11.5px] text-[var(--vs-ink)]">
                              <div>
                                <span className="text-[var(--vs-subtle)]">Claimed: </span>
                                <span className="font-mono">{cx.claimed_value}</span>
                              </div>
                              <div>
                                <span className="text-[var(--vs-subtle)]">Actual: </span>
                                <span className="font-mono font-medium text-emerald-700 dark:text-emerald-400">
                                  {cx.ground_truth_value}
                                </span>
                              </div>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Persisted CEGIS Rounds */}
                  {selectedRun.cegis_rounds.length > 0 && (
                    <div className="space-y-2">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--vs-subtle)]">
                        Repair Rounds
                      </div>
                      <div className="divide-y divide-[var(--vs-border)] rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] font-mono text-[11px] tabular-nums">
                        {selectedRun.cegis_rounds.map((r) => (
                          <div
                            key={r.round_idx}
                            className="flex items-center justify-between px-3 py-2"
                          >
                            <span
                              className={
                                r.passed
                                  ? 'text-emerald-700 dark:text-emerald-400'
                                  : 'text-amber-700 dark:text-amber-400'
                              }
                            >
                              Round {r.round_idx} ·{' '}
                              {r.passed ? 'passed' : `${r.violation_count} violations`}
                            </span>
                            <span className="text-[var(--vs-subtle)]">
                              {r.verify_latency_ms.toFixed(2)} ms
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Collapsed Raw Payload JSON Disclosure */}
                  <details className="vs-accordion rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)]">
                    <summary className="flex items-center justify-between px-3 py-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--vs-muted)] hover:text-[var(--vs-ink)]">
                      <span>Raw Payload JSON</span>
                      <ChevronRight className="vs-chevron h-3.5 w-3.5" />
                    </summary>
                    <pre className="thin-scroll max-h-72 overflow-auto border-t border-[var(--vs-border)] p-3 font-mono text-[10.5px] leading-relaxed text-[var(--vs-muted)]">
                      {JSON.stringify(selectedRun.payload, null, 2)}
                    </pre>
                  </details>
                </div>
              )
            )}
          </aside>
        )}
      </div>
    </div>
  );
}
