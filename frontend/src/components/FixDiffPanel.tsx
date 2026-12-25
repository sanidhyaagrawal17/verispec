import { useMemo, useState } from 'react';
import {
  ArrowUpRight,
  Check,
  CheckCircle2,
  ChevronRight,
  Columns2,
  Copy,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Wand2,
} from 'lucide-react';
import type { AutoFixRecord, Counterexample } from '../types';
import {
  computeAllClaimDiffs,
  findFixedRound,
  formatRepairedPrMarkdown,
} from '../utils/wordDiff';

export interface FixDiffPanelProps {
  record: AutoFixRecord | null;
  prNumber: string;
  prTitle: string;
  onOpenModal: (focusClaimId?: string) => void;
  onRevert: () => void;
  onJumpToLocation: (filePath: string, line: number) => void;
}

export function FixDiffPanel({
  record,
  prNumber,
  prTitle,
  onOpenModal,
  onRevert,
  onJumpToLocation,
}: FixDiffPanelProps) {
  const [copied, setCopied] = useState(false);

  const diffs = useMemo(() => {
    if (!record) return [];
    return computeAllClaimDiffs(record.originalClaims, record.repairedClaims);
  }, [record]);

  const changedDiffs = useMemo(() => diffs.filter((d) => d.changed), [diffs]);
  const unchangedDiffs = useMemo(() => diffs.filter((d) => !d.changed), [diffs]);

  const handleCopyMarkdown = async () => {
    if (!record) return;
    try {
      await navigator.clipboard.writeText(formatRepairedPrMarkdown(prNumber, prTitle, record));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard failure
    }
  };

  if (!record) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center px-5 py-10 text-center">
        <div className="flex h-10 w-10 items-center justify-center rounded-full border border-[var(--vs-border)] bg-[var(--vs-canvas)] text-[var(--vs-subtle)]">
          <Wand2 className="h-4 w-4" />
        </div>
        <h3 className="mt-3 text-[13px] font-semibold text-[var(--vs-ink)]">No Auto-Fix Trace Yet</h3>
        <p className="mt-1 max-w-[260px] text-[12px] leading-relaxed text-[var(--vs-muted)]">
          Run <span className="font-medium text-[var(--vs-ink)]">Auto-Fix</span> to capture a
          round-by-round CEGIS repair trace and word-level diff comparison.
        </p>
      </div>
    );
  }

  const { cegisResult, streamLog } = record;
  const zeroReg = cegisResult.collateral_regressions === 0;

  return (
    <div className="thin-scroll min-h-0 flex-1 overflow-y-auto">
      {/* Summary Header */}
      <div className="space-y-2.5 border-b border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3.5 py-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            {cegisResult.converged ? (
              <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400" />
            ) : (
              <ShieldAlert className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
            )}
            <span className="text-[12.5px] font-semibold text-[var(--vs-ink)]">
              {cegisResult.converged ? 'CEGIS Converged' : 'Fail-Closed'}
            </span>
          </div>
          <span className="font-mono text-[10.5px] tabular-nums text-[var(--vs-subtle)]">
            {new Date(record.timestamp).toTimeString().slice(0, 8)}
          </span>
        </div>

        {/* KPI Pills */}
        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10.5px] tabular-nums">
          <span className="rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-1.5 py-0.5 text-[var(--vs-ink)]">
            {cegisResult.initial_violations} → {cegisResult.final_violations} faults
          </span>
          <span className="rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-1.5 py-0.5 text-[var(--vs-muted)]">
            {cegisResult.rounds_used} {cegisResult.rounds_used === 1 ? 'round' : 'rounds'}
          </span>
          <span
            className={`rounded border px-1.5 py-0.5 ${
              zeroReg
                ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-800 dark:text-emerald-300'
                : 'border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300'
            }`}
          >
            {cegisResult.collateral_regressions} collateral regressions
          </span>
        </div>

        {/* Action Buttons */}
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => onOpenModal()}
            className="inline-flex h-7 items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-2.5 text-[11.5px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90"
          >
            <Columns2 className="h-3.5 w-3.5" />
            <span>Side-by-Side Diff</span>
          </button>

          <button
            type="button"
            onClick={() => void handleCopyMarkdown()}
            className="inline-flex h-7 items-center gap-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 text-[11.5px] text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
            title="Copy repaired PR markdown"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                <span>Copied</span>
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5 text-[var(--vs-muted)]" />
                <span>Copy PR</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={onRevert}
            className="inline-flex h-7 items-center gap-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 text-[11.5px] text-[var(--vs-muted)] transition-colors hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-700 dark:hover:text-rose-300"
            title="Revert claims back to original PR"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Revert</span>
          </button>
        </div>
      </div>

      {/* Changed Claims Word-Level Diff */}
      <div className="space-y-2.5 px-3.5 py-3">
        <div className="flex items-center justify-between">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--vs-subtle)]">
            Changed Claims ({changedDiffs.length})
          </h4>
          <span className="font-mono text-[10px] text-[var(--vs-subtle)]">{record.modelName}</span>
        </div>

        {changedDiffs.length === 0 ? (
          <div className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 text-[12px] text-[var(--vs-muted)]">
            No claim text or attribute modifications were required.
          </div>
        ) : (
          changedDiffs.map((diff) => {
            const fixedRound = findFixedRound(diff.claimId, record);
            return (
              <div
                key={diff.claimId}
                className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] p-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <span className="font-mono text-[11.5px] font-semibold text-[var(--vs-ink)]">
                      {diff.claimId}
                    </span>
                    <span className="truncate font-mono text-[10px] text-[var(--vs-subtle)]">
                      {diff.typeAfter || diff.typeBefore}
                    </span>
                    {fixedRound !== null && (
                      <span className="rounded bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9.5px] font-medium text-emerald-800 dark:text-emerald-300">
                        R{fixedRound}
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => onOpenModal(diff.claimId)}
                    className="shrink-0 font-mono text-[10.5px] text-[var(--vs-muted)] underline-offset-2 hover:text-[var(--vs-ink)] hover:underline"
                  >
                    Expand
                  </button>
                </div>

                {/* Inline Word-Level Diff */}
                <div className="mt-2 rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2.5 py-2 text-[12px] leading-[1.55]">
                  {diff.textSegments.map((seg, idx) => {
                    if (seg.type === 'remove') {
                      return (
                        <mark
                          key={idx}
                          className="rounded-sm bg-rose-500/15 px-0.5 text-rose-800 line-through dark:bg-rose-500/20 dark:text-rose-200"
                        >
                          {seg.value}
                        </mark>
                      );
                    }
                    if (seg.type === 'add') {
                      return (
                        <mark
                          key={idx}
                          className="rounded-sm bg-emerald-500/15 px-0.5 font-medium text-emerald-900 dark:bg-emerald-500/20 dark:text-emerald-200"
                        >
                          {seg.value}
                        </mark>
                      );
                    }
                    return (
                      <span key={idx} className="text-[var(--vs-ink)]">
                        {seg.value}
                      </span>
                    );
                  })}
                </div>

                {/* Target & Attributes Diff */}
                {(diff.targetChanged || diff.typeChanged || diff.attrDiffs.length > 0) && (
                  <div className="mt-2 space-y-1 font-mono text-[10.5px]">
                    {diff.targetChanged && (
                      <div className="rounded bg-[var(--vs-canvas)] px-2 py-1">
                        <span className="text-[var(--vs-subtle)]">target: </span>
                        <span className="text-rose-700 line-through dark:text-rose-300">
                          {diff.targetBefore || '""'}
                        </span>
                        <span className="mx-1 text-[var(--vs-subtle)]">→</span>
                        <span className="text-emerald-800 dark:text-emerald-300">
                          {diff.targetAfter || '""'}
                        </span>
                      </div>
                    )}
                    {diff.typeChanged && (
                      <div className="rounded bg-[var(--vs-canvas)] px-2 py-1">
                        <span className="text-[var(--vs-subtle)]">claim_type: </span>
                        <span className="text-rose-700 line-through dark:text-rose-300">
                          {diff.typeBefore}
                        </span>
                        <span className="mx-1 text-[var(--vs-subtle)]">→</span>
                        <span className="text-emerald-800 dark:text-emerald-300">
                          {diff.typeAfter}
                        </span>
                      </div>
                    )}
                    {diff.attrDiffs.map((attr) => (
                      <div
                        key={attr.key}
                        className="break-words rounded bg-[var(--vs-canvas)] px-2 py-1"
                      >
                        <span className="text-[var(--vs-subtle)]">{attr.key}: </span>
                        {attr.kind === 'removed' && (
                          <span className="text-rose-700 line-through dark:text-rose-300">
                            {attr.before}
                          </span>
                        )}
                        {attr.kind === 'added' && (
                          <span className="text-emerald-800 dark:text-emerald-300">
                            {attr.after}
                          </span>
                        )}
                        {attr.kind === 'changed' && (
                          <>
                            <span className="text-rose-700 line-through dark:text-rose-300">
                              {attr.before}
                            </span>
                            <span className="mx-1 text-[var(--vs-subtle)]">→</span>
                            <span className="text-emerald-800 dark:text-emerald-300">
                              {attr.after}
                            </span>
                          </>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })
        )}

        {/* Unchanged Claims Compact Collapsible */}
        {unchangedDiffs.length > 0 && (
          <details className="vs-accordion rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)]">
            <summary className="flex items-center justify-between px-2.5 py-2 text-[11.5px] font-medium text-[var(--vs-muted)] hover:text-[var(--vs-ink)]">
              <span className="inline-flex items-center gap-1.5">
                <ChevronRight className="vs-chevron h-3.5 w-3.5 text-[var(--vs-subtle)]" />
                <span>Unchanged claims ({unchangedDiffs.length} · 0 regressions)</span>
              </span>
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
            </summary>
            <div className="divide-y divide-[var(--vs-border)] border-t border-[var(--vs-border)]">
              {unchangedDiffs.map((diff) => (
                <div key={diff.claimId} className="px-2.5 py-1.5 text-[11px]">
                  <span className="font-mono font-semibold text-[var(--vs-ink)]">
                    {diff.claimId}
                  </span>{' '}
                  <span className="text-[var(--vs-muted)]">
                    {diff.after?.text ?? diff.before?.text}
                  </span>
                </div>
              ))}
            </div>
          </details>
        )}
      </div>

      {/* Round-by-Round CEGIS Trace Timeline */}
      <div className="border-t border-[var(--vs-border)] px-3.5 py-3">
        <h4 className="mb-2.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--vs-subtle)]">
          Round-by-Round CEGIS Trace
        </h4>

        <ol className="relative space-y-2.5 border-l border-[var(--vs-border-strong)] pl-3.5">
          {cegisResult.history.map((round) => {
            const ces: Counterexample[] = round.verification.counterexamples;
            const repairEntry = streamLog.find(
              (e) => e.event === 'repair_round' && e.roundIdx === round.round_idx,
            );
            const repairMeta = repairEntry?.raw as
              | { repaired_claim_ids?: string[]; collateral_regressions?: number }
              | undefined;
            const passed = round.verification.passed;

            return (
              <li key={round.round_idx} className="relative space-y-1.5">
                <span
                  className={`absolute -left-[19px] top-1 h-2.5 w-2.5 rounded-full border-2 border-[var(--vs-surface)] ${
                    passed ? 'bg-emerald-500' : 'bg-rose-500'
                  }`}
                />

                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[11.5px] font-semibold text-[var(--vs-ink)]">
                    Round {round.round_idx}
                  </span>
                  <span className="font-mono text-[10px] tabular-nums text-[var(--vs-subtle)]">
                    {round.verification.verify_latency_ms.toFixed(1)}ms ·{' '}
                    {passed ? (
                      <span className="text-emerald-700 dark:text-emerald-400">PASS</span>
                    ) : (
                      <span className="text-rose-700 dark:text-rose-400">
                        {ces.length} {ces.length === 1 ? 'fault' : 'faults'}
                      </span>
                    )}
                  </span>
                </div>

                {repairMeta?.repaired_claim_ids && repairMeta.repaired_claim_ids.length > 0 && (
                  <div className="font-mono text-[10.5px] text-amber-800 dark:text-amber-300">
                    Repaired: [{repairMeta.repaired_claim_ids.join(', ')}]
                    {typeof repairMeta.collateral_regressions === 'number'
                      ? ` · ${repairMeta.collateral_regressions} reg`
                      : ''}
                  </div>
                )}

                {ces.length > 0 && (
                  <div className="space-y-1.5">
                    {ces.map((ce, i) => (
                      <div
                        key={`${round.round_idx}-${ce.claim_id}-${i}`}
                        className="rounded border border-rose-500/20 bg-rose-500/5 px-2 py-1.5 text-[11px]"
                      >
                        <div className="flex items-center justify-between gap-1.5">
                          <span className="font-mono font-semibold text-rose-800 dark:text-rose-300">
                            {ce.claim_id} · {ce.violation_type}
                          </span>
                          {ce.file_path && ce.line_start > 0 && (
                            <button
                              type="button"
                              onClick={() => onJumpToLocation(ce.file_path, ce.line_start)}
                              className="inline-flex shrink-0 items-center gap-0.5 font-mono text-[10px] text-[var(--vs-muted)] hover:text-[var(--vs-ink)]"
                            >
                              {ce.file_path}:{ce.line_start}
                              <ArrowUpRight className="h-2.5 w-2.5" />
                            </button>
                          )}
                        </div>
                        {ce.ground_truth_value && (
                          <div className="mt-0.5 font-mono text-[10.5px] text-[var(--vs-muted)]">
                            Actual: {ce.ground_truth_value}
                          </div>
                        )}
                        {ce.nearest_valid_evidence && (
                          <div className="mt-0.5 text-[10.5px] text-[var(--vs-subtle)]">
                            {ce.nearest_valid_evidence}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </li>
            );
          })}
        </ol>
      </div>
    </div>
  );
}
