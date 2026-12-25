import { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  ArrowUpRight,
  Check,
  Columns2,
  Copy,
  List,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  X,
} from 'lucide-react';
import type { AutoFixRecord, Counterexample } from '../types';
import {
  computeAllClaimDiffs,
  findFixedRound,
  formatRepairedPrMarkdown,
} from '../utils/wordDiff';

export interface FixDiffModalProps {
  open: boolean;
  onClose: () => void;
  record: AutoFixRecord | null;
  prNumber: string;
  prTitle: string;
  focusClaimId?: string | null;
  onRevert: () => void;
  onJumpToLocation: (filePath: string, line: number) => void;
}

type DiffLayout = 'split' | 'unified';
type ClaimFilter = 'changed' | 'all';

export function FixDiffModal({
  open,
  onClose,
  record,
  prNumber,
  prTitle,
  focusClaimId,
  onRevert,
  onJumpToLocation,
}: FixDiffModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();
  const [layout, setLayout] = useState<DiffLayout>('split');
  const [filter, setFilter] = useState<ClaimFilter>('changed');
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Keep state synced on close/cancel + Safari light-dismiss fallback
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => onClose();
    const handleCancel = (e: Event) => {
      e.preventDefault();
      dialog.close();
    };
    dialog.addEventListener('close', handleClose);
    dialog.addEventListener('cancel', handleCancel);

    const needsFallback =
      typeof HTMLDialogElement !== 'undefined' && !('closedBy' in HTMLDialogElement.prototype);

    const handleBackdropClick = (event: MouseEvent) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!inside) dialog.close();
    };

    if (needsFallback) {
      dialog.addEventListener('click', handleBackdropClick);
    }

    return () => {
      dialog.removeEventListener('close', handleClose);
      dialog.removeEventListener('cancel', handleCancel);
      if (needsFallback) {
        dialog.removeEventListener('click', handleBackdropClick);
      }
    };
  }, [onClose]);

  useEffect(() => {
    if (!open || !focusClaimId) return;
    const el = dialogRef.current?.querySelector<HTMLElement>(
      `[data-claim-diff-id="${CSS.escape(focusClaimId)}"]`,
    );
    el?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [open, focusClaimId, filter, layout]);

  const diffs = useMemo(() => {
    if (!record) return [];
    return computeAllClaimDiffs(record.originalClaims, record.repairedClaims);
  }, [record]);

  const visibleDiffs = useMemo(() => {
    if (filter === 'all') return diffs;
    const changed = diffs.filter((d) => d.changed);
    return changed.length > 0 ? changed : diffs;
  }, [diffs, filter]);

  const changedCount = useMemo(() => diffs.filter((d) => d.changed).length, [diffs]);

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
      <dialog
        ref={dialogRef}
        {...({ closedby: 'any' } as Record<string, unknown>)}
        aria-labelledby={titleId}
        className="verispec-dialog verispec-dialog-wide"
      >
        <div className="p-6 text-center text-sm text-[var(--vs-muted)]">
          No Auto-Fix diff available.
        </div>
      </dialog>
    );
  }

  const { cegisResult, streamLog } = record;

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: 'any' } as Record<string, unknown>)}
      aria-labelledby={titleId}
      className="verispec-dialog verispec-dialog-wide"
    >
      <div className="flex max-h-[min(92vh,880px)] flex-col">
        {/* Header */}
        <div className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-[var(--vs-border)] bg-[var(--vs-surface)] px-5 py-3.5">
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)]">
              {cegisResult.converged ? (
                <ShieldCheck className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
              ) : (
                <ShieldAlert className="h-4 w-4 text-amber-600 dark:text-amber-400" />
              )}
            </div>
            <div className="min-w-0">
              <h2
                id={titleId}
                className="truncate text-[15px] font-semibold leading-tight text-[var(--vs-ink)]"
              >
                Auto-Fix Diff Comparison · {prNumber}
              </h2>
              <p className="truncate font-mono text-[11px] text-[var(--vs-muted)]">
                {cegisResult.initial_violations} → {cegisResult.final_violations} faults ·{' '}
                {cegisResult.rounds_used} {cegisResult.rounds_used === 1 ? 'round' : 'rounds'} ·{' '}
                {cegisResult.collateral_regressions} collateral regressions · {record.modelName}
              </p>
            </div>
          </div>

          <div className="flex shrink-0 flex-wrap items-center gap-2">
            {/* Changed / All Filter */}
            <div className="inline-flex rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setFilter('changed')}
                className={`rounded px-2 py-1 font-medium transition-colors ${
                  filter === 'changed'
                    ? 'bg-[var(--vs-surface)] text-[var(--vs-ink)] shadow-sm'
                    : 'text-[var(--vs-muted)] hover:text-[var(--vs-ink)]'
                }`}
              >
                Changed ({changedCount})
              </button>
              <button
                type="button"
                onClick={() => setFilter('all')}
                className={`rounded px-2 py-1 font-medium transition-colors ${
                  filter === 'all'
                    ? 'bg-[var(--vs-surface)] text-[var(--vs-ink)] shadow-sm'
                    : 'text-[var(--vs-muted)] hover:text-[var(--vs-ink)]'
                }`}
              >
                All ({diffs.length})
              </button>
            </div>

            {/* Split / Unified Toggle */}
            <div className="inline-flex rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setLayout('split')}
                className={`inline-flex items-center gap-1 rounded px-2 py-1 font-medium transition-colors ${
                  layout === 'split'
                    ? 'bg-[var(--vs-surface)] text-[var(--vs-ink)] shadow-sm'
                    : 'text-[var(--vs-muted)] hover:text-[var(--vs-ink)]'
                }`}
              >
                <Columns2 className="h-3 w-3" />
                <span>Side-by-Side</span>
              </button>
              <button
                type="button"
                onClick={() => setLayout('unified')}
                className={`inline-flex items-center gap-1 rounded px-2 py-1 font-medium transition-colors ${
                  layout === 'unified'
                    ? 'bg-[var(--vs-surface)] text-[var(--vs-ink)] shadow-sm'
                    : 'text-[var(--vs-muted)] hover:text-[var(--vs-ink)]'
                }`}
              >
                <List className="h-3 w-3" />
                <span>Unified</span>
              </button>
            </div>

            <button
              type="button"
              onClick={() => dialogRef.current?.close()}
              aria-label="Close diff comparison"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Scrollable Body */}
        <div className="thin-scroll min-h-0 flex-1 space-y-5 overflow-y-auto bg-[var(--vs-canvas)] px-5 py-4">
          {/* Claims Comparison */}
          <section className="space-y-3">
            {visibleDiffs.map((diff) => {
              const fixedRound = findFixedRound(diff.claimId, record);
              const isFocused = focusClaimId === diff.claimId;

              return (
                <article
                  key={diff.claimId}
                  data-claim-diff-id={diff.claimId}
                  className={`overflow-hidden rounded-md border bg-[var(--vs-surface)] ${
                    isFocused
                      ? 'border-emerald-500/60 ring-1 ring-emerald-500/30'
                      : 'border-[var(--vs-border)]'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--vs-border)] bg-[var(--vs-hover)]/60 px-3.5 py-2">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-[12px] font-semibold text-[var(--vs-ink)]">
                        {diff.claimId}
                      </span>
                      <span className="rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--vs-muted)]">
                        {diff.typeAfter || diff.typeBefore}
                      </span>
                      {diff.changed ? (
                        <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] font-medium text-emerald-800 dark:text-emerald-300">
                          {fixedRound !== null ? `Fixed in R${fixedRound}` : 'Modified'}
                        </span>
                      ) : (
                        <span className="rounded bg-[var(--vs-canvas)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--vs-subtle)]">
                          Unchanged
                        </span>
                      )}
                    </div>
                  </div>

                  {layout === 'split' ? (
                    <div className="grid grid-cols-1 divide-y divide-[var(--vs-border)] md:grid-cols-2 md:divide-x md:divide-y-0">
                      {/* Left: Original PR Claim */}
                      <div className="p-3.5">
                        <div className="mb-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-rose-700 dark:text-rose-400">
                          Original PR Claim
                        </div>
                        <div className="rounded border border-rose-500/20 bg-rose-500/5 px-3 py-2 text-[12.5px] leading-[1.6]">
                          {diff.textSegments
                            .filter((seg) => seg.type !== 'add')
                            .map((seg, idx) =>
                              seg.type === 'remove' ? (
                                <mark
                                  key={idx}
                                  className="rounded-sm bg-rose-500/20 px-0.5 text-rose-800 line-through dark:text-rose-200"
                                >
                                  {seg.value}
                                </mark>
                              ) : (
                                <span key={idx} className="text-[var(--vs-ink)]">
                                  {seg.value}
                                </span>
                              ),
                            )}
                        </div>
                        <pre className="thin-scroll mt-2.5 overflow-x-auto rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-2.5 font-mono text-[11px] leading-relaxed text-[var(--vs-muted)]">
                          {JSON.stringify(
                            {
                              target: diff.before?.target ?? '',
                              attributes: diff.before?.attributes ?? {},
                            },
                            null,
                            2,
                          )}
                        </pre>
                      </div>

                      {/* Right: Repaired Claim */}
                      <div className="p-3.5">
                        <div className="mb-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-emerald-700 dark:text-emerald-400">
                          CEGIS-Repaired Claim
                        </div>
                        <div className="rounded border border-emerald-500/20 bg-emerald-500/5 px-3 py-2 text-[12.5px] leading-[1.6]">
                          {diff.textSegments
                            .filter((seg) => seg.type !== 'remove')
                            .map((seg, idx) =>
                              seg.type === 'add' ? (
                                <mark
                                  key={idx}
                                  className="rounded-sm bg-emerald-500/20 px-0.5 font-medium text-emerald-900 dark:text-emerald-200"
                                >
                                  {seg.value}
                                </mark>
                              ) : (
                                <span key={idx} className="text-[var(--vs-ink)]">
                                  {seg.value}
                                </span>
                              ),
                            )}
                        </div>
                        <pre className="thin-scroll mt-2.5 overflow-x-auto rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-2.5 font-mono text-[11px] leading-relaxed text-[var(--vs-muted)]">
                          {JSON.stringify(
                            {
                              target: diff.after?.target ?? '',
                              attributes: diff.after?.attributes ?? {},
                            },
                            null,
                            2,
                          )}
                        </pre>
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-2.5 p-3.5">
                      <div className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 text-[12.5px] leading-[1.6]">
                        {diff.textSegments.map((seg, idx) => {
                          if (seg.type === 'remove') {
                            return (
                              <mark
                                key={idx}
                                className="rounded-sm bg-rose-500/20 px-0.5 text-rose-800 line-through dark:text-rose-200"
                              >
                                {seg.value}
                              </mark>
                            );
                          }
                          if (seg.type === 'add') {
                            return (
                              <mark
                                key={idx}
                                className="rounded-sm bg-emerald-500/20 px-0.5 font-medium text-emerald-900 dark:text-emerald-200"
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

                      {(diff.targetChanged || diff.attrDiffs.length > 0) && (
                        <div className="grid grid-cols-1 gap-1 font-mono text-[11px]">
                          {diff.targetChanged && (
                            <div className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2.5 py-1.5">
                              <span className="text-[var(--vs-subtle)]">target: </span>
                              <span className="text-rose-700 line-through dark:text-rose-300">
                                {diff.targetBefore || '""'}
                              </span>
                              <span className="mx-1.5 text-[var(--vs-subtle)]">→</span>
                              <span className="text-emerald-800 dark:text-emerald-300">
                                {diff.targetAfter || '""'}
                              </span>
                            </div>
                          )}
                          {diff.attrDiffs.map((attr) => (
                            <div
                              key={attr.key}
                              className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2.5 py-1.5"
                            >
                              <span className="text-[var(--vs-subtle)]">{attr.key}: </span>
                              {attr.kind !== 'added' && (
                                <span className="text-rose-700 line-through dark:text-rose-300">
                                  {attr.before}
                                </span>
                              )}
                              {attr.kind === 'changed' && (
                                <span className="mx-1.5 text-[var(--vs-subtle)]">→</span>
                              )}
                              {attr.kind !== 'removed' && (
                                <span className="text-emerald-800 dark:text-emerald-300">
                                  {attr.after}
                                </span>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </article>
              );
            })}
          </section>

          {/* Full Round-by-Round CEGIS Trace Log */}
          <section className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] p-4">
            <h3 className="mb-3 text-[12px] font-semibold uppercase tracking-wider text-[var(--vs-subtle)]">
              Round-by-Round CEGIS Trace Log
            </h3>

            <div className="space-y-3">
              {cegisResult.history.map((round) => {
                const ces: Counterexample[] = round.verification.counterexamples;
                const passed = round.verification.passed;
                const repairEvent = streamLog.find(
                  (e) => e.event === 'repair_round' && e.roundIdx === round.round_idx,
                );
                return (
                  <div
                    key={round.round_idx}
                    className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-3"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span
                          className={`h-2 w-2 rounded-full ${
                            passed ? 'bg-emerald-500' : 'bg-rose-500'
                          }`}
                        />
                        <span className="font-mono text-[12px] font-semibold text-[var(--vs-ink)]">
                          Round {round.round_idx}
                        </span>
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                            passed
                              ? 'bg-emerald-500/15 text-emerald-800 dark:text-emerald-300'
                              : 'bg-rose-500/15 text-rose-700 dark:text-rose-300'
                          }`}
                        >
                          {passed ? 'VERIFIED' : `${ces.length} VIOLATION${ces.length === 1 ? '' : 'S'}`}
                        </span>
                      </div>
                      <span className="font-mono text-[11px] tabular-nums text-[var(--vs-subtle)]">
                        verify {round.verification.verify_latency_ms.toFixed(2)} ms
                      </span>
                    </div>

                    {repairEvent && (
                      <div className="mt-1.5 font-mono text-[11px] text-[var(--vs-muted)]">
                        {repairEvent.summary}
                      </div>
                    )}

                    {ces.length > 0 && (
                      <div className="mt-2 grid grid-cols-1 gap-2 lg:grid-cols-2">
                        {ces.map((ce, idx) => (
                          <div
                            key={`${round.round_idx}-${ce.claim_id}-${idx}`}
                            className="rounded border border-rose-500/20 bg-[var(--vs-surface)] p-2.5 text-[11.5px]"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono font-semibold text-rose-800 dark:text-rose-300">
                                {ce.claim_id} · {ce.violation_type}
                              </span>
                              {ce.file_path && ce.line_start > 0 && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    onJumpToLocation(ce.file_path, ce.line_start);
                                    dialogRef.current?.close();
                                  }}
                                  className="inline-flex items-center gap-0.5 font-mono text-[10.5px] text-[var(--vs-muted)] hover:text-[var(--vs-ink)]"
                                >
                                  {ce.file_path}:{ce.line_start}
                                  <ArrowUpRight className="h-3 w-3" />
                                </button>
                              )}
                            </div>
                            <div className="mt-1 space-y-0.5 font-mono text-[10.5px] text-[var(--vs-muted)]">
                              <div>Claimed: {ce.claimed_value}</div>
                              <div className="text-emerald-800 dark:text-emerald-300">
                                Actual: {ce.ground_truth_value}
                              </div>
                            </div>
                            {ce.nearest_valid_evidence && (
                              <div className="mt-1 text-[11px] text-[var(--vs-subtle)]">
                                Evidence: {ce.nearest_valid_evidence}
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </section>
        </div>

        {/* Footer */}
        <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-t border-[var(--vs-border)] bg-[var(--vs-surface)] px-5 py-3">
          <button
            type="button"
            onClick={() => {
              onRevert();
              dialogRef.current?.close();
            }}
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-[var(--vs-border)] px-3 text-xs font-medium text-[var(--vs-muted)] transition-colors hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-700 dark:hover:text-rose-300"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Revert to Original</span>
          </button>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void handleCopyMarkdown()}
              className="inline-flex h-8 items-center gap-1.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 text-xs font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                  <span>Copied Patched PR Markdown</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5 text-[var(--vs-muted)]" />
                  <span>Copy Patched PR Markdown</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() => dialogRef.current?.close()}
              className="inline-flex h-8 items-center rounded-md bg-[var(--vs-accent)] px-4 text-xs font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90"
            >
              Done
            </button>
          </div>
        </div>
      </div>
    </dialog>
  );
}
