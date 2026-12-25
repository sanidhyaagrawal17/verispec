import { useMemo, useState } from 'react';
import { ArrowRight, Loader2, Search } from 'lucide-react';
import type { PullRequestItem } from '../types';

export interface PullRequestsViewProps {
  prs: PullRequestItem[];
  activePrId: string;
  onSelectAndOpenReview: (prId: string) => void;
  onQuickVerify: (prId: string) => Promise<void>;
  verifyingPrId: string | null;
}

type PrFilter = 'all' | 'violations' | 'verified';

export function PullRequestsView({
  prs,
  activePrId,
  onSelectAndOpenReview,
  onQuickVerify,
  verifyingPrId,
}: PullRequestsViewProps) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<PrFilter>('all');

  const counts = useMemo(() => {
    let violations = 0;
    let verified = 0;
    for (const pr of prs) {
      const v = pr.lastViolationCount ?? pr.expectedViolations ?? 0;
      if (pr.status === 'verified' || pr.status === 'repaired') verified += 1;
      else if (pr.status === 'violations' || v > 0) violations += 1;
    }
    return { all: prs.length, violations, verified };
  }, [prs]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return prs.filter((pr) => {
      const v = pr.lastViolationCount ?? pr.expectedViolations ?? 0;
      const isVerified = pr.status === 'verified' || pr.status === 'repaired';
      const hasViolations = !isVerified && (pr.status === 'violations' || v > 0);
      const matchesFilter =
        filter === 'all' ||
        (filter === 'verified' && isVerified) ||
        (filter === 'violations' && hasViolations);

      if (!matchesFilter) return false;
      if (!q) return true;
      return `${pr.prNumber} ${pr.title} ${pr.repoId} ${pr.branch} ${pr.description}`
        .toLowerCase()
        .includes(q);
    });
  }, [filter, prs, query]);

  return (
    <div className="mx-auto w-full max-w-5xl px-6 py-7 sm:px-8">
      <header className="mb-6 flex flex-wrap items-end justify-between gap-4 border-b border-[var(--vs-border)] pb-5">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight text-[var(--vs-ink)]">
            Pull Requests
          </h1>
          <p className="mt-1 text-[13px] text-[var(--vs-muted)]">
            Active PR claim bundles queued for symbolic verification and local CEGIS repair.
          </p>
        </div>
        <div className="font-mono text-[11.5px] tabular-nums text-[var(--vs-muted)]">
          {counts.all} total · {counts.violations} flagged · {counts.verified} clean
        </div>
      </header>

      {/* Clean Search + Segmented Filter Bar */}
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div className="relative w-full max-w-xs">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--vs-subtle)]" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter PRs by ID, repo, or branch…"
            aria-label="Filter pull requests"
            className="h-8 w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] pl-8 pr-3 text-[12.5px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
          />
        </div>

        <div
          role="group"
          aria-label="Status filter"
          className="inline-flex items-center gap-0.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] p-0.5 text-[12px]"
        >
          {(
            [
              { id: 'all', label: `All (${counts.all})` },
              { id: 'violations', label: `Violations (${counts.violations})` },
              { id: 'verified', label: `Verified (${counts.verified})` },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setFilter(item.id)}
              className={`rounded px-2.5 py-1 font-medium tabular-nums transition-colors ${
                filter === item.id
                  ? 'bg-[var(--vs-hover)] text-[var(--vs-ink)]'
                  : 'text-[var(--vs-muted)] hover:text-[var(--vs-ink)]'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* Frameless Hairline List */}
      <section aria-label="Pull request list" className="border-t border-[var(--vs-border)]">
        {filtered.length === 0 ? (
          <div className="py-16 text-center text-[13px] text-[var(--vs-muted)]">
            No pull requests match the current filter.
          </div>
        ) : (
          <ul className="divide-y divide-[var(--vs-border)]">
            {filtered.map((pr) => {
              const isSelected = pr.id === activePrId;
              const violationCount = pr.lastViolationCount ?? pr.expectedViolations;
              const isVerified = pr.status === 'verified';
              const isRepaired = pr.status === 'repaired';
              const hasViolations =
                !isVerified && !isRepaired && Boolean(violationCount && violationCount > 0);
              const isVerifying = verifyingPrId === pr.id;

              const dotColor = isVerified
                ? 'bg-emerald-500'
                : isRepaired
                  ? 'bg-amber-500'
                  : hasViolations
                    ? 'bg-rose-500'
                    : 'bg-zinc-400';

              return (
                <li
                  key={pr.id}
                  className={`flex flex-col justify-between gap-3 px-2.5 py-4 transition-colors sm:flex-row sm:items-center ${
                    isSelected ? 'bg-[var(--vs-hover)]/75' : 'hover:bg-[var(--vs-hover)]/45'
                  }`}
                >
                  <div className="flex min-w-0 items-center gap-3.5">
                    <span
                      className={`h-2 w-2 shrink-0 rounded-full ${dotColor}`}
                      aria-hidden="true"
                    />
                    <span className="w-12 shrink-0 font-mono text-[12px] font-semibold tabular-nums text-[var(--vs-muted)]">
                      {pr.prNumber}
                    </span>
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="truncate text-[13.5px] font-medium text-[var(--vs-ink)]">
                          {pr.title}
                        </span>
                        {isSelected && (
                          <span className="rounded border border-[var(--vs-border)] px-1.5 py-px font-mono text-[10px] font-medium uppercase tracking-wider text-[var(--vs-subtle)]">
                            active
                          </span>
                        )}
                      </div>
                      <div className="mt-0.5 flex flex-wrap items-center gap-2 font-mono text-[11px] text-[var(--vs-subtle)]">
                        <span>{pr.repoId}</span>
                        <span>/</span>
                        <span className="truncate">{pr.branch}</span>
                        <span>·</span>
                        <span className="tabular-nums">{pr.claims.length} claims</span>
                        {pr.lastVerifyLatencyMs !== null && (
                          <>
                            <span>·</span>
                            <span className="tabular-nums text-emerald-700 dark:text-emerald-400">
                              {pr.lastVerifyLatencyMs.toFixed(2)}ms
                            </span>
                          </>
                        )}
                      </div>
                    </div>
                  </div>

                  <div className="flex shrink-0 items-center gap-3.5 pl-5 sm:pl-0">
                    <span
                      className={`inline-flex items-center rounded border px-2 py-0.5 font-mono text-[10.5px] font-medium tabular-nums ${
                        isVerified
                          ? 'border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                          : isRepaired
                            ? 'border-amber-500/25 bg-amber-500/10 text-amber-800 dark:text-amber-300'
                            : hasViolations
                              ? 'border-rose-500/25 bg-rose-500/10 text-rose-700 dark:text-rose-300'
                              : 'border-[var(--vs-border)] bg-[var(--vs-surface)] text-[var(--vs-muted)]'
                      }`}
                    >
                      {isVerified
                        ? 'Verified'
                        : isRepaired
                          ? 'Repaired'
                          : hasViolations
                            ? `${violationCount} violation${violationCount === 1 ? '' : 's'}`
                            : 'Pending'}
                    </span>

                    <button
                      type="button"
                      disabled={isVerifying}
                      onClick={() => void onQuickVerify(pr.id)}
                      className="inline-flex items-center gap-1.5 text-[12px] font-medium text-[var(--vs-muted)] transition-colors hover:text-[var(--vs-ink)] disabled:opacity-50"
                    >
                      {isVerifying && <Loader2 className="h-3 w-3 animate-spin" />}
                      <span>Quick Check</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => onSelectAndOpenReview(pr.id)}
                      className="inline-flex items-center gap-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3 py-1.5 text-[12px] font-medium text-[var(--vs-ink)] transition-colors hover:border-[var(--vs-border-strong)] hover:bg-[var(--vs-hover)]"
                    >
                      <span>Open Review</span>
                      <ArrowRight className="h-3 w-3" />
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </div>
  );
}
