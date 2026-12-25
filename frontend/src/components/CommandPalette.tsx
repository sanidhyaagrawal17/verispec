import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BookOpen,
  Code2,
  CornerDownLeft,
  FileCode2,
  GitPullRequest,
  Play,
  Plus,
  ReceiptText,
  Scale,
  Search,
  Sparkles,
  Terminal,
} from 'lucide-react';
import type { ActiveRoute, ArtifactBundle, InsightsTab, PullRequestItem } from '../types';

export interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  prs: PullRequestItem[];
  activeBundle: ArtifactBundle;
  onNavigate: (route: ActiveRoute, insightsTab?: InsightsTab) => void;
  onSelectPr: (prId: string) => void;
  onOpenNewPr: () => void;
  onOpenGuide: () => void;
  onJumpToFile: (filePath: string) => void;
  onRunVerify: () => void;
  onRunAutoFix: () => void;
}

interface PaletteItem {
  id: string;
  group: 'Actions' | 'Navigation' | 'Pull Requests' | 'Active Repo Files';
  label: string;
  hint?: string;
  icon: typeof Search;
  keywords: string;
  onSelect: () => void;
}

export function CommandPalette({
  open,
  onClose,
  prs,
  activeBundle,
  onNavigate,
  onSelectPr,
  onOpenNewPr,
  onOpenGuide,
  onJumpToFile,
  onRunVerify,
  onRunAutoFix,
}: CommandPaletteProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open && !dialog.open) {
      setQuery('');
      setActiveIndex(0);
      dialog.showModal();
      window.setTimeout(() => inputRef.current?.focus(), 0);
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Keep state synced on native close/cancel + Safari light-dismiss fallback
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

    const hasClosedBy =
      typeof HTMLDialogElement !== 'undefined' && 'closedBy' in HTMLDialogElement.prototype;
    const handleClick = (e: MouseEvent) => {
      if (hasClosedBy || e.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        e.clientX >= rect.left &&
        e.clientX <= rect.right &&
        e.clientY >= rect.top &&
        e.clientY <= rect.bottom;
      if (!inside) dialog.close();
    };
    dialog.addEventListener('click', handleClick);

    return () => {
      dialog.removeEventListener('close', handleClose);
      dialog.removeEventListener('cancel', handleCancel);
      dialog.removeEventListener('click', handleClick);
    };
  }, [onClose]);

  const allItems = useMemo<PaletteItem[]>(() => {
    const runAndClose = (fn: () => void) => () => {
      dialogRef.current?.close();
      fn();
    };

    const actions: PaletteItem[] = [
      {
        id: 'act-new-pr',
        group: 'Actions',
        label: 'New PR Check',
        hint: 'Scan repo or paste Markdown',
        icon: Plus,
        keywords: 'new pr check scan local repo paste markdown import json create',
        onSelect: runAndClose(onOpenNewPr),
      },
      {
        id: 'act-guide',
        group: 'Actions',
        label: 'Open How It Works Guide',
        hint: '15s walkthrough',
        icon: BookOpen,
        keywords: 'how it works guide video walkthrough remotion help demo',
        onSelect: runAndClose(onOpenGuide),
      },
      {
        id: 'act-verify',
        group: 'Actions',
        label: 'Run Static Check (<1ms)',
        hint: 'Ctrl+Enter',
        icon: Play,
        keywords: 'run static verify check claims symbolic ast',
        onSelect: runAndClose(() => {
          onNavigate('/review');
          onRunVerify();
        }),
      },
      {
        id: 'act-cegis',
        group: 'Actions',
        label: 'Run Auto-Fix (CEGIS)',
        hint: 'Ctrl+Shift+Enter',
        icon: Sparkles,
        keywords: 'auto fix repair cegis gpu llm stream',
        onSelect: runAndClose(() => {
          onNavigate('/review');
          onRunAutoFix();
        }),
      },
    ];

    const nav: PaletteItem[] = [
      {
        id: 'nav-review',
        group: 'Navigation',
        label: 'Review',
        hint: 'Claims & inline diff',
        icon: Code2,
        keywords: 'review workbench ide editor code diagnostics diff home',
        onSelect: runAndClose(() => onNavigate('/review')),
      },
      {
        id: 'nav-prs',
        group: 'Navigation',
        label: 'Pull Requests',
        hint: `${prs.length} queued`,
        icon: GitPullRequest,
        keywords: 'pull requests prs inbox queue',
        onSelect: runAndClose(() => onNavigate('/prs')),
      },
      {
        id: 'nav-insights-benchmarks',
        group: 'Navigation',
        label: 'Insights · Benchmarks',
        hint: '500-Bench · OOD-24',
        icon: Activity,
        keywords: 'insights benchmarks evals metrics f1 ood rtx 4050',
        onSelect: runAndClose(() => onNavigate('/insights', 'benchmarks')),
      },
      {
        id: 'nav-insights-rules',
        group: 'Navigation',
        label: 'Insights · Rules & AST',
        hint: '8 rules · AST facts',
        icon: Scale,
        keywords: 'insights rules symbols ast extractor formal',
        onSelect: runAndClose(() => onNavigate('/insights', 'rules')),
      },
      {
        id: 'nav-insights-audit',
        group: 'Navigation',
        label: 'Insights · Audit Log',
        hint: 'SQLite WAL ledger',
        icon: ReceiptText,
        keywords: 'insights audit log history runs replay sqlite',
        onSelect: runAndClose(() => onNavigate('/insights', 'audit')),
      },
      {
        id: 'nav-insights-cicd',
        group: 'Navigation',
        label: 'Insights · CI/CD Gate',
        hint: 'GitHub Actions · Docker',
        icon: Terminal,
        keywords: 'insights ci cd cli gate github actions docker api docs integrations',
        onSelect: runAndClose(() => onNavigate('/insights', 'cicd')),
      },
    ];

    const prItems: PaletteItem[] = prs.map((pr) => ({
      id: `pr-${pr.id}`,
      group: 'Pull Requests',
      label: `${pr.prNumber} · ${pr.title}`,
      hint: `${pr.repoId} · ${pr.branch}`,
      icon: GitPullRequest,
      keywords: `${pr.prNumber} ${pr.title} ${pr.repoId} ${pr.branch} ${pr.status}`,
      onSelect: runAndClose(() => {
        onSelectPr(pr.id);
        onNavigate('/review');
      }),
    }));

    const repoFileKeys = [
      ...Object.keys(activeBundle.python_files),
      ...(activeBundle.openapi_yaml ? ['openapi.yaml'] : []),
      ...(activeBundle.sql_ddl ? ['schema.sql'] : []),
      ...(activeBundle.pytest_log ? ['pytest.log'] : []),
    ];

    const fileItems: PaletteItem[] = repoFileKeys.map((filePath) => ({
      id: `file-${filePath}`,
      group: 'Active Repo Files',
      label: filePath,
      hint: activeBundle.repo_id,
      icon: FileCode2,
      keywords: `${filePath} file source code`,
      onSelect: runAndClose(() => {
        onNavigate('/review');
        onJumpToFile(filePath);
      }),
    }));

    return [...actions, ...nav, ...prItems, ...fileItems];
  }, [
    activeBundle,
    onJumpToFile,
    onNavigate,
    onOpenGuide,
    onOpenNewPr,
    onRunAutoFix,
    onRunVerify,
    onSelectPr,
    prs,
  ]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return allItems;
    const tokens = q.split(/\s+/);
    return allItems.filter((item) => {
      const hay = `${item.label} ${item.hint ?? ''} ${item.group} ${item.keywords}`.toLowerCase();
      return tokens.every((t) => hay.includes(t));
    });
  }, [allItems, query]);

  useEffect(() => {
    setActiveIndex(0);
  }, [query]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setActiveIndex((prev) => (filtered.length === 0 ? 0 : (prev + 1) % filtered.length));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setActiveIndex((prev) =>
        filtered.length === 0 ? 0 : (prev - 1 + filtered.length) % filtered.length,
      );
    } else if (e.key === 'Enter') {
      e.preventDefault();
      const target = filtered[activeIndex];
      if (target) {
        target.onSelect();
      }
    }
  };

  const grouped = useMemo(() => {
    const order: PaletteItem['group'][] = [
      'Actions',
      'Navigation',
      'Pull Requests',
      'Active Repo Files',
    ];
    return order
      .map((group) => ({
        group,
        items: filtered.filter((item) => item.group === group),
      }))
      .filter((g) => g.items.length > 0);
  }, [filtered]);

  let flatCursor = -1;

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: 'any' } as Record<string, unknown>)}
      aria-label="Command palette"
      className="verispec-dialog w-[min(620px,calc(100vw-2rem))] overflow-hidden"
    >
      <div className="flex flex-col" onKeyDown={handleKeyDown}>
        <div className="flex items-center gap-2.5 border-b border-[var(--vs-border)] px-4 py-3">
          <Search className="h-4 w-4 shrink-0 text-[var(--vs-subtle)]" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to a route, PR, repo file, or action…"
            className="w-full bg-transparent text-[13.5px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:outline-none"
          />
          <kbd className="shrink-0 rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--vs-subtle)]">
            ESC
          </kbd>
        </div>

        <div className="thin-scroll max-h-[380px] overflow-y-auto p-2">
          {grouped.length === 0 ? (
            <div className="px-4 py-8 text-center text-[13px] text-[var(--vs-muted)]">
              No matching routes, PRs, files, or actions for &ldquo;{query}&rdquo;.
            </div>
          ) : (
            grouped.map((section) => (
              <div key={section.group} className="mb-2 last:mb-0">
                <div className="px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--vs-subtle)]">
                  {section.group}
                </div>
                <ul className="space-y-0.5">
                  {section.items.map((item) => {
                    flatCursor += 1;
                    const idx = flatCursor;
                    const isSelected = idx === activeIndex;
                    const Icon = item.icon;
                    return (
                      <li key={item.id}>
                        <button
                          type="button"
                          onMouseEnter={() => setActiveIndex(idx)}
                          onClick={item.onSelect}
                          className={`flex w-full items-center justify-between gap-3 rounded-md px-2.5 py-2 text-left text-[13px] transition-colors ${
                            isSelected
                              ? 'bg-[var(--vs-hover)] text-[var(--vs-ink)]'
                              : 'text-[var(--vs-muted)] hover:bg-[var(--vs-hover)]/60 hover:text-[var(--vs-ink)]'
                          }`}
                        >
                          <span className="flex min-w-0 items-center gap-2.5">
                            <Icon
                              className={`h-4 w-4 shrink-0 ${
                                isSelected
                                  ? 'text-[var(--vs-ink)]'
                                  : 'text-[var(--vs-subtle)]'
                              }`}
                            />
                            <span className="truncate font-medium">{item.label}</span>
                          </span>
                          <span className="flex shrink-0 items-center gap-2">
                            {item.hint && (
                              <span className="hidden max-w-[180px] truncate font-mono text-[11px] text-[var(--vs-subtle)] sm:inline">
                                {item.hint}
                              </span>
                            )}
                            {isSelected && (
                              <CornerDownLeft className="h-3.5 w-3.5 text-[var(--vs-muted)]" />
                            )}
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </div>
            ))
          )}
        </div>

        <div className="flex items-center justify-between border-t border-[var(--vs-border)] bg-[var(--vs-canvas)] px-4 py-2 text-[11px] text-[var(--vs-muted)]">
          <div className="flex items-center gap-3">
            <span>↑↓ Navigate</span>
            <span>↵ Select</span>
            <span>ESC Close</span>
          </div>
          <span className="font-mono tabular-nums">{filtered.length} commands</span>
        </div>
      </div>
    </dialog>
  );
}
