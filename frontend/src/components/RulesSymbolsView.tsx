import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  ArrowUpRight,
  Code2,
  Database,
  FlaskConical,
  KeyRound,
  RefreshCw,
  Route,
  Search,
  ShieldCheck,
} from 'lucide-react';
import { getRules, postExtract } from '../api';
import type {
  ArtifactBundle,
  ExtractedFact,
  ExtractResponse,
  VerifierRuleSpec,
} from '../types';

export interface RulesSymbolsViewProps {
  bundle: ArtifactBundle;
  onJumpToCode: (filePath: string, line: number) => void;
}

type RulesTabId = 'symbols' | 'rules';
type KindFilterId = 'all' | 'endpoints' | 'auth' | 'sql' | 'functions' | 'tests';

const KIND_FILTERS: { id: KindFilterId; label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'endpoints', label: 'Endpoints' },
  { id: 'auth', label: 'Auth' },
  { id: 'sql', label: 'SQL' },
  { id: 'functions', label: 'Functions' },
  { id: 'tests', label: 'Tests' },
];

const EXTRACTOR_LABELS: Record<string, string> = {
  ast_extractor: 'Python AST',
  openapi_extractor: 'OpenAPI',
  sql_extractor: 'SQL DDL',
  pytest_extractor: 'Pytest',
};

function matchesKindFilter(kind: string, filter: KindFilterId): boolean {
  if (filter === 'all') return true;
  const k = kind.toLowerCase();
  if (filter === 'endpoints') return k.includes('route') || k.includes('endpoint') || k.includes('openapi');
  if (filter === 'auth') return k.includes('auth') || k.includes('guard') || k.includes('security');
  if (filter === 'sql') return k.includes('table') || k.includes('index') || k.includes('column') || k.includes('sql') || k.includes('schema');
  if (filter === 'functions') return k.includes('symbol') || k.includes('func') || k.includes('class') || k.includes('method');
  if (filter === 'tests') return k.includes('test') || k.includes('pytest') || k.includes('coverage') || k.includes('metric');
  return true;
}

function getKindMeta(kind: string): {
  label: string;
  badgeClass: string;
  Icon: typeof Route;
} {
  const k = kind.toLowerCase();
  if (k.includes('route') || k.includes('endpoint') || k.includes('openapi')) {
    return {
      label: kind.replace(/_/g, ' '),
      badgeClass:
        'border-blue-500/25 bg-blue-500/10 text-blue-700 dark:text-blue-300',
      Icon: Route,
    };
  }
  if (k.includes('auth') || k.includes('guard')) {
    return {
      label: kind.replace(/_/g, ' '),
      badgeClass:
        'border-rose-500/25 bg-rose-500/10 text-rose-700 dark:text-rose-300',
      Icon: KeyRound,
    };
  }
  if (k.includes('table') || k.includes('index') || k.includes('sql') || k.includes('schema')) {
    return {
      label: kind.replace(/_/g, ' '),
      badgeClass:
        'border-amber-500/25 bg-amber-500/10 text-amber-800 dark:text-amber-300',
      Icon: Database,
    };
  }
  if (k.includes('test') || k.includes('metric')) {
    return {
      label: kind.replace(/_/g, ' '),
      badgeClass:
        'border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
      Icon: FlaskConical,
    };
  }
  return {
    label: kind.replace(/_/g, ' '),
    badgeClass:
      'border-[var(--vs-border)] bg-[var(--vs-hover)] text-[var(--vs-muted)]',
    Icon: Code2,
  };
}

function formatExtractorLabel(raw: string): string {
  return EXTRACTOR_LABELS[raw] ?? raw.replace(/_/g, ' ');
}

function getRuleExtractors(rule: VerifierRuleSpec): string[] {
  if (Array.isArray(rule.sources) && rule.sources.length > 0) {
    return rule.sources.map(String);
  }
  const raw = rule['extractors'];
  if (Array.isArray(raw)) return raw.map(String);
  return [];
}

function getRuleViolationTypes(rule: VerifierRuleSpec): string[] {
  const raw = rule['violation_types'];
  if (Array.isArray(raw)) return raw.map(String);
  if (typeof rule.violation_type === 'string' && rule.violation_type) {
    return [rule.violation_type];
  }
  return [];
}

function getRuleExampleCatch(rule: VerifierRuleSpec): {
  claim: string;
  groundTruth: string;
  violationType: string;
} | null {
  const raw = rule['example_catch'];
  if (raw && typeof raw === 'object') {
    const obj = raw as Record<string, unknown>;
    const claim = typeof obj['claim'] === 'string' ? obj['claim'] : '';
    const groundTruth = typeof obj['ground_truth'] === 'string' ? obj['ground_truth'] : '';
    const violationType = typeof obj['violation_type'] === 'string' ? obj['violation_type'] : '';
    if (claim || groundTruth) {
      return { claim, groundTruth, violationType };
    }
  }
  if (rule.example_claimed || rule.example_actual) {
    return {
      claim: rule.example_claimed ?? '',
      groundTruth: rule.example_actual ?? '',
      violationType: rule.violation_type ?? '',
    };
  }
  return null;
}

export function RulesSymbolsView({ bundle, onJumpToCode }: RulesSymbolsViewProps) {
  const [rules, setRules] = useState<VerifierRuleSpec[]>([]);
  const [extractData, setExtractData] = useState<ExtractResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [activeTab, setActiveTab] = useState<RulesTabId>('symbols');
  const [kindFilter, setKindFilter] = useState<KindFilterId>('all');
  const [query, setQuery] = useState('');

  const tabListRef = useRef<HTMLDivElement>(null);
  const tableHeadingId = useId();

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [rulesRes, extractRes] = await Promise.all([
        getRules(),
        postExtract(bundle),
      ]);
      setRules(rulesRes.rules);
      setExtractData(extractRes);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Failed to load verifier rules and extracted ground-truth symbols.',
      );
    } finally {
      setLoading(false);
    }
  }, [bundle]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const facts: ExtractedFact[] = extractData?.facts ?? [];
  const summary = extractData?.summary ?? null;

  const filteredFacts = useMemo(() => {
    const q = query.trim().toLowerCase();
    return facts.filter((fact) => {
      if (!matchesKindFilter(fact.kind, kindFilter)) return false;
      if (!q) return true;
      return (
        (fact.key ?? fact.symbol ?? '').toLowerCase().includes(q) ||
        (fact.summary ?? '').toLowerCase().includes(q) ||
        fact.kind.toLowerCase().includes(q) ||
        fact.file_path.toLowerCase().includes(q)
      );
    });
  }, [facts, kindFilter, query]);

  const tabs: { id: RulesTabId; label: string; count: number }[] = [
    { id: 'symbols', label: 'Symbols', count: facts.length },
    { id: 'rules', label: 'Rules', count: rules.length || 8 },
  ];

  const handleTabKeyDown = (e: React.KeyboardEvent, idx: number) => {
    let nextIdx = idx;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') nextIdx = (idx + 1) % tabs.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = tabs.length - 1;
    else return;
    e.preventDefault();
    setActiveTab(tabs[nextIdx].id);
    const buttons = tabListRef.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]');
    buttons?.[nextIdx]?.focus();
  };

  return (
    <div className="space-y-6">
      {/* Header + Compact Inline Summary Bar */}
      <div className="space-y-4 border-b border-[var(--vs-border)] pb-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2.5">
              <h1
                id={tableHeadingId}
                className="text-[20px] font-semibold tracking-tight text-[var(--vs-ink)]"
              >
                Rules &amp; Ground-Truth Symbols
              </h1>
              <span className="inline-flex max-w-full items-center break-all rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 py-0.5 font-mono text-[11px] font-medium text-[var(--vs-muted)]">
                {bundle.repo_id}
              </span>
            </div>
            <p className="mt-1 text-[13px] text-[var(--vs-muted)]">
              Live AST, OpenAPI, SQL DDL, and pytest facts extracted for deterministic verification.
            </p>
          </div>

          <button
            type="button"
            onClick={() => void loadData()}
            className="inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3 text-[12px] font-medium text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
            Re-extract
          </button>
        </div>

        {/* Clean, Scannable Summary Strip (replaces 7-column spreadsheet grid) */}
        <section
          aria-label="Extracted fact counts"
          className="flex flex-wrap items-center gap-x-6 gap-y-2 pt-1 font-mono text-[12px]"
        >
          <div className="flex items-baseline gap-2">
            <span className="text-[16px] font-semibold tabular-nums text-[var(--vs-ink)]">
              {loading && !summary ? '—' : summary?.total_facts ?? 0}
            </span>
            <span className="font-sans text-[12px] text-[var(--vs-muted)]">total facts</span>
          </div>
          <span className="hidden h-3.5 w-px bg-[var(--vs-border)] sm:inline-block" aria-hidden="true" />
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11.5px] tabular-nums text-[var(--vs-muted)]">
            <span>
              <strong className="font-semibold text-[var(--vs-ink)]">{summary?.endpoints ?? 0}</strong>{' '}
              endpoints
            </span>
            <span>
              <strong className="font-semibold text-rose-700 dark:text-rose-400">
                {summary?.auth_guards ?? 0}
              </strong>{' '}
              auth guards
            </span>
            <span>
              <strong className="font-semibold text-amber-700 dark:text-amber-400">
                {(summary?.db_tables ?? 0) + (summary?.db_indexes ?? 0)}
              </strong>{' '}
              SQL ({summary?.db_tables ?? 0} tables, {summary?.db_indexes ?? 0} idx)
            </span>
            <span>
              <strong className="font-semibold text-[var(--vs-ink)]">{summary?.symbols ?? 0}</strong>{' '}
              functions
            </span>
            <span>
              <strong className="font-semibold text-emerald-700 dark:text-emerald-400">
                {summary?.test_metrics ?? 0}
              </strong>{' '}
              tests
            </span>
          </div>
        </section>
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/30 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-700 dark:text-rose-300">
          {error}
        </div>
      )}

      {/* Single Unified Control Row: Tab Switcher + Search + Kind Filter */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div
          ref={tabListRef}
          role="tablist"
          aria-label="Rules and symbols sections"
          className="vs-tablist gap-5 border-b border-[var(--vs-border)]"
        >
          {tabs.map((tab, idx) => {
            const selected = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                id={`rules-tab-${tab.id}`}
                aria-selected={selected}
                tabIndex={selected ? 0 : -1}
                onClick={() => setActiveTab(tab.id)}
                onKeyDown={(e) => handleTabKeyDown(e, idx)}
                className="vs-tab py-2 text-[13px]"
              >
                <span>{tab.label}</span>
                <span className="font-mono text-[11px] tabular-nums text-[var(--vs-subtle)]">
                  {tab.count}
                </span>
              </button>
            );
          })}
        </div>

        {activeTab === 'symbols' && (
          <div className="flex w-full min-w-0 flex-wrap items-center gap-2.5 sm:w-auto">
            <div className="relative min-w-0 flex-1 sm:w-64 sm:flex-none">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--vs-subtle)]" aria-hidden="true" />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter symbol, path, summary…"
                aria-label="Filter extracted symbols"
                className="h-8 w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] pl-8 pr-3 text-[12px] text-[var(--vs-ink)] outline-none placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)]"
              />
            </div>

            <div
              role="group"
              aria-label="Filter by symbol kind"
              className="inline-flex max-w-full flex-wrap items-center gap-0.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] p-0.5 text-[11.5px]"
            >
              {KIND_FILTERS.map((filter) => (
                <button
                  key={filter.id}
                  type="button"
                  onClick={() => setKindFilter(filter.id)}
                  className={`rounded px-2 py-1 font-medium transition-colors ${
                    kindFilter === filter.id
                      ? 'bg-[var(--vs-hover)] text-[var(--vs-ink)]'
                      : 'text-[var(--vs-muted)] hover:text-[var(--vs-ink)]'
                  }`}
                >
                  {filter.label}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Tab 1: Extracted Symbols (natural page scroll, zero inner scroll trap, zero column collision) */}
      <div
        role="tabpanel"
        id="rules-panel-symbols"
        aria-labelledby="rules-tab-symbols"
        hidden={activeTab !== 'symbols'}
      >
        <div className="border-y border-[var(--vs-border)]">
          {filteredFacts.length === 0 ? (
            <div className="px-6 py-14 text-center text-[13px] text-[var(--vs-muted)]">
              {loading
                ? 'Extracting ground-truth symbols…'
                : facts.length === 0
                  ? 'No symbols extracted from the active artifact bundle.'
                  : 'No extracted symbols match the current search or kind filter.'}
            </div>
          ) : (
            <div
              tabIndex={0}
              role="region"
              aria-label="Extracted symbols table"
              className="table-wrapper thin-scroll"
            >
              <table className="vs-table table-fixed">
                <colgroup>
                  <col className="w-[132px]" />
                  <col className="w-[176px]" />
                  <col />
                  <col className="w-[200px]" />
                </colgroup>
                <thead>
                  <tr>
                    <th className="w-[132px]">Kind</th>
                    <th className="w-[176px]">Symbol / Key</th>
                    <th>Summary</th>
                    <th className="w-[200px] text-right">Location</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredFacts.map((fact) => {
                    const meta = getKindMeta(fact.kind);
                    const KindIcon = meta.Icon;
                    const safeLine =
                      Number.isSafeInteger(fact.line_start) && fact.line_start > 0
                        ? fact.line_start
                        : 1;
                    return (
                      <tr key={fact.fact_id}>
                        <th className="whitespace-nowrap align-top">
                          <span
                            className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[10.5px] font-medium capitalize ${meta.badgeClass}`}
                          >
                            <KindIcon className="h-3 w-3 shrink-0" aria-hidden="true" />
                            {meta.label}
                          </span>
                        </th>
                        <td
                          data-label="Symbol"
                          className="min-w-0 overflow-hidden [overflow-wrap:anywhere] align-top font-mono text-[11.5px] font-semibold text-[var(--vs-ink)]"
                        >
                          {fact.key ?? fact.symbol ?? fact.fact_id}
                        </td>
                        <td
                          data-label="Summary"
                          className="min-w-0 overflow-hidden whitespace-normal pr-4 align-top font-mono text-[11.5px] leading-[1.5] text-[var(--vs-muted)]"
                        >
                          <div
                            className="min-w-0 max-w-full overflow-hidden [overflow-wrap:anywhere] pr-2"
                            title={fact.summary ?? undefined}
                          >
                            {fact.summary ?? '—'}
                          </div>
                        </td>
                        <td
                          data-label="Location"
                          className="overflow-hidden whitespace-nowrap text-right align-top"
                        >
                          {fact.file_path ? (
                            <button
                              type="button"
                              onClick={() => onJumpToCode(fact.file_path, safeLine)}
                              className="inline-flex max-w-full min-w-0 items-center gap-1 rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 py-0.5 font-mono text-[11px] font-medium text-[var(--vs-ink)] transition-colors hover:border-[var(--vs-border-strong)] hover:bg-[var(--vs-hover)]"
                              title={`Jump to ${fact.file_path}:${fact.line_start} in Review`}
                            >
                              <span className="min-w-0 truncate">
                                {fact.file_path}:{fact.line_start}
                              </span>
                              <ArrowUpRight className="h-3 w-3 shrink-0 text-[var(--vs-subtle)]" aria-hidden="true" />
                            </button>
                          ) : (
                            <span className="font-mono text-[11px] text-[var(--vs-subtle)]">—</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {/* Tab 2: 8 Deterministic Rules */}
      <div
        role="tabpanel"
        id="rules-panel-rules"
        aria-labelledby="rules-tab-rules"
        hidden={activeTab !== 'rules'}
      >
        <div>
          {rules.length === 0 ? (
            <div className="border-y border-[var(--vs-border)] px-6 py-14 text-center text-[13px] text-[var(--vs-muted)]">
              {loading ? 'Loading deterministic verifier rules…' : 'No rule definitions returned by API.'}
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-x-8 gap-y-6 lg:grid-cols-2">
              {rules.map((rule) => {
                const extractors = getRuleExtractors(rule);
                const violationTypes = getRuleViolationTypes(rule);
                const exampleCatch = getRuleExampleCatch(rule);
                const ruleIdLabel = rule.rule_id ?? rule.id;
                return (
                  <article
                    key={ruleIdLabel}
                    className="flex flex-col border-b border-[var(--vs-border)] pb-5"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <ShieldCheck
                          className="h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400"
                          aria-hidden="true"
                        />
                        <span className="font-mono text-[11px] font-semibold text-[var(--vs-muted)]">
                          {ruleIdLabel}
                        </span>
                      </div>
                      <span className="inline-flex items-center rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--vs-muted)]">
                        {rule.claim_type}
                      </span>
                    </div>

                    <h2 className="mt-2.5 text-[14px] font-semibold text-[var(--vs-ink)]">
                      {rule.title}
                    </h2>
                    <p className="mt-1 text-[12.5px] leading-relaxed text-[var(--vs-muted)]">
                      {rule.description}
                    </p>

                    {/* Source Extractors */}
                    <div className="mt-3 flex flex-wrap items-center gap-1.5">
                      <span className="text-[10px] font-medium uppercase tracking-wider text-[var(--vs-subtle)]">
                        Extractors:
                      </span>
                      {extractors.map((ext) => (
                        <span
                          key={ext}
                          className="rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 py-0.5 font-mono text-[10.5px] font-medium text-[var(--vs-muted)]"
                        >
                          {formatExtractorLabel(ext)}
                        </span>
                      ))}
                    </div>

                    {/* Violation Types */}
                    {violationTypes.length > 0 && (
                      <div className="mt-2 flex flex-wrap gap-1">
                        {violationTypes.map((vt) => (
                          <span
                            key={vt}
                            className="rounded bg-rose-500/10 px-1.5 py-0.5 font-mono text-[10px] text-rose-700 dark:text-rose-300"
                          >
                            {vt}
                          </span>
                        ))}
                      </div>
                    )}

                    {/* Inline Example Catch */}
                    {exampleCatch && (
                      <div className="mt-4 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] p-3 text-[11.5px]">
                        <div className="mb-1.5 flex items-center justify-between gap-2">
                          <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--vs-subtle)]">
                            Example Catch
                          </span>
                          {exampleCatch.violationType && (
                            <span className="font-mono text-[10px] text-rose-700 dark:text-rose-400">
                              {exampleCatch.violationType}
                            </span>
                          )}
                        </div>
                        <div className="space-y-1 font-mono leading-snug">
                          {exampleCatch.claim && (
                            <div className="break-words rounded bg-rose-500/10 px-2 py-1 text-rose-700 dark:text-rose-300">
                              <span className="mr-1.5 font-bold">−</span>
                              {exampleCatch.claim}
                            </div>
                          )}
                          {exampleCatch.groundTruth && (
                            <div className="break-words rounded bg-emerald-500/10 px-2 py-1 text-emerald-700 dark:text-emerald-300">
                              <span className="mr-1.5 font-bold">+</span>
                              {exampleCatch.groundTruth}
                            </div>
                          )}
                        </div>
                      </div>
                    )}
                  </article>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
