import { useRef } from 'react';
import type { ArtifactBundle, Claim, InsightsTab, RuntimeInfo } from '../types';
import { BenchmarksView } from './BenchmarksView';
import { RulesSymbolsView } from './RulesSymbolsView';
import { AuditLedgerView } from './AuditLedgerView';
import { IntegrationsView } from './IntegrationsView';

export interface InsightsViewProps {
  activeTab: InsightsTab;
  onSelectTab: (tab: InsightsTab) => void;
  bundle: ArtifactBundle;
  runtime: RuntimeInfo | null;
  onJumpToCode: (filePath: string, line: number) => void;
  onLoadAuditBundle: (bundle: ArtifactBundle, claims: Claim[], title: string) => void;
}

const INSIGHTS_TABS: { id: InsightsTab; label: string }[] = [
  { id: 'benchmarks', label: 'Benchmarks' },
  { id: 'rules', label: 'Rules & AST' },
  { id: 'audit', label: 'Audit Log' },
  { id: 'cicd', label: 'CI/CD Gate' },
];

export function InsightsView({
  activeTab,
  onSelectTab,
  bundle,
  runtime,
  onJumpToCode,
  onLoadAuditBundle,
}: InsightsViewProps) {
  const tabListRef = useRef<HTMLDivElement>(null);

  const handleTabKeyDown = (e: React.KeyboardEvent, idx: number) => {
    let nextIdx = idx;
    if (e.key === 'ArrowRight') nextIdx = (idx + 1) % INSIGHTS_TABS.length;
    else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + INSIGHTS_TABS.length) % INSIGHTS_TABS.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = INSIGHTS_TABS.length - 1;
    else return;
    e.preventDefault();
    onSelectTab(INSIGHTS_TABS[nextIdx].id);
    const buttons = tabListRef.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]');
    buttons?.[nextIdx]?.focus();
  };

  return (
    <div className="min-h-full bg-[var(--vs-canvas)]">
      {/* Sticky Frameless Hairline Sub-Tab Strip */}
      <div className="sticky top-0 z-10 border-b border-[var(--vs-border)] bg-[var(--vs-canvas)]/95 backdrop-blur-sm">
        <div
          ref={tabListRef}
          role="tablist"
          aria-label="Insights sections"
          className="vs-tablist thin-scroll mx-auto flex w-full max-w-6xl items-center gap-6 overflow-x-auto px-6 sm:px-8"
        >
          {INSIGHTS_TABS.map((tab, idx) => {
            const selected = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                id={`insights-tab-${tab.id}`}
                aria-selected={selected}
                tabIndex={selected ? 0 : -1}
                onClick={() => onSelectTab(tab.id)}
                onKeyDown={(e) => handleTabKeyDown(e, idx)}
                className="vs-tab py-3 text-[13px]"
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Tabpanels (zero layout/padding directly on role="tabpanel" per modern-web-guidance) */}
      <div
        role="tabpanel"
        id="insights-panel-benchmarks"
        aria-labelledby="insights-tab-benchmarks"
        hidden={activeTab !== 'benchmarks'}
      >
        <div className="mx-auto w-full max-w-6xl px-6 py-7 sm:px-8">
          <BenchmarksView />
        </div>
      </div>

      <div
        role="tabpanel"
        id="insights-panel-rules"
        aria-labelledby="insights-tab-rules"
        hidden={activeTab !== 'rules'}
      >
        <div className="mx-auto w-full max-w-6xl px-6 py-7 sm:px-8">
          <RulesSymbolsView bundle={bundle} onJumpToCode={onJumpToCode} />
        </div>
      </div>

      <div
        role="tabpanel"
        id="insights-panel-audit"
        aria-labelledby="insights-tab-audit"
        hidden={activeTab !== 'audit'}
      >
        <div className="mx-auto w-full max-w-6xl px-6 py-7 sm:px-8">
          <AuditLedgerView
            onReplayRun={(payload) => {
              if (payload.bundle) {
                onLoadAuditBundle(
                  payload.bundle,
                  payload.claims ?? [],
                  `Audit Replay · ${payload.repoId}`,
                );
              }
            }}
          />
        </div>
      </div>

      <div
        role="tabpanel"
        id="insights-panel-cicd"
        aria-labelledby="insights-tab-cicd"
        hidden={activeTab !== 'cicd'}
      >
        <div className="mx-auto w-full max-w-6xl px-6 py-7 sm:px-8">
          <IntegrationsView runtime={runtime} repoId={bundle.repo_id} />
        </div>
      </div>
    </div>
  );
}
