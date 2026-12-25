import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowUpRight,
  Check,
  Code2,
  Columns2,
  Copy,
  Loader2,
  PanelRightClose,
  PanelRightOpen,
  Plus,
  RefreshCw,
  RotateCcw,
  Rows2,
  Square,
  Trash2,
  Wand2,
} from 'lucide-react';
import type {
  ArtifactBundle,
  AutoFixRecord,
  CEGISResult,
  Claim,
  ClaimType,
  Counterexample,
  JumpTarget,
  PullRequestItem,
  RiskOverviewResponse,
  SlicedContext,
  StreamEventEntry,
  ThemeMode,
} from '../types';
import { ALL_CLAIM_TYPES } from '../types';
import {
  computeAllClaimDiffs,
  findFixedRound,
  formatRepairedPrMarkdown,
} from '../utils/wordDiff';
import { AiRiskOverview } from './AiRiskOverview';
import { CodeCanvas } from './CodeCanvas';
import { FixDiffModal } from './FixDiffModal';
import { FixDiffPanel } from './FixDiffPanel';
import { VisualGraphPanel } from './VisualGraphPanel';

export interface ReviewWorkspaceProps {
  theme: ThemeMode;
  prs: PullRequestItem[];
  activePr: PullRequestItem;
  activePrId: string;
  onSelectPr: (prId: string) => void;
  bundle: ArtifactBundle;
  claims: Claim[];
  claimsRawJson: string;
  claimsJsonError: string | null;
  mode: 'idle' | 'verify' | 'cegis';
  isBusy: boolean;
  isStreaming: boolean;
  apiError: string | null;
  initialViolations: number | null;
  currentViolations: number | null;
  counterexamples: Counterexample[];
  cegisResult: CEGISResult | null;
  slicedContext: SlicedContext | null;
  streamLog: StreamEventEntry[];
  verifyLatencyMs: number | null;
  activeModelName: string;
  failingClaimIds: Set<string>;
  verifiedClaimIds: Set<string>;
  repairedClaimIds: Set<string>;
  autoFixRecord: AutoFixRecord | null;
  onRevertAutoFix: () => void;
  riskOverview: RiskOverviewResponse | null;
  riskOverviewLoading: boolean;
  riskOverviewError: string | null;
  onRegenerateOverview: () => void;
  jumpTarget: JumpTarget | null;
  onJumpToLocation: (filePath: string, line: number) => void;
  onBundleChange: (next: ArtifactBundle) => void;
  onClaimsChange: (next: Claim[]) => void;
  onClaimsRawChange: (raw: string) => void;
  onRunVerify: () => void;
  onStreamCEGIS: () => void;
  onAbortStream: () => void;
}

type InspectorTab = 'summary' | 'claims' | 'graph' | 'diff';
type SplitLayoutPref = 'auto' | 'side' | 'stack';

const SIDE_SPLIT_BREAKPOINT = 820;
const INSPECTOR_WIDTH_KEY = 'verispec-inspector-width';
const INSPECTOR_HEIGHT_KEY = 'verispec-inspector-height';
const DEFAULT_INSPECTOR_WIDTH = 408;
const DEFAULT_INSPECTOR_HEIGHT = 280;
const MIN_INSPECTOR_WIDTH = 280;
const MAX_INSPECTOR_WIDTH_CAP = 680;
const MIN_CODE_WIDTH = 300;
const MIN_INSPECTOR_HEIGHT = 160;
const MAX_INSPECTOR_HEIGHT_CAP = 520;
const MIN_CODE_HEIGHT = 160;

function readPersistedSize(key: string, fallback: number): number {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    const parsed = Number(raw);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
  } catch {
    return fallback;
  }
}

function persistSize(key: string, value: number): void {
  try {
    window.localStorage.setItem(key, String(Math.round(value)));
  } catch {
    // Ignore storage errors (private browsing / quota)
  }
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, Math.round(value)));
}

export function ReviewWorkspace({
  theme,
  prs,
  activePr,
  activePrId,
  onSelectPr,
  bundle,
  claims,
  claimsRawJson,
  claimsJsonError,
  isBusy,
  isStreaming,
  apiError,
  initialViolations,
  currentViolations,
  counterexamples,
  cegisResult,
  slicedContext,
  streamLog,
  verifyLatencyMs,
  activeModelName,
  failingClaimIds,
  verifiedClaimIds,
  repairedClaimIds,
  autoFixRecord,
  onRevertAutoFix,
  riskOverview,
  riskOverviewLoading,
  riskOverviewError,
  onRegenerateOverview,
  jumpTarget,
  onJumpToLocation,
  onBundleChange,
  onClaimsChange,
  onClaimsRawChange,
  onRunVerify,
  onStreamCEGIS,
  onAbortStream,
}: ReviewWorkspaceProps) {
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('summary');
  const [jsonMode, setJsonMode] = useState(false);
  const [diffModalOpen, setDiffModalOpen] = useState(false);
  const [diffModalFocusClaimId, setDiffModalFocusClaimId] = useState<string | null>(null);
  const [barCopied, setBarCopied] = useState(false);
  const [layoutPref, setLayoutPref] = useState<SplitLayoutPref>('auto');
  const [containerSize, setContainerSize] = useState<{ width: number; height: number }>({
    width: 0,
    height: 0,
  });
  const [inspectorWidth, setInspectorWidth] = useState<number>(() =>
    readPersistedSize(INSPECTOR_WIDTH_KEY, DEFAULT_INSPECTOR_WIDTH),
  );
  const [inspectorHeight, setInspectorHeight] = useState<number>(() =>
    readPersistedSize(INSPECTOR_HEIGHT_KEY, DEFAULT_INSPECTOR_HEIGHT),
  );
  const [isDraggingSplitter, setIsDraggingSplitter] = useState(false);
  const splitContainerRef = useRef<HTMLDivElement>(null);
  const dragStateRef = useRef<{
    pointerId: number;
    startPos: number;
    startSize: number;
    isStacked: boolean;
  } | null>(null);
  const inspectorTabListRef = useRef<HTMLDivElement>(null);
  const lastSeenFixTsRef = useRef<string | null>(null);

  useEffect(() => {
    const el = splitContainerRef.current;
    if (!el) return;

    const update = () => {
      const rect = el.getBoundingClientRect();
      setContainerSize((prev) =>
        Math.abs(prev.width - rect.width) < 1 && Math.abs(prev.height - rect.height) < 1
          ? prev
          : { width: rect.width, height: rect.height },
      );
    };

    update();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const isStacked =
    layoutPref === 'stack'
      ? true
      : layoutPref === 'side'
        ? false
        : containerSize.width > 0 && containerSize.width < SIDE_SPLIT_BREAKPOINT;

  const maxInspectorWidth =
    containerSize.width > 0
      ? Math.max(MIN_INSPECTOR_WIDTH, Math.min(MAX_INSPECTOR_WIDTH_CAP, Math.round(containerSize.width - MIN_CODE_WIDTH)))
      : MAX_INSPECTOR_WIDTH_CAP;
  const maxInspectorHeight =
    containerSize.height > 0
      ? Math.max(MIN_INSPECTOR_HEIGHT, Math.min(MAX_INSPECTOR_HEIGHT_CAP, Math.round(containerSize.height - MIN_CODE_HEIGHT)))
      : MAX_INSPECTOR_HEIGHT_CAP;

  const effectiveWidth = clamp(inspectorWidth, MIN_INSPECTOR_WIDTH, maxInspectorWidth);
  const effectiveHeight = clamp(inspectorHeight, MIN_INSPECTOR_HEIGHT, maxInspectorHeight);

  const handleToggleOrientation = useCallback(() => {
    setLayoutPref(isStacked ? 'side' : 'stack');
  }, [isStacked]);

  const handleSeparatorPointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      dragStateRef.current = {
        pointerId: e.pointerId,
        startPos: isStacked ? e.clientY : e.clientX,
        startSize: isStacked ? effectiveHeight : effectiveWidth,
        isStacked,
      };
      setIsDraggingSplitter(true);
    },
    [effectiveHeight, effectiveWidth, isStacked],
  );

  const handleSeparatorPointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      const drag = dragStateRef.current;
      if (!drag || drag.pointerId !== e.pointerId) return;
      const currentPos = drag.isStacked ? e.clientY : e.clientX;
      const delta = drag.startPos - currentPos;
      if (drag.isStacked) {
        const next = clamp(drag.startSize + delta, MIN_INSPECTOR_HEIGHT, maxInspectorHeight);
        setInspectorHeight(next);
        persistSize(INSPECTOR_HEIGHT_KEY, next);
      } else {
        const next = clamp(drag.startSize + delta, MIN_INSPECTOR_WIDTH, maxInspectorWidth);
        setInspectorWidth(next);
        persistSize(INSPECTOR_WIDTH_KEY, next);
      }
    },
    [maxInspectorHeight, maxInspectorWidth],
  );

  const handleSeparatorPointerEnd = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragStateRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    dragStateRef.current = null;
    setIsDraggingSplitter(false);
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore if pointer capture already released
    }
  }, []);

  const handleSeparatorKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLDivElement>) => {
      const step = e.shiftKey ? 64 : 24;
      if (isStacked) {
        let next: number | null = null;
        if (e.key === 'ArrowUp') next = effectiveHeight + step;
        else if (e.key === 'ArrowDown') next = effectiveHeight - step;
        else if (e.key === 'Home') next = MIN_INSPECTOR_HEIGHT;
        else if (e.key === 'End') next = maxInspectorHeight;
        else if (e.key === 'Enter') next = DEFAULT_INSPECTOR_HEIGHT;
        if (next === null) return;
        e.preventDefault();
        const clamped = clamp(next, MIN_INSPECTOR_HEIGHT, maxInspectorHeight);
        setInspectorHeight(clamped);
        persistSize(INSPECTOR_HEIGHT_KEY, clamped);
      } else {
        let next: number | null = null;
        if (e.key === 'ArrowLeft') next = effectiveWidth + step;
        else if (e.key === 'ArrowRight') next = effectiveWidth - step;
        else if (e.key === 'Home') next = MIN_INSPECTOR_WIDTH;
        else if (e.key === 'End') next = maxInspectorWidth;
        else if (e.key === 'Enter') next = DEFAULT_INSPECTOR_WIDTH;
        if (next === null) return;
        e.preventDefault();
        const clamped = clamp(next, MIN_INSPECTOR_WIDTH, maxInspectorWidth);
        setInspectorWidth(clamped);
        persistSize(INSPECTOR_WIDTH_KEY, clamped);
      }
    },
    [effectiveHeight, effectiveWidth, isStacked, maxInspectorHeight, maxInspectorWidth],
  );

  const handleSeparatorDoubleClick = useCallback(() => {
    if (isStacked) {
      const clamped = clamp(DEFAULT_INSPECTOR_HEIGHT, MIN_INSPECTOR_HEIGHT, maxInspectorHeight);
      setInspectorHeight(clamped);
      persistSize(INSPECTOR_HEIGHT_KEY, clamped);
    } else {
      const clamped = clamp(DEFAULT_INSPECTOR_WIDTH, MIN_INSPECTOR_WIDTH, maxInspectorWidth);
      setInspectorWidth(clamped);
      persistSize(INSPECTOR_WIDTH_KEY, clamped);
    }
  }, [isStacked, maxInspectorHeight, maxInspectorWidth]);

  useEffect(() => {
    if (autoFixRecord && autoFixRecord.timestamp !== lastSeenFixTsRef.current) {
      lastSeenFixTsRef.current = autoFixRecord.timestamp;
      setInspectorOpen(true);
      setInspectorTab('diff');
    } else if (!autoFixRecord) {
      lastSeenFixTsRef.current = null;
      if (inspectorTab === 'diff') setInspectorTab('claims');
    }
  }, [autoFixRecord, inspectorTab]);

  const diffByClaimId = useMemo(() => {
    const map = new Map<string, ReturnType<typeof computeAllClaimDiffs>[number]>();
    if (!autoFixRecord) return map;
    for (const d of computeAllClaimDiffs(autoFixRecord.originalClaims, autoFixRecord.repairedClaims)) {
      map.set(d.claimId, d);
    }
    return map;
  }, [autoFixRecord]);

  const fixedCount = useMemo(() => {
    let n = 0;
    for (const d of diffByClaimId.values()) {
      if (d.changed) n += 1;
    }
    return n;
  }, [diffByClaimId]);

  const handleOpenDiffModal = (focusClaimId?: string) => {
    setDiffModalFocusClaimId(focusClaimId ?? null);
    setDiffModalOpen(true);
  };

  const handleCopyPatchedBar = async () => {
    if (!autoFixRecord) return;
    try {
      await navigator.clipboard.writeText(
        formatRepairedPrMarkdown(activePr.prNumber, activePr.title, autoFixRecord),
      );
      setBarCopied(true);
      window.setTimeout(() => setBarCopied(false), 1800);
    } catch {
      // Ignore clipboard failure
    }
  };

  const counterexampleByClaim = useMemo(() => {
    const map = new Map<string, Counterexample>();
    for (const ce of counterexamples) map.set(ce.claim_id, ce);
    return map;
  }, [counterexamples]);

  const statusBadge = useMemo(() => {
    if (isBusy && !isStreaming) {
      return (
        <span className="inline-flex shrink-0 items-center gap-1 font-mono text-[11px] text-[var(--vs-muted)]">
          <Loader2 className="h-3 w-3 animate-spin" />
          Checking…
        </span>
      );
    }
    const vCount = currentViolations;
    const lat = verifyLatencyMs !== null ? ` · ${verifyLatencyMs.toFixed(1)}ms` : '';
    if (vCount === null) {
      return (
        <span className="shrink-0 font-mono text-[11px] text-[var(--vs-subtle)]">Pending</span>
      );
    }
    if (vCount > 0) {
      return (
        <span className="shrink-0 rounded bg-rose-500/10 px-1.5 py-0.5 font-mono text-[11px] font-medium tabular-nums text-rose-700 dark:bg-rose-500/15 dark:text-rose-300">
          {vCount} {vCount === 1 ? 'Risk' : 'Risks'}
          {lat}
        </span>
      );
    }
    return (
      <span className="shrink-0 rounded bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[11px] font-medium tabular-nums text-emerald-800 dark:bg-emerald-500/15 dark:text-emerald-300">
        Verified{lat}
      </span>
    );
  }, [currentViolations, isBusy, isStreaming, verifyLatencyMs]);

  const handleAddClaim = () => {
    const nextNum = claims.length + 1;
    const newClaim: Claim = {
      claim_id: `C${nextNum}`,
      claim_type: 'ENDPOINT',
      text: 'Describe the PR assertion to verify against code.',
      target: '',
      attributes: {},
    };
    onClaimsChange([...claims, newClaim]);
    setJsonMode(false);
  };

  const handleRemoveClaim = (claimId: string) => {
    onClaimsChange(claims.filter((c) => c.claim_id !== claimId));
  };

  const handleUpdateClaimField = <K extends keyof Claim>(
    claimId: string,
    field: K,
    value: Claim[K],
  ) => {
    onClaimsChange(
      claims.map((c) => (c.claim_id === claimId ? { ...c, [field]: value } : c)),
    );
  };

  const handleInspectorTabKeyDown = (e: React.KeyboardEvent, idx: number) => {
    const tabs: InspectorTab[] = ['summary', 'claims', 'graph', 'diff'];
    let nextIdx = idx;
    if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabs.length;
    else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabs.length) % tabs.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = tabs.length - 1;
    else return;
    e.preventDefault();
    setInspectorTab(tabs[nextIdx]);
    const buttons = inspectorTabListRef.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]');
    buttons?.[nextIdx]?.focus();
  };

  const hasInjectionAlert = Boolean(
    (riskOverview?.prompt_injection_alerts?.length ?? 0) > 0 ||
      riskOverview?.prompt_injection_blocked,
  );
  const summaryOpen = inspectorOpen && inspectorTab === 'summary';
  const handleToggleSummary = () => {
    if (summaryOpen) {
      setInspectorTab('claims');
    } else {
      setInspectorOpen(true);
      setInspectorTab('summary');
    }
  };
  const handleOpenSecuritySummary = () => {
    setInspectorOpen(true);
    setInspectorTab('summary');
  };

  return (
    <div className="flex h-[calc(100dvh-48px)] min-h-0 flex-col overflow-hidden bg-[var(--vs-canvas)]">
      {/* Responsive PR Strip */}
      <div className="flex min-h-[42px] shrink-0 flex-wrap items-center justify-between gap-x-3 gap-y-1.5 border-b border-[var(--vs-border)] bg-[var(--vs-surface)] px-4 py-1.5">
        <div className="flex min-w-0 flex-1 items-center gap-2.5">
          <select
            aria-label="Select pull request"
            value={activePrId}
            onChange={(e) => onSelectPr(e.target.value)}
            className="h-7 min-w-0 flex-1 max-w-[360px] truncate rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2 text-[12.5px] font-medium text-[var(--vs-ink)] focus:border-[var(--vs-border-strong)] focus:outline-none"
          >
            {prs.map((pr) => (
              <option key={pr.id} value={pr.id} className="bg-[var(--vs-surface)] text-[var(--vs-ink)]">
                {pr.prNumber} · {pr.title}
              </option>
            ))}
          </select>

          <span className="hidden truncate font-mono text-[11.5px] text-[var(--vs-subtle)] md:inline">
            {activePr.branch}
          </span>

          {statusBadge}
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          {isStreaming ? (
            <button
              type="button"
              onClick={onAbortStream}
              className="inline-flex h-7 items-center gap-1.5 rounded-md border border-rose-500/40 bg-rose-500/10 px-2.5 text-[12px] font-medium text-rose-700 transition-colors hover:bg-rose-500/20 dark:text-rose-300"
            >
              <Square className="h-3 w-3 fill-current" />
              <span>Stop</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onStreamCEGIS}
              disabled={isBusy || Boolean(claimsJsonError)}
              className="inline-flex h-7 items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-2.5 text-[12px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90 disabled:opacity-40"
              title="Run CEGIS Auto-Fix loop (Ctrl/Cmd+Shift+Enter)"
            >
              {isBusy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Wand2 className="h-3.5 w-3.5" />
              )}
              <span>Auto-Fix</span>
            </button>
          )}

          <button
            type="button"
            onClick={onRunVerify}
            disabled={isBusy || Boolean(claimsJsonError)}
            className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-[var(--vs-border)] text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)] disabled:opacity-40"
            title="Re-check claims (Ctrl/Cmd+Enter)"
            aria-label="Re-check claims"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isBusy && !isStreaming ? 'animate-spin' : ''}`} />
          </button>

          <button
            type="button"
            onClick={handleToggleOrientation}
            className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-[var(--vs-border)] text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
            aria-label="Toggle split orientation (side-by-side / stacked)"
            title={isStacked ? 'Switch to side-by-side split' : 'Switch to top/bottom split'}
          >
            {isStacked ? (
              <Columns2 className="h-3.5 w-3.5" />
            ) : (
              <Rows2 className="h-3.5 w-3.5" />
            )}
          </button>

          <button
            type="button"
            onClick={() => setInspectorOpen((prev) => !prev)}
            className="inline-flex h-7 items-center gap-1 rounded-md border border-[var(--vs-border)] px-2 text-[12px] text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
            aria-expanded={inspectorOpen}
            title={inspectorOpen ? 'Collapse inspector' : 'Show inspector'}
          >
            {inspectorOpen ? (
              <PanelRightClose className="h-3.5 w-3.5" />
            ) : (
              <PanelRightOpen className="h-3.5 w-3.5" />
            )}
            <span className="hidden sm:inline">Inspector</span>
          </button>
        </div>
      </div>

      {/* Non-expanding 36px AI Risk Verdict Strip */}
      <AiRiskOverview
        mode="strip"
        overview={riskOverview}
        loading={riskOverviewLoading}
        error={riskOverviewError}
        activeModelName={activeModelName}
        onRegenerate={onRegenerateOverview}
        onJumpToLocation={onJumpToLocation}
        summaryOpen={summaryOpen}
        onToggleSummary={handleToggleSummary}
        onOpenSecurity={handleOpenSecuritySummary}
      />

      {/* Compact Auto-Fix Result Status Bar */}
      {autoFixRecord && (
        <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-emerald-500/25 bg-emerald-50/75 px-4 py-1.5 text-[12px] text-emerald-950 dark:bg-emerald-950/25 dark:text-emerald-100">
          <div className="flex min-w-0 items-center gap-2">
            <span className="h-2 w-2 shrink-0 rounded-full bg-emerald-500" />
            <span className="truncate font-medium">
              Auto-Fix resolved{' '}
              <span className="font-mono tabular-nums">
                {Math.max(
                  0,
                  autoFixRecord.cegisResult.initial_violations -
                    autoFixRecord.cegisResult.final_violations,
                )}
              </span>{' '}
              {Math.max(
                0,
                autoFixRecord.cegisResult.initial_violations -
                  autoFixRecord.cegisResult.final_violations,
              ) === 1
                ? 'fault'
                : 'faults'}{' '}
              in{' '}
              <span className="font-mono tabular-nums">
                {autoFixRecord.cegisResult.rounds_used}
              </span>{' '}
              {autoFixRecord.cegisResult.rounds_used === 1 ? 'round' : 'rounds'}
            </span>
            <span className="hidden font-mono text-[11px] opacity-80 sm:inline">
              · {autoFixRecord.cegisResult.collateral_regressions} collateral regressions
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              onClick={() => handleOpenDiffModal()}
              className="inline-flex h-6 items-center gap-1 rounded border border-emerald-600/30 bg-[var(--vs-surface)] px-2 text-[11px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
            >
              <Columns2 className="h-3 w-3" />
              <span>Compare Diff</span>
            </button>
            <button
              type="button"
              onClick={() => void handleCopyPatchedBar()}
              className="inline-flex h-6 items-center gap-1 rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 text-[11px] text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
            >
              {barCopied ? (
                <>
                  <Check className="h-3 w-3 text-emerald-600 dark:text-emerald-400" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3 text-[var(--vs-muted)]" />
                  <span className="hidden sm:inline">Copy Patched PR</span>
                  <span className="sm:hidden">Copy</span>
                </>
              )}
            </button>
            <button
              type="button"
              onClick={onRevertAutoFix}
              className="inline-flex h-6 items-center gap-1 rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2 text-[11px] text-[var(--vs-muted)] transition-colors hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-700 dark:hover:text-rose-300"
            >
              <RotateCcw className="h-3 w-3" />
              <span>Revert</span>
            </button>
          </div>
        </div>
      )}

      {/* Adjustable 2-Pane Split */}
      <div
        ref={splitContainerRef}
        className={`flex min-h-0 flex-1 overflow-hidden ${isStacked ? 'flex-col' : 'flex-row'}`}
      >
        {/* Primary Code Canvas */}
        <div className="flex min-h-0 min-w-0 flex-1">
          <CodeCanvas
            bundle={bundle}
            counterexamples={counterexamples}
            jumpTarget={jumpTarget}
            onBundleChange={onBundleChange}
            onQuickFix={onStreamCEGIS}
            isFixing={isBusy}
          />
        </div>

        {/* Draggable & Keyboard-Accessible Resizable Splitter */}
        {inspectorOpen && (
          <div
            role="separator"
            tabIndex={0}
            aria-orientation={isStacked ? 'horizontal' : 'vertical'}
            aria-label={isStacked ? 'Resize inspector height' : 'Resize inspector width'}
            aria-valuemin={isStacked ? MIN_INSPECTOR_HEIGHT : MIN_INSPECTOR_WIDTH}
            aria-valuemax={isStacked ? maxInspectorHeight : maxInspectorWidth}
            aria-valuenow={isStacked ? effectiveHeight : effectiveWidth}
            title={
              isStacked
                ? 'Drag or use Up/Down arrows to resize (double-click or Enter to reset)'
                : 'Drag or use Left/Right arrows to resize (double-click or Enter to reset)'
            }
            onPointerDown={handleSeparatorPointerDown}
            onPointerMove={handleSeparatorPointerMove}
            onPointerUp={handleSeparatorPointerEnd}
            onPointerCancel={handleSeparatorPointerEnd}
            onKeyDown={handleSeparatorKeyDown}
            onDoubleClick={handleSeparatorDoubleClick}
            className={`group relative flex shrink-0 touch-none select-none items-center justify-center bg-[var(--vs-canvas)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[var(--vs-accent)] ${
              isStacked
                ? 'h-2 w-full cursor-row-resize border-t border-[var(--vs-border)]'
                : 'h-full w-2 cursor-col-resize border-l border-[var(--vs-border)]'
            }`}
          >
            <span
              aria-hidden="true"
              className={`rounded-full transition-colors ${
                isStacked ? 'h-[3px] w-10' : 'h-10 w-[3px]'
              } ${
                isDraggingSplitter
                  ? 'bg-[var(--vs-accent)]'
                  : 'bg-[var(--vs-border-strong)] opacity-60 group-hover:bg-[var(--vs-accent)] group-hover:opacity-100 group-focus-visible:bg-[var(--vs-accent)] group-focus-visible:opacity-100'
              }`}
            />
          </div>
        )}

        {/* Collapsible Inspector Rail */}
        {inspectorOpen && (
          <aside
            aria-label="Review inspector"
            style={
              isStacked
                ? { height: `${effectiveHeight}px` }
                : { width: `${effectiveWidth}px` }
            }
            className={`flex shrink-0 flex-col bg-[var(--vs-surface)] ${
              isStacked ? 'min-h-0 w-full border-t border-[var(--vs-border)]' : 'min-w-0 border-l border-[var(--vs-border)]'
            }`}
          >
            {/* 4-Tab Hairline Underline Switcher */}
            <div className="thin-scroll flex h-[38px] shrink-0 items-center justify-between overflow-x-auto border-b border-[var(--vs-border)] px-3.5">
              <div
                ref={inspectorTabListRef}
                role="tablist"
                aria-label="Inspector sections"
                className="vs-tablist h-full shrink-0 gap-4"
              >
                <button
                  type="button"
                  role="tab"
                  id="inspector-tab-summary"
                  aria-selected={inspectorTab === 'summary'}
                  tabIndex={inspectorTab === 'summary' ? 0 : -1}
                  onClick={() => setInspectorTab('summary')}
                  onKeyDown={(e) => handleInspectorTabKeyDown(e, 0)}
                  className="vs-tab h-full px-0.5 text-[12px]"
                >
                  <span>Summary</span>
                  {hasInjectionAlert ? (
                    <span
                      className="h-1.5 w-1.5 rounded-full bg-amber-500"
                      title="OWASP LLM01 alert detected"
                    />
                  ) : riskOverview?.verdict === 'BLOCK_MERGE' ? (
                    <span
                      className="h-1.5 w-1.5 rounded-full bg-rose-500"
                      title="Merge blocked"
                    />
                  ) : riskOverview?.verdict === 'SAFE_TO_MERGE' ? (
                    <span
                      className="h-1.5 w-1.5 rounded-full bg-emerald-500"
                      title="Safe to merge"
                    />
                  ) : null}
                </button>
                <button
                  type="button"
                  role="tab"
                  id="inspector-tab-claims"
                  aria-selected={inspectorTab === 'claims'}
                  tabIndex={inspectorTab === 'claims' ? 0 : -1}
                  onClick={() => setInspectorTab('claims')}
                  onKeyDown={(e) => handleInspectorTabKeyDown(e, 1)}
                  className="vs-tab h-full px-0.5 text-[12px]"
                >
                  <span>Claims</span>
                  <span className="font-mono text-[10.5px] tabular-nums text-[var(--vs-subtle)]">
                    {claims.length}
                  </span>
                </button>
                <button
                  type="button"
                  role="tab"
                  id="inspector-tab-graph"
                  aria-selected={inspectorTab === 'graph'}
                  tabIndex={inspectorTab === 'graph' ? 0 : -1}
                  onClick={() => setInspectorTab('graph')}
                  onKeyDown={(e) => handleInspectorTabKeyDown(e, 2)}
                  className="vs-tab h-full px-0.5 text-[12px]"
                >
                  <span>Graph</span>
                  {streamLog.length > 0 && (
                    <span className="rounded bg-[var(--vs-hover)] px-1 font-mono text-[10px] tabular-nums text-[var(--vs-muted)]">
                      {streamLog.length}
                    </span>
                  )}
                </button>
                <button
                  type="button"
                  role="tab"
                  id="inspector-tab-diff"
                  aria-selected={inspectorTab === 'diff'}
                  tabIndex={inspectorTab === 'diff' ? 0 : -1}
                  onClick={() => setInspectorTab('diff')}
                  onKeyDown={(e) => handleInspectorTabKeyDown(e, 3)}
                  className="vs-tab h-full px-0.5 text-[12px]"
                >
                  <span>Diff</span>
                  {autoFixRecord && (
                    <span className="rounded bg-emerald-500/15 px-1 font-mono text-[10px] font-medium tabular-nums text-emerald-800 dark:text-emerald-300">
                      {fixedCount}
                    </span>
                  )}
                </button>
              </div>
            </div>

            {/* Tab Panels (zero padding directly on [role="tabpanel"]) */}
            {inspectorTab === 'summary' ? (
              <div
                role="tabpanel"
                aria-labelledby="inspector-tab-summary"
                className="flex min-h-0 flex-1 flex-col"
              >
                <AiRiskOverview
                  mode="panel"
                  overview={riskOverview}
                  loading={riskOverviewLoading}
                  error={riskOverviewError}
                  activeModelName={activeModelName}
                  onRegenerate={onRegenerateOverview}
                  onJumpToLocation={onJumpToLocation}
                />
              </div>
            ) : inspectorTab === 'claims' ? (
              <div
                role="tabpanel"
                aria-labelledby="inspector-tab-claims"
                className="flex min-h-0 flex-1 flex-col"
              >
                <div className="flex min-h-0 flex-1 flex-col">
                  {/* Repair banner when CEGIS ran or is running */}
                  {(isStreaming || cegisResult) && (
                    <div
                      className={`shrink-0 border-b border-[var(--vs-border)] px-3.5 py-2 text-[12px] ${
                        cegisResult?.converged
                          ? 'bg-emerald-50/70 text-emerald-900 dark:bg-emerald-950/25 dark:text-emerald-200'
                          : 'bg-amber-50/70 text-amber-900 dark:bg-amber-950/25 dark:text-amber-200'
                      }`}
                    >
                      {isStreaming ? (
                        <div className="flex items-center gap-2">
                          <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
                          <span>
                            Repairing claims via CEGIS ({streamLog.length} events)…
                          </span>
                        </div>
                      ) : cegisResult ? (
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-medium">
                            {cegisResult.converged ? 'Converged' : 'Fail-closed'}:{' '}
                            <span className="font-mono tabular-nums">
                              {cegisResult.initial_violations} → {cegisResult.final_violations}
                            </span>
                          </span>
                          <span className="font-mono text-[11px] tabular-nums opacity-80">
                            {cegisResult.rounds_used}{' '}
                            {cegisResult.rounds_used === 1 ? 'round' : 'rounds'}
                            {cegisResult.collateral_regressions > 0
                              ? ` · ${cegisResult.collateral_regressions} reg`
                              : ''}
                          </span>
                        </div>
                      ) : null}
                    </div>
                  )}

                  {apiError && (
                    <div className="shrink-0 border-b border-rose-500/25 bg-rose-50/80 px-3.5 py-2 text-[11.5px] text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
                      {apiError}
                    </div>
                  )}

                  {/* Subtle sub-actions row */}
                  <div className="flex shrink-0 items-center justify-between border-b border-[var(--vs-border)] px-3.5 py-1.5 text-[11.5px]">
                    <span className="font-mono tabular-nums text-[var(--vs-subtle)]">
                      {initialViolations !== null && currentViolations !== null
                        ? `${claims.length - failingClaimIds.size}/${claims.length} passing`
                        : `${claims.length} assertions`}
                    </span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={handleAddClaim}
                        className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
                      >
                        <Plus className="h-3 w-3" />
                        <span>Add</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => setJsonMode((prev) => !prev)}
                        className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] transition-colors ${
                          jsonMode
                            ? 'bg-[var(--vs-hover)] font-medium text-[var(--vs-ink)]'
                            : 'text-[var(--vs-muted)] hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]'
                        }`}
                      >
                        <Code2 className="h-3 w-3" />
                        <span>JSON</span>
                      </button>
                    </div>
                  </div>

                  {/* Claims List or Raw JSON */}
                  {jsonMode ? (
                    <div className="flex min-h-0 flex-1 flex-col">
                      <textarea
                        value={claimsRawJson}
                        onChange={(e) => onClaimsRawChange(e.target.value)}
                        spellCheck={false}
                        aria-label="Edit claims JSON"
                        className="thin-scroll min-h-0 flex-1 resize-none border-0 bg-[var(--vs-canvas)] p-3 font-mono text-[11.5px] leading-relaxed text-[var(--vs-ink)] focus:outline-none"
                      />
                      {claimsJsonError && (
                        <div className="shrink-0 border-t border-rose-500/25 bg-rose-50 px-3 py-1.5 font-mono text-[11px] text-rose-700 dark:bg-rose-950/30 dark:text-rose-300">
                          {claimsJsonError}
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="thin-scroll min-h-0 flex-1 divide-y divide-[var(--vs-border)] overflow-y-auto">
                      {claims.length === 0 ? (
                        <div className="px-4 py-8 text-center text-[12px] text-[var(--vs-muted)]">
                          No claims configured. Click Add to create one.
                        </div>
                      ) : (
                        claims.map((claim) => {
                          const ce = counterexampleByClaim.get(claim.claim_id);
                          const isFail = failingClaimIds.has(claim.claim_id);
                          const isPass = verifiedClaimIds.has(claim.claim_id);
                          const wasRepaired = repairedClaimIds.has(claim.claim_id);
                          const dotCls = isFail
                            ? 'bg-rose-500'
                            : isPass
                              ? 'bg-emerald-500'
                              : 'bg-zinc-400';

                          return (
                            <div
                              key={claim.claim_id}
                              className="group px-3.5 py-2.5 transition-colors hover:bg-[var(--vs-hover)]/60"
                            >
                              <div className="flex items-center justify-between gap-2">
                                <div className="flex min-w-0 items-center gap-1.5">
                                  <span className={`h-2 w-2 shrink-0 rounded-full ${dotCls}`} />
                                  <span className="font-mono text-[11.5px] font-semibold text-[var(--vs-ink)]">
                                    {claim.claim_id}
                                  </span>
                                  <select
                                    value={claim.claim_type}
                                    aria-label={`Claim type for ${claim.claim_id}`}
                                    onChange={(e) =>
                                      handleUpdateClaimField(
                                        claim.claim_id,
                                        'claim_type',
                                        e.target.value as ClaimType,
                                      )
                                    }
                                    className="rounded border border-transparent bg-transparent px-1 py-0.5 font-mono text-[10px] text-[var(--vs-subtle)] hover:border-[var(--vs-border)] focus:border-[var(--vs-border-strong)] focus:outline-none"
                                  >
                                    {ALL_CLAIM_TYPES.map((t) => (
                                      <option
                                        key={t}
                                        value={t}
                                        className="bg-[var(--vs-surface)] text-[var(--vs-ink)]"
                                      >
                                        {t}
                                      </option>
                                    ))}
                                  </select>
                                  {wasRepaired && (
                                    <span className="rounded bg-amber-500/15 px-1 font-mono text-[9.5px] font-medium text-amber-800 dark:text-amber-300">
                                      repaired
                                    </span>
                                  )}
                                </div>

                                <button
                                  type="button"
                                  onClick={() => handleRemoveClaim(claim.claim_id)}
                                  className="inline-flex h-5 w-5 items-center justify-center rounded text-[var(--vs-subtle)] opacity-0 transition-opacity hover:bg-rose-500/10 hover:text-rose-600 group-hover:opacity-100 focus:opacity-100"
                                  aria-label={`Remove ${claim.claim_id}`}
                                >
                                  <Trash2 className="h-3 w-3" />
                                </button>
                              </div>

                              <textarea
                                value={claim.text}
                                rows={2}
                                aria-label={`Claim text for ${claim.claim_id}`}
                                onChange={(e) =>
                                  handleUpdateClaimField(claim.claim_id, 'text', e.target.value)
                                }
                                className="mt-1 w-full resize-none rounded border border-transparent bg-transparent px-0 py-0.5 text-[12px] leading-[1.45] text-[var(--vs-ink)] focus:border-[var(--vs-border-strong)] focus:bg-[var(--vs-canvas)] focus:px-1.5 focus:outline-none"
                              />

                              {ce && (
                                <div className="mt-1 flex items-center justify-between gap-2">
                                  <span className="truncate font-mono text-[10.5px] text-rose-700 dark:text-rose-400">
                                    {ce.violation_type}
                                  </span>
                                  {ce.file_path && ce.line_start > 0 && (
                                    <button
                                      type="button"
                                      onClick={() =>
                                        onJumpToLocation(ce.file_path, ce.line_start)
                                      }
                                      className="inline-flex shrink-0 items-center gap-0.5 rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]"
                                    >
                                      <span>
                                        {ce.file_path}:{ce.line_start}
                                      </span>
                                      <ArrowUpRight className="h-2.5 w-2.5" />
                                    </button>
                                  )}
                                </div>
                              )}

                              {(() => {
                                const claimDiff = diffByClaimId.get(claim.claim_id);
                                if (!claimDiff?.changed || !autoFixRecord) return null;
                                const roundNum = findFixedRound(claim.claim_id, autoFixRecord);
                                return (
                                  <div className="mt-1.5 space-y-1 rounded border border-emerald-500/25 bg-emerald-500/5 px-2 py-1.5">
                                    <div className="flex items-center justify-between gap-2">
                                      <span className="font-mono text-[10px] font-medium text-emerald-800 dark:text-emerald-300">
                                        {roundNum !== null ? `Fixed in R${roundNum}` : 'Fixed by Auto-Fix'}
                                      </span>
                                      <button
                                        type="button"
                                        onClick={() => handleOpenDiffModal(claim.claim_id)}
                                        className="font-mono text-[10px] font-medium text-emerald-800 underline-offset-2 hover:underline dark:text-emerald-300"
                                      >
                                        View diff
                                      </button>
                                    </div>
                                    {claimDiff.before && (
                                      <div className="truncate font-mono text-[10px] text-rose-700/90 line-through dark:text-rose-300/90">
                                        - {claimDiff.before.text}
                                      </div>
                                    )}
                                    {claimDiff.after && (
                                      <div className="truncate font-mono text-[10px] text-emerald-900 dark:text-emerald-200">
                                        + {claimDiff.after.text}
                                      </div>
                                    )}
                                  </div>
                                );
                              })()}
                            </div>
                          );
                        })
                      )}
                    </div>
                  )}
                </div>
              </div>
            ) : inspectorTab === 'graph' ? (
              <div
                role="tabpanel"
                aria-labelledby="inspector-tab-graph"
                className="flex min-h-0 flex-1 flex-col"
              >
                <VisualGraphPanel
                  theme={theme}
                  claims={claims}
                  counterexamples={counterexamples}
                  slicedContext={slicedContext}
                  riskOverview={riskOverview}
                  onJumpToLocation={onJumpToLocation}
                />
              </div>
            ) : (
              <div
                role="tabpanel"
                aria-labelledby="inspector-tab-diff"
                className="flex min-h-0 flex-1 flex-col"
              >
                <FixDiffPanel
                  record={autoFixRecord}
                  prNumber={activePr.prNumber}
                  prTitle={activePr.title}
                  onOpenModal={handleOpenDiffModal}
                  onRevert={onRevertAutoFix}
                  onJumpToLocation={onJumpToLocation}
                />
              </div>
            )}
          </aside>
        )}
      </div>

      <FixDiffModal
        open={diffModalOpen}
        onClose={() => setDiffModalOpen(false)}
        record={autoFixRecord}
        prNumber={activePr.prNumber}
        prTitle={activePr.title}
        focusClaimId={diffModalFocusClaimId}
        onRevert={onRevertAutoFix}
        onJumpToLocation={onJumpToLocation}
      />
    </div>
  );
}
