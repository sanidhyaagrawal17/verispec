import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { getAuthMe, getRuntimeInfo, postLogout, postRiskOverview, postUnloadGpu, postVerify, setCsrfToken, streamCEGIS } from './api';
import { AccountView } from './components/AccountView';
import { AdminView } from './components/AdminView';
import { AuthModal } from './components/AuthModal';
import { CommandPalette } from './components/CommandPalette';
import { GuideModal } from './components/GuideModal';
import { InsightsView } from './components/InsightsView';
import { NewPrCheckModal, type IntakeTab } from './components/NewPrCheckModal';
import { PullRequestsView } from './components/PullRequestsView';
import { ReviewWorkspace } from './components/ReviewWorkspace';
import { RuntimeModal } from './components/RuntimeModal';
import { TopNav } from './components/TopNav';
import { DEMO_PRESETS } from './presets';
import type {
  ActiveRoute,
  ArtifactBundle,
  AuthUser,
  AutoFixRecord,
  CEGISResult,
  Claim,
  Counterexample,
  InsightsTab,
  JumpTarget,
  PullRequestItem,
  RiskOverviewResponse,
  RuntimeInfo,
  SlicedContext,
  StreamEventEntry,
  ThemeMode,
} from './types';

function cloneBundle(bundle: ArtifactBundle): ArtifactBundle {
  return {
    ...bundle,
    python_files: { ...bundle.python_files },
  };
}

const PRESET_META: Record<
  string,
  { prNumber: string; title: string; branch: string; updatedAt: string }
> = {
  'guided-starter-refund-lie': {
    prNumber: '#418',
    title: 'Expose self-serve refund endpoint',
    branch: 'feat/guest-refunds',
    updatedAt: '12m ago',
  },
  'billing-pr-drift': {
    prNumber: '#412',
    title: 'Update billing invoice & index docs',
    branch: 'feat/billing-index-sync',
    updatedAt: '1h ago',
  },
  'ledger-clean-control': {
    prNumber: '#204',
    title: 'Append immutable ledger entries',
    branch: 'chore/ledger-idempotency',
    updatedAt: '3h ago',
  },
};

function buildInitialPrs(): PullRequestItem[] {
  return DEMO_PRESETS.map((preset, idx) => {
    const meta = PRESET_META[preset.id] ?? {
      prNumber: `#${400 + idx}`,
      title: preset.label,
      branch: 'main',
      updatedAt: 'Today',
    };
    return {
      id: preset.id,
      prNumber: meta.prNumber,
      title: meta.title,
      branch: meta.branch,
      repoId: preset.bundle.repo_id,
      description: preset.description,
      source: 'preset',
      status: preset.expectedViolations > 0 ? 'violations' : 'verified',
      expectedViolations: preset.expectedViolations,
      lastViolationCount: null,
      lastVerifyLatencyMs: null,
      bundle: cloneBundle(preset.bundle),
      claims: structuredClone(preset.claims),
      updatedAt: meta.updatedAt,
    };
  });
}

const APP_BASE = (import.meta.env.BASE_URL || '/').replace(/\/+$/, '');

function stripAppBase(pathname: string): string {
  if (APP_BASE && (pathname === APP_BASE || pathname.startsWith(`${APP_BASE}/`))) {
    return pathname.slice(APP_BASE.length) || '/';
  }
  return pathname || '/';
}

function withAppBase(routePath: string): string {
  const normalized = routePath.startsWith('/') ? routePath : `/${routePath}`;
  return APP_BASE ? `${APP_BASE}${normalized}` : normalized;
}

function readLocationState(): { route: ActiveRoute; insightsTab: InsightsTab } {
  const path = stripAppBase(window.location.pathname);
  if (path.startsWith('/account')) return { route: '/account', insightsTab: 'benchmarks' };
  if (path.startsWith('/admin')) return { route: '/admin', insightsTab: 'benchmarks' };
  if (path.startsWith('/prs')) return { route: '/prs', insightsTab: 'benchmarks' };
  if (path.startsWith('/rules')) return { route: '/insights', insightsTab: 'rules' };
  if (path.startsWith('/audit')) return { route: '/insights', insightsTab: 'audit' };
  if (path.startsWith('/integrations') || path.startsWith('/cicd')) {
    return { route: '/insights', insightsTab: 'cicd' };
  }
  if (path.startsWith('/benchmarks') || path.startsWith('/insights')) {
    return { route: '/insights', insightsTab: 'benchmarks' };
  }
  return { route: '/review', insightsTab: 'benchmarks' };
}

function readInitialTheme(): ThemeMode {
  try {
    const stored = window.localStorage.getItem('verispec-theme');
    if (stored === 'dark' || stored === 'light') return stored;
  } catch {
    // Ignore storage access errors
  }
  return 'light';
}

function formatClock(): string {
  return new Date().toTimeString().slice(0, 8);
}

export default function App() {
  const initialLoc = useMemo(() => readLocationState(), []);
  const [theme, setTheme] = useState<ThemeMode>(() => readInitialTheme());
  const [activeRoute, setActiveRoute] = useState<ActiveRoute>(initialLoc.route);
  const [insightsTab, setInsightsTab] = useState<InsightsTab>(initialLoc.insightsTab);

  // Pull request queue state
  const [prs, setPrs] = useState<PullRequestItem[]>(() => buildInitialPrs());
  const [activePrId, setActivePrId] = useState<string>(() => DEMO_PRESETS[0].id);
  const [verifyingPrId, setVerifyingPrId] = useState<string | null>(null);

  const activePr = useMemo(
    () => prs.find((p) => p.id === activePrId) ?? prs[0],
    [activePrId, prs],
  );

  // Active editor state (synced back to active PR)
  const [bundle, setBundle] = useState<ArtifactBundle>(() => cloneBundle(DEMO_PRESETS[0].bundle));
  const [claims, setClaims] = useState<Claim[]>(() => structuredClone(DEMO_PRESETS[0].claims));
  const [claimsRawJson, setClaimsRawJson] = useState<string>(() =>
    JSON.stringify(DEMO_PRESETS[0].claims, null, 2),
  );
  const [claimsJsonError, setClaimsJsonError] = useState<string | null>(null);

  // Auth & IAM state (v5)
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [authOpen, setAuthOpen] = useState(false);
  const [authMode, setAuthMode] = useState<'signin' | 'signup'>('signin');
  const [githubFlash, setGithubFlash] = useState<string | null>(null);

  // Modals
  const [cmdOpen, setCmdOpen] = useState(false);
  const [guideOpen, setGuideOpen] = useState(false);
  const [newPrOpen, setNewPrOpen] = useState(false);
  const [newPrInitialTab, setNewPrInitialTab] = useState<IntakeTab>('github');
  const [preselectedRepo, setPreselectedRepo] = useState<string | null>(null);
  const [runtimeModalOpen, setRuntimeModalOpen] = useState(false);

  // Jump-to-line navigation state
  const [jumpTarget, setJumpTarget] = useState<JumpTarget | null>(null);
  const jumpNonceRef = useRef(0);

  // Runtime & settings state
  const [runtime, setRuntime] = useState<RuntimeInfo | null>(null);
  const [runtimeError, setRuntimeError] = useState<string | null>(null);
  const [loadingRuntime, setLoadingRuntime] = useState<boolean>(true);

  const [useMockLlm, setUseMockLlm] = useState<boolean>(false);
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [maxRounds, setMaxRounds] = useState<number>(3);
  const maxHops = 2;

  // Execution state
  const [mode, setMode] = useState<'idle' | 'verify' | 'cegis'>('idle');
  const [isBusy, setIsBusy] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);

  const [slicedContext, setSlicedContext] = useState<SlicedContext | null>(null);
  const [verifyLatencyMs, setVerifyLatencyMs] = useState<number | null>(null);
  const [initialViolations, setInitialViolations] = useState<number | null>(null);
  const [currentViolations, setCurrentViolations] = useState<number | null>(null);
  const [counterexamples, setCounterexamples] = useState<Counterexample[]>([]);
  const [repairedClaimIds, setRepairedClaimIds] = useState<Set<string>>(new Set());
  const [cegisResult, setCegisResult] = useState<CEGISResult | null>(null);
  const [streamLog, setStreamLog] = useState<StreamEventEntry[]>([]);
  const [fixHistoryByPr, setFixHistoryByPr] = useState<Record<string, AutoFixRecord>>({});

  // Live AI Risk Overview state
  const [riskOverview, setRiskOverview] = useState<RiskOverviewResponse | null>(null);
  const [riskOverviewLoading, setRiskOverviewLoading] = useState(false);
  const [riskOverviewError, setRiskOverviewError] = useState<string | null>(null);

  const eventSeqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const overviewAbortRef = useRef<AbortController | null>(null);
  const initializedRuntimeModeRef = useRef(false);

  // Sync theme class + data-theme attribute on <html>
  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
    document.documentElement.setAttribute('data-theme', theme);
    try {
      window.localStorage.setItem('verispec-theme', theme);
    } catch {
      // Ignore storage access errors
    }
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === 'light' ? 'dark' : 'light'));
  }, []);

  const navigate = useCallback((route: ActiveRoute, nextInsightsTab?: InsightsTab) => {
    setActiveRoute(route);
    if (nextInsightsTab) {
      setInsightsTab(nextInsightsTab);
    }
    const targetPath =
      route === '/insights'
        ? nextInsightsTab && nextInsightsTab !== 'benchmarks'
          ? `/insights/${nextInsightsTab}`
          : '/insights'
        : route;
    const browserPath = withAppBase(targetPath);
    if (window.location.pathname !== browserPath) {
      window.history.pushState({ route, insightsTab: nextInsightsTab }, '', browserPath);
    }
  }, []);

  useEffect(() => {
    const onPopState = () => {
      const state = readLocationState();
      setActiveRoute(state.route);
      setInsightsTab(state.insightsTab);
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const refreshRuntime = useCallback(async () => {
    setLoadingRuntime(true);
    try {
      const info = await getRuntimeInfo();
      setRuntime(info);
      setRuntimeError(null);
      if (!initializedRuntimeModeRef.current) {
        initializedRuntimeModeRef.current = true;
        const isMock = info.llm_mode === 'mock' && !info.ollama_available;
        setUseMockLlm(isMock);
        if (info.llm_model && info.llm_model !== 'deterministic-mock') {
          setSelectedModel(info.llm_model);
        } else if (info.available_models.length > 0) {
          setSelectedModel(info.available_models[0]);
        }
      }
    } catch (err) {
      setRuntime(null);
      setRuntimeError(err instanceof Error ? err.message : 'offline');
    } finally {
      setLoadingRuntime(false);
    }
  }, []);

  useEffect(() => {
    void refreshRuntime();
    void (async () => {
      try {
        const me = await getAuthMe();
        setAuthUser(me.authenticated ? me.user : null);
      } catch {
        setAuthUser(null);
      }
      const params = new URLSearchParams(window.location.search);
      if (params.get('github') === 'connected') {
        setGithubFlash('GitHub account connected and token encrypted in your vault.');
        params.delete('github');
        const cleanQuery = params.toString();
        window.history.replaceState({}, '', `${withAppBase('/account')}${cleanQuery ? `?${cleanQuery}` : ''}`);
        setActiveRoute('/account');
      }
    })();
    return () => {
      abortRef.current?.abort();
      overviewAbortRef.current?.abort();
    };
  }, [refreshRuntime]);

  const resetResults = useCallback(() => {
    setApiError(null);
    setSlicedContext(null);
    setVerifyLatencyMs(null);
    setInitialViolations(null);
    setCurrentViolations(null);
    setCounterexamples([]);
    setRepairedClaimIds(new Set());
    setCegisResult(null);
    setStreamLog([]);
    setJumpTarget(null);
  }, []);

  const handleJumpToLocation = useCallback((filePath: string, line: number) => {
    jumpNonceRef.current += 1;
    setJumpTarget({ filePath, line, nonce: jumpNonceRef.current });
  }, []);

  const handleJumpToCodeFromInsights = useCallback(
    (filePath: string, line: number) => {
      navigate('/review');
      handleJumpToLocation(filePath, line);
    },
    [handleJumpToLocation, navigate],
  );

  const handleOpenNewPr = useCallback((tab: IntakeTab = 'github', repoSlug?: string) => {
    setNewPrInitialTab(tab);
    setPreselectedRepo(repoSlug ?? null);
    setNewPrOpen(true);
  }, []);

  const handleOpenAuth = useCallback((mode: 'signin' | 'signup' = 'signin') => {
    setAuthMode(mode);
    setAuthOpen(true);
  }, []);

  const handleSignOut = useCallback(async () => {
    try {
      await postLogout();
    } catch {
      // Clear local state even if network fails
    }
    setCsrfToken(null);
    setAuthUser(null);
    if (activeRoute === '/admin') {
      navigate('/review');
    }
  }, [activeRoute, navigate]);

  const fetchRiskOverview = useCallback(
    async (targetBundle: ArtifactBundle, targetClaims: Claim[]) => {
      overviewAbortRef.current?.abort();
      const controller = new AbortController();
      overviewAbortRef.current = controller;

      setRiskOverviewLoading(true);
      setRiskOverviewError(null);
      try {
        const res = await postRiskOverview(
          {
            bundle: targetBundle,
            claims: targetClaims,
            model: !useMockLlm && selectedModel ? selectedModel : undefined,
            use_mock: useMockLlm,
          },
          controller.signal,
        );
        if (!controller.signal.aborted) {
          setRiskOverview(res);
        }
      } catch (err) {
        if ((err as Error).name !== 'AbortError' && !controller.signal.aborted) {
          setRiskOverviewError(err instanceof Error ? err.message : 'Failed to load overview');
        }
      } finally {
        if (!controller.signal.aborted) {
          setRiskOverviewLoading(false);
        }
      }
    },
    [selectedModel, useMockLlm],
  );

  const handleBundleChange = useCallback(
    (next: ArtifactBundle) => {
      setBundle(next);
      setPrs((prev) =>
        prev.map((p) =>
          p.id === activePrId ? { ...p, bundle: cloneBundle(next), repoId: next.repo_id } : p,
        ),
      );
    },
    [activePrId],
  );

  const handleClaimsChange = useCallback(
    (next: Claim[]) => {
      setClaims(next);
      setClaimsRawJson(JSON.stringify(next, null, 2));
      setClaimsJsonError(null);
      setPrs((prev) =>
        prev.map((p) => (p.id === activePrId ? { ...p, claims: structuredClone(next) } : p)),
      );
    },
    [activePrId],
  );

  const handleClaimsRawChange = useCallback(
    (raw: string) => {
      setClaimsRawJson(raw);
      try {
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed)) {
          setClaimsJsonError('Claims payload must be a JSON array.');
          return;
        }
        const nextClaims = parsed as Claim[];
        setClaims(nextClaims);
        setClaimsJsonError(null);
        setPrs((prev) =>
          prev.map((p) =>
            p.id === activePrId ? { ...p, claims: structuredClone(nextClaims) } : p,
          ),
        );
      } catch (err) {
        setClaimsJsonError(err instanceof Error ? err.message : 'Syntax error');
      }
    },
    [activePrId],
  );

  const runVerifyFor = useCallback(
    async (
      targetPrId: string,
      targetBundle: ArtifactBundle,
      targetClaims: Claim[],
      autoJumpFirstViolation = true,
    ) => {
      abortRef.current?.abort();
      setApiError(null);
      setMode('verify');
      setIsBusy(true);
      try {
        const res = await postVerify({
          bundle: targetBundle,
          claims: targetClaims,
          max_hops: maxHops,
        });
        const vCount = res.verification.counterexamples.length;
        setSlicedContext(res.sliced_context);
        setVerifyLatencyMs(res.verification.verify_latency_ms);
        setInitialViolations(vCount);
        setCurrentViolations(vCount);
        setCounterexamples(res.verification.counterexamples);
        setPrs((prev) =>
          prev.map((p) =>
            p.id === targetPrId
              ? {
                  ...p,
                  status: vCount === 0 ? 'verified' : 'violations',
                  lastViolationCount: vCount,
                  lastVerifyLatencyMs: res.verification.verify_latency_ms,
                  updatedAt: 'Just now',
                }
              : p,
          ),
        );
        if (autoJumpFirstViolation && vCount > 0) {
          const first = res.verification.counterexamples[0];
          if (first.file_path && first.line_start > 0) {
            handleJumpToLocation(first.file_path, first.line_start);
          }
        }
      } catch (err) {
        setApiError(err instanceof Error ? err.message : 'Verification request failed.');
      } finally {
        setIsBusy(false);
      }
    },
    [handleJumpToLocation, maxHops],
  );

  // Auto-verify + fetch live AI risk overview on mount and when activePrId or useMockLlm changes
  const activePrRef = useRef(activePr);
  activePrRef.current = activePr;
  const lastAutoFocusedPrIdRef = useRef<string | null>(null);
  useEffect(() => {
    const pr = activePrRef.current;
    if (!pr) return;
    const shouldAutoJump = lastAutoFocusedPrIdRef.current !== pr.id;
    if (shouldAutoJump) {
      lastAutoFocusedPrIdRef.current = pr.id;
    }
    void runVerifyFor(pr.id, pr.bundle, pr.claims, shouldAutoJump);
    void fetchRiskOverview(pr.bundle, pr.claims);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activePrId, useMockLlm]);

  const handleRunVerify = useCallback(async () => {
    if (isBusy || claimsJsonError) return;
    await runVerifyFor(activePrId, bundle, claims, true);
  }, [activePrId, bundle, claims, claimsJsonError, isBusy, runVerifyFor]);

  const handleQuickVerifyPr = useCallback(
    async (prId: string) => {
      const target = prs.find((p) => p.id === prId);
      if (!target) return;
      setVerifyingPrId(prId);
      try {
        const res = await postVerify({
          bundle: target.bundle,
          claims: target.claims,
          max_hops: maxHops,
        });
        const vCount = res.verification.counterexamples.length;
        setPrs((prev) =>
          prev.map((p) =>
            p.id === prId
              ? {
                  ...p,
                  status: vCount === 0 ? 'verified' : 'violations',
                  lastViolationCount: vCount,
                  lastVerifyLatencyMs: res.verification.verify_latency_ms,
                  updatedAt: 'Just now',
                }
              : p,
          ),
        );
      } finally {
        setVerifyingPrId(null);
      }
    },
    [maxHops, prs],
  );

  const handleSelectPr = useCallback(
    (prId: string, openReview = false) => {
      const target = prs.find((p) => p.id === prId);
      if (!target) return;
      abortRef.current?.abort();
      overviewAbortRef.current?.abort();
      setIsBusy(false);
      setIsStreaming(false);
      setRiskOverview(null);
      setRiskOverviewError(null);
      resetResults();

      setActivePrId(target.id);
      setBundle(cloneBundle(target.bundle));
      setClaims(structuredClone(target.claims));
      setClaimsRawJson(JSON.stringify(target.claims, null, 2));
      setClaimsJsonError(null);
      setMode('idle');

      if (openReview) navigate('/review');
    },
    [navigate, prs, resetResults],
  );

  const handleCreatePr = useCallback(
    (newPr: PullRequestItem) => {
      setPrs((prev) => [newPr, ...prev]);
      abortRef.current?.abort();
      overviewAbortRef.current?.abort();
      setIsBusy(false);
      setIsStreaming(false);
      setRiskOverview(null);
      setRiskOverviewError(null);
      resetResults();

      setActivePrId(newPr.id);
      setBundle(cloneBundle(newPr.bundle));
      setClaims(structuredClone(newPr.claims));
      setClaimsRawJson(JSON.stringify(newPr.claims, null, 2));
      setClaimsJsonError(null);
      setMode('idle');
      navigate('/review');
    },
    [navigate, resetResults],
  );

  const handleLoadAuditBundle = useCallback(
    (nextBundle: ArtifactBundle, nextClaims: Claim[], title: string) => {
      const auditPr: PullRequestItem = {
        id: `audit-${Date.now()}`,
        prNumber: 'AUDIT',
        title,
        branch: nextBundle.repo_id,
        repoId: nextBundle.repo_id,
        description: `Loaded from audit ledger (${nextBundle.repo_id})`,
        source: 'audit',
        status: 'pending',
        lastViolationCount: null,
        lastVerifyLatencyMs: null,
        bundle: cloneBundle(nextBundle),
        claims: structuredClone(nextClaims),
        updatedAt: 'Just now',
      };
      handleCreatePr(auditPr);
    },
    [handleCreatePr],
  );

  const handleAbortStream = useCallback(() => {
    abortRef.current?.abort();
    setIsStreaming(false);
    setIsBusy(false);
  }, []);

  const handleUnloadGpu = useCallback(async () => {
    const res = await postUnloadGpu();
    await refreshRuntime();
    return res;
  }, [refreshRuntime]);

  const handleRevertAutoFix = useCallback(() => {
    const record = fixHistoryByPr[activePrId];
    if (!record) return;
    const restored = structuredClone(record.originalClaims);
    setClaims(restored);
    setClaimsRawJson(JSON.stringify(restored, null, 2));
    setClaimsJsonError(null);
    setCegisResult(null);
    setRepairedClaimIds(new Set());
    setStreamLog([]);
    setFixHistoryByPr((prev) => {
      const next = { ...prev };
      delete next[activePrId];
      return next;
    });
    setPrs((prev) =>
      prev.map((p) =>
        p.id === activePrId
          ? { ...p, claims: structuredClone(restored), updatedAt: 'Just now' }
          : p,
      ),
    );
    void runVerifyFor(activePrId, bundle, restored, false);
    void fetchRiskOverview(bundle, restored);
  }, [activePrId, bundle, fetchRiskOverview, fixHistoryByPr, runVerifyFor]);

  const handleStreamCEGIS = useCallback(async () => {
    if (isBusy || claimsJsonError) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const targetPrId = activePrId;
    const snapshotClaims = structuredClone(claims);
    const collectedLog: StreamEventEntry[] = [];
    const collectedRepairedIds = new Set<string>();
    const modelLabel = useMockLlm
      ? 'mock · deterministic'
      : selectedModel || runtime?.llm_model || 'verispec-gemma4:e4b';

    setApiError(null);
    setCegisResult(null);
    setStreamLog([]);
    setRepairedClaimIds(new Set());
    setMode('cegis');
    setIsBusy(true);
    setIsStreaming(true);

    const pushLog = (
      event: StreamEventEntry['event'],
      roundIdx: number,
      summary: string,
      raw: unknown,
    ) => {
      eventSeqRef.current += 1;
      const entry: StreamEventEntry = {
        id: eventSeqRef.current,
        timestamp: formatClock(),
        event,
        roundIdx,
        summary,
        raw,
      };
      collectedLog.push(entry);
      setStreamLog((prev) => [...prev, entry]);
    };

    let currentRoundCes: Counterexample[] = [];
    let lastRoundIdx = -1;

    try {
      await streamCEGIS(
        {
          bundle,
          claims,
          max_rounds: maxRounds,
          max_hops: maxHops,
          use_mock_llm: useMockLlm,
          model_override: !useMockLlm && selectedModel ? selectedModel : undefined,
        },
        (envelope) => {
          if (envelope.event === 'slice') {
            const { round_idx, phase, sliced_context } = envelope.data;
            if (phase === 'initial' || round_idx === 0) setSlicedContext(sliced_context);
            pushLog(
              'slice',
              round_idx,
              `${phase} slice: ${sliced_context.full_token_estimate}→${sliced_context.sliced_token_estimate} tok (-${sliced_context.token_reduction_pct.toFixed(1)}%)`,
              envelope.data,
            );
          } else if (envelope.event === 'verify') {
            const { round_idx, violation_count, verify_latency_ms } = envelope.data;
            if (round_idx !== lastRoundIdx) {
              currentRoundCes = [];
              lastRoundIdx = round_idx;
            }
            setVerifyLatencyMs(verify_latency_ms);
            if (round_idx === 0) setInitialViolations(violation_count);
            setCurrentViolations(violation_count);
            setCounterexamples([]);
            pushLog(
              'verify',
              round_idx,
              `${violation_count} violation${violation_count === 1 ? '' : 's'} (${verify_latency_ms.toFixed(2)} ms)`,
              envelope.data,
            );
          } else if (envelope.event === 'counterexample') {
            const { round_idx, counterexample } = envelope.data;
            currentRoundCes.push(counterexample);
            setCounterexamples([...currentRoundCes]);
            pushLog(
              'counterexample',
              round_idx,
              `${counterexample.claim_id} · ${counterexample.violation_type}`,
              envelope.data,
            );
          } else if (envelope.event === 'repair_round') {
            const { round_idx, collateral_regressions, repaired_claim_ids } = envelope.data;
            for (const id of repaired_claim_ids) collectedRepairedIds.add(id);
            setRepairedClaimIds((prev) => {
              const next = new Set(prev);
              for (const id of repaired_claim_ids) next.add(id);
              return next;
            });
            pushLog(
              'repair_round',
              round_idx,
              `repaired [${repaired_claim_ids.join(', ') || 'none'}] · regressions=${collateral_regressions}`,
              envelope.data,
            );
          } else if (envelope.event === 'done') {
            const { result, sliced_context, llm_model } = envelope.data;
            setSlicedContext(sliced_context);
            setCegisResult(result);
            setInitialViolations(result.initial_violations);
            setCurrentViolations(result.final_violations);
            setClaims(result.final_claims);
            setClaimsRawJson(JSON.stringify(result.final_claims, null, 2));
            setPrs((prev) =>
              prev.map((p) =>
                p.id === targetPrId
                  ? {
                      ...p,
                      claims: structuredClone(result.final_claims),
                      status: result.converged
                        ? result.initial_violations > 0
                          ? 'repaired'
                          : 'verified'
                        : 'violations',
                      lastViolationCount: result.final_violations,
                      updatedAt: 'Just now',
                    }
                  : p,
              ),
            );
            pushLog(
              'done',
              result.rounds_used,
              `${result.converged ? 'CONVERGED' : 'FAIL-CLOSED'} ${result.initial_violations}→${result.final_violations} (${result.rounds_used} rounds)`,
              envelope.data,
            );
            setFixHistoryByPr((prev) => ({
              ...prev,
              [targetPrId]: {
                originalClaims: snapshotClaims,
                repairedClaims: structuredClone(result.final_claims),
                cegisResult: result,
                streamLog: [...collectedLog],
                timestamp: new Date().toISOString(),
                modelName: llm_model || modelLabel,
                repairedClaimIds: Array.from(collectedRepairedIds),
              },
            }));
            // Automatically refresh AI Risk Overview so verdict updates to SAFE TO MERGE
            void fetchRiskOverview(bundle, result.final_claims);
          } else if (envelope.event === 'error') {
            setApiError(
              envelope.data.message ??
                envelope.data.detail ??
                envelope.data.error ??
                'CEGIS stream returned an error.',
            );
          }
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setApiError(err instanceof Error ? err.message : 'CEGIS stream failed.');
      }
    } finally {
      setIsStreaming(false);
      setIsBusy(false);
    }
  }, [
    activePrId,
    bundle,
    claims,
    claimsJsonError,
    fetchRiskOverview,
    isBusy,
    maxHops,
    maxRounds,
    runtime?.llm_model,
    selectedModel,
    useMockLlm,
  ]);

  // Global keyboard shortcuts: Cmd/Ctrl+K Palette, Cmd/Ctrl+Enter Verify, Cmd/Ctrl+Shift+Enter Auto-Fix, Esc Abort
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCmdOpen((prev) => !prev);
        return;
      }
      if (e.key === 'Escape' && isStreaming) {
        e.preventDefault();
        handleAbortStream();
        return;
      }
      if (activeRoute !== '/review' || runtimeModalOpen || cmdOpen || newPrOpen || guideOpen || authOpen) return;
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        if (e.shiftKey) void handleStreamCEGIS();
        else void handleRunVerify();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    activeRoute,
    authOpen,
    cmdOpen,
    guideOpen,
    handleAbortStream,
    handleRunVerify,
    handleStreamCEGIS,
    isStreaming,
    newPrOpen,
    runtimeModalOpen,
  ]);

  const failingClaimIds = useMemo(
    () => new Set(counterexamples.map((ce) => ce.claim_id)),
    [counterexamples],
  );

  const verifiedClaimIds = useMemo(() => {
    if (mode === 'idle' || currentViolations === null) return new Set<string>();
    return new Set(claims.map((c) => c.claim_id).filter((id) => !failingClaimIds.has(id)));
  }, [mode, currentViolations, claims, failingClaimIds]);

  const activeModelName = useMockLlm
    ? 'mock · deterministic'
    : selectedModel || runtime?.risk_model || runtime?.llm_model || 'verispec-gemma4:e4b';

  return (
    <div className="vs-canvas flex min-h-dvh flex-col">
      <TopNav
        activeRoute={activeRoute}
        onNavigate={navigate}
        prCount={prs.length}
        runtime={runtime}
        runtimeLoading={loadingRuntime}
        runtimeError={runtimeError}
        useMockLlm={useMockLlm}
        theme={theme}
        authUser={authUser}
        onToggleTheme={toggleTheme}
        onOpenCommandPalette={() => setCmdOpen(true)}
        onOpenGuide={() => setGuideOpen(true)}
        onOpenNewPr={() => handleOpenNewPr('github')}
        onOpenRuntime={() => setRuntimeModalOpen(true)}
        onUnloadGpu={handleUnloadGpu}
        onOpenAuth={handleOpenAuth}
        onSignOut={() => void handleSignOut()}
      />

      <main
        className={
          activeRoute === '/review'
            ? 'min-h-0 flex-1 overflow-hidden'
            : 'thin-scroll min-h-0 flex-1 overflow-y-auto'
        }
      >
        {activeRoute === '/review' && (
          <ReviewWorkspace
            theme={theme}
            prs={prs}
            activePr={activePr}
            activePrId={activePrId}
            onSelectPr={(id) => handleSelectPr(id, false)}
            bundle={bundle}
            claims={claims}
            claimsRawJson={claimsRawJson}
            claimsJsonError={claimsJsonError}
            mode={mode}
            isBusy={isBusy}
            isStreaming={isStreaming}
            apiError={apiError}
            initialViolations={initialViolations}
            currentViolations={currentViolations}
            counterexamples={counterexamples}
            cegisResult={cegisResult}
            slicedContext={slicedContext}
            streamLog={streamLog}
            verifyLatencyMs={verifyLatencyMs}
            activeModelName={activeModelName}
            failingClaimIds={failingClaimIds}
            verifiedClaimIds={verifiedClaimIds}
            repairedClaimIds={repairedClaimIds}
            autoFixRecord={fixHistoryByPr[activePrId] ?? null}
            onRevertAutoFix={handleRevertAutoFix}
            riskOverview={riskOverview}
            riskOverviewLoading={riskOverviewLoading}
            riskOverviewError={riskOverviewError}
            onRegenerateOverview={() => void fetchRiskOverview(bundle, claims)}
            jumpTarget={jumpTarget}
            onJumpToLocation={handleJumpToLocation}
            onBundleChange={handleBundleChange}
            onClaimsChange={handleClaimsChange}
            onClaimsRawChange={handleClaimsRawChange}
            onRunVerify={() => void handleRunVerify()}
            onStreamCEGIS={() => void handleStreamCEGIS()}
            onAbortStream={handleAbortStream}
          />
        )}

        {activeRoute === '/prs' && (
          <PullRequestsView
            prs={prs}
            activePrId={activePrId}
            onSelectAndOpenReview={(id) => handleSelectPr(id, true)}
            onQuickVerify={handleQuickVerifyPr}
            verifyingPrId={verifyingPrId}
          />
        )}

        {activeRoute === '/insights' && (
          <InsightsView
            key={authUser?.user_id ?? 'anon'}
            activeTab={insightsTab}
            onSelectTab={(tab) => navigate('/insights', tab)}
            bundle={bundle}
            runtime={runtime}
            onJumpToCode={handleJumpToCodeFromInsights}
            onLoadAuditBundle={handleLoadAuditBundle}
          />
        )}

        {activeRoute === '/account' && (
          <AccountView
            user={authUser}
            githubFlashMessage={githubFlash}
            onDismissGithubFlash={() => setGithubFlash(null)}
            onOpenAuth={handleOpenAuth}
            onUserUpdated={setAuthUser}
            onOpenCheckPrWithRepo={(repoSlug) => handleOpenNewPr('github', repoSlug)}
          />
        )}

        {activeRoute === '/admin' && (
          <AdminView user={authUser} onOpenAuth={handleOpenAuth} />
        )}
      </main>

      <AuthModal
        open={authOpen}
        initialMode={authMode}
        onClose={() => setAuthOpen(false)}
        onAuthenticated={(user, csrfToken) => {
          setCsrfToken(csrfToken);
          setAuthUser(user);
        }}
      />

      <GuideModal
        open={guideOpen}
        onClose={() => setGuideOpen(false)}
        onTrySamplePr={() => {
          setGuideOpen(false);
          handleSelectPr(DEMO_PRESETS[0].id, true);
        }}
      />

      <CommandPalette
        open={cmdOpen}
        onClose={() => setCmdOpen(false)}
        prs={prs}
        activeBundle={bundle}
        onNavigate={navigate}
        onSelectPr={(id) => handleSelectPr(id, true)}
        onOpenNewPr={() => handleOpenNewPr('github')}
        onOpenGuide={() => setGuideOpen(true)}
        onJumpToFile={(filePath) => {
          navigate('/review');
          handleJumpToLocation(filePath, 1);
        }}
        onRunVerify={() => void handleRunVerify()}
        onRunAutoFix={() => void handleStreamCEGIS()}
      />

      <NewPrCheckModal
        open={newPrOpen}
        initialTab={newPrInitialTab}
        authUser={authUser}
        preselectedRepo={preselectedRepo}
        defaultBundle={bundle}
        onClose={() => {
          setNewPrOpen(false);
          setPreselectedRepo(null);
        }}
        onCreatePr={handleCreatePr}
        onOpenAuth={handleOpenAuth}
        onNavigateAccount={() => navigate('/account')}
      />

      <RuntimeModal
        open={runtimeModalOpen}
        onClose={() => setRuntimeModalOpen(false)}
        runtime={runtime}
        authUser={authUser}
        useMockLlm={useMockLlm}
        onToggleMockLlm={setUseMockLlm}
        selectedModel={selectedModel}
        onSelectModel={setSelectedModel}
        maxRounds={maxRounds}
        onChangeMaxRounds={setMaxRounds}
        onRefreshRuntime={() => void refreshRuntime()}
        onUnloadGpu={handleUnloadGpu}
      />
    </div>
  );
}
