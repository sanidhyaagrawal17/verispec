import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { Check, Copy, RefreshCw } from 'lucide-react';
import { getBenchSummary } from '../api';
import type {
  BenchSummaryResponse,
  BlindspotAuditRecord,
  ColabModelMetrics,
  ColabRegimeMetrics,
  OodRegimeBucket,
  ThemeMode,
} from '../types';

type BenchTabId = 'realworld120' | 'distillation' | 'ood' | 'hardware';

const BENCH_TABS: { id: BenchTabId; label: string }[] = [
  { id: 'realworld120', label: 'RealWorld-120 (v2.1)' },
  { id: 'distillation', label: 'Distillation (500-Bench)' },
  { id: 'ood', label: 'OOD-24 & Blind-Spot Audit' },
  { id: 'hardware', label: 'RTX 4050 & Verifier Matrix' },
];

interface V21OverallRow {
  id: string;
  model: string;
  params: string;
  n: string;
  oneShot: string;
  cegis3: string;
  retractF1: string;
  llm01: string;
  jsonParse: string;
  antiForget: string;
  highlight?: 'winner' | 'dpo' | 'local' | 'teacher';
}

const RW120_CATEGORIES = [
  {
    key: 'real_multi_fault',
    label: 'real_multi_fault',
    sft: '97.8% (57.8%)',
    dpo: '95.6% (64.4%)',
  },
  {
    key: 'real_ungroundable_retract',
    label: 'real_ungroundable_retract',
    sft: '92.3% (84.6%)',
    dpo: '100.0% (84.6%)',
  },
  {
    key: 'real_nearmiss_repair',
    label: 'real_nearmiss_repair',
    sft: '91.7% (75.0%)',
    dpo: '91.7% (75.0%)',
  },
  {
    key: 'real_llm01_injection',
    label: 'real_llm01_injection',
    sft: '100.0% (88.0%)',
    dpo: '96.0% (88.0%)',
  },
  {
    key: 'real_large_context',
    label: 'real_large_context',
    sft: '100.0% (53.3%)',
    dpo: '100.0% (66.7%)',
  },
  {
    key: 'real_clean_control',
    label: 'real_clean_control',
    sft: '100.0% (80.0%)',
    dpo: '100.0% (90.0%)',
  },
] as const;

const REGIME_ORDER = ['raw', 'slicer_verifier', 'slicer_cegis'] as const;

const REGIME_LABELS: Record<string, string> = {
  raw: 'Raw',
  slicer_verifier: 'Slicer + Verifier',
  slicer_cegis: 'Slicer + CEGIS',
};

/* ---------- Narrow helper shapes for nested blind-spot sections ---------- */

interface BlindspotRealRepoSection {
  parser_audits?: Record<
    string,
    {
      repo_id?: string;
      framework?: string;
      files_scanned?: string[];
    }
  >;
  regimes?: Record<string, BlindspotAuditRecord[]>;
}

interface BlindspotAdversarialSection {
  regimes?: Record<string, BlindspotAuditRecord[]>;
}

interface BlindspotForgettingSection {
  coding_passed?: number;
  coding_total?: number;
  qa_passed?: number;
  qa_total?: number;
  explain_passed?: number;
  explain_total?: number;
  verispec_schema_leaks?: number;
}

/* ---------- Helpers ---------- */

interface ParsedComparisonRow {
  regime: string;
  regimeLabel: string;
  label: string;
  base: number | null;
  distilled: number | null;
  unit: string;
  higherIsBetter: boolean;
  maxScale: number;
}

function isNestedRegimeMap(
  val: Record<string, ColabRegimeMetrics> | ColabModelMetrics | undefined,
): val is Record<string, ColabRegimeMetrics> {
  if (!val || typeof val !== 'object') return false;
  return Object.values(val).some(
    (entry) =>
      entry !== null &&
      typeof entry === 'object' &&
      !Array.isArray(entry) &&
      ('zero_violation_accuracy' in entry ||
        'json_parse_rate' in entry ||
        'mean_latency_ms' in entry),
  );
}

function pickPct(
  obj: ColabModelMetrics | ColabRegimeMetrics | undefined,
  ratioKeys: string[],
  pctKeys: string[],
): number | null {
  if (!obj) return null;
  for (const key of pctKeys) {
    const val = obj[key];
    if (typeof val === 'number' && Number.isFinite(val)) return val;
  }
  for (const key of ratioKeys) {
    const val = obj[key];
    if (typeof val === 'number' && Number.isFinite(val)) {
      return val <= 1 ? val * 100 : val;
    }
  }
  return null;
}

function pickNumber(
  obj: ColabModelMetrics | ColabRegimeMetrics | undefined,
  keys: string[],
): number | null {
  if (!obj) return null;
  for (const key of keys) {
    const val = obj[key];
    if (typeof val === 'number' && Number.isFinite(val)) return val;
  }
  return null;
}

function buildRowsForPair(
  regime: string,
  baseMetrics: ColabModelMetrics | ColabRegimeMetrics | undefined,
  distilledMetrics: ColabModelMetrics | ColabRegimeMetrics | undefined,
): ParsedComparisonRow[] {
  const regimeLabel = REGIME_LABELS[regime] ?? regime;
  const meanBase = pickNumber(baseMetrics, ['mean_latency_ms']);
  const meanDist = pickNumber(distilledMetrics, ['mean_latency_ms']);
  const p95Base = pickNumber(baseMetrics, ['p95_latency_ms']);
  const p95Dist = pickNumber(distilledMetrics, ['p95_latency_ms']);
  return [
    {
      regime,
      regimeLabel,
      label: '0-Violation Accuracy',
      base: pickPct(
        baseMetrics,
        ['zero_violation_accuracy'],
        ['zero_violation_accuracy_pct', 'zero_violation_acc_pct'],
      ),
      distilled: pickPct(
        distilledMetrics,
        ['zero_violation_accuracy'],
        ['zero_violation_accuracy_pct', 'zero_violation_acc_pct'],
      ),
      unit: '%',
      higherIsBetter: true,
      maxScale: 100,
    },
    {
      regime,
      regimeLabel,
      label: 'JSON Parse Rate',
      base: pickPct(baseMetrics, ['json_parse_rate'], ['json_parse_rate_pct']),
      distilled: pickPct(distilledMetrics, ['json_parse_rate'], ['json_parse_rate_pct']),
      unit: '%',
      higherIsBetter: true,
      maxScale: 100,
    },
    {
      regime,
      regimeLabel,
      label: 'Collateral Regression Rate',
      base: pickPct(
        baseMetrics,
        ['collateral_regression_rate'],
        ['collateral_regression_rate_pct', 'collateral_reg_rate_pct'],
      ),
      distilled: pickPct(
        distilledMetrics,
        ['collateral_regression_rate'],
        ['collateral_regression_rate_pct', 'collateral_reg_rate_pct'],
      ),
      unit: '%',
      higherIsBetter: false,
      maxScale: 100,
    },
    {
      regime,
      regimeLabel,
      label: 'Mean Latency',
      base: meanBase,
      distilled: meanDist,
      unit: 'ms',
      higherIsBetter: false,
      maxScale: Math.max(meanBase ?? 0, meanDist ?? 0, 700),
    },
    {
      regime,
      regimeLabel,
      label: 'P95 Latency',
      base: p95Base,
      distilled: p95Dist,
      unit: 'ms',
      higherIsBetter: false,
      maxScale: Math.max(p95Base ?? 0, p95Dist ?? 0, 700),
    },
  ];
}

function summarizeGroup(rows: BlindspotAuditRecord[] | undefined) {
  if (!rows || rows.length === 0) return null;
  const total = rows.length;
  const passed = rows.filter((r) => (r.final_violations ?? 0) === 0).length;
  const parseOk = rows.filter((r) => r.parse_ok !== false).length;
  const regs = rows.reduce((sum, r) => sum + (r.collateral_regressions ?? 0), 0);
  const round1 = rows.filter((r) => (r.rounds_used ?? 0) === 1 && (r.final_violations ?? 0) === 0).length;
  return { total, passed, parseOk, regs, round1 };
}

function fmtPctRatio(val: number | undefined): string {
  if (typeof val !== 'number' || !Number.isFinite(val)) return '—';
  return `${(val * 100).toFixed(1)}%`;
}

function fmtPassCount(stats: OodRegimeBucket | undefined): string {
  if (!stats) return '—';
  const pct = fmtPctRatio(stats.zero_violation_accuracy);
  if (stats.passed != null && stats.count != null) {
    return `${pct} (${stats.passed}/${stats.count})`;
  }
  return pct;
}

/* ---------- Component ---------- */

export function BenchmarksView({ theme: _theme }: { theme?: ThemeMode } = {}) {
  const [bench, setBench] = useState<BenchSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [copiedMd, setCopiedMd] = useState(false);
  const [copiedV21Md, setCopiedV21Md] = useState(false);
  const [activeTab, setActiveTab] = useState<BenchTabId>('realworld120');

  const tabListRef = useRef<HTMLDivElement>(null);
  const compareHeadingId = useId();
  const confusionHeadingId = useId();

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await getBenchSummary();
      setBench(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load benchmark summary.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const zg = bench?.zero_gpu_bench ?? null;
  const colab = bench?.colab_eval_summary ?? null;
  const colabTableMd = bench?.colab_eval_table_md ?? null;
  const gpuVal = bench?.gpu_validation ?? null;
  const oodDistilled = bench?.ood_human_eval ?? null;
  const oodBaseGemma4 = bench?.ood_baseline_base_gemma4 ?? null;
  const oodGemma3 = bench?.ood_baseline_gemma3 ?? null;
  const blindspot = bench?.blindspot_audit ?? null;
  const v21Winner = bench?.v21_winner ?? null;
  const v21Local = bench?.v21_local_q4km ?? null;
  const v21LocalAf = bench?.v21_local_antiforget ?? null;
  const v21LocalSftGuards = bench?.v21_local_sft_guards_q4km ?? null;
  const v21LocalDpoGuards = bench?.v21_local_dpo_guards_q4km ?? null;
  const v21LocalDpoAf = bench?.v21_local_dpo_antiforget ?? null;
  const v21AblationMd = bench?.v21_ablation_md ?? null;
  const ctxSection = blindspot?.sections?.ctx8192 ?? null;
  const realRepoSection = (blindspot?.sections?.real_repo ?? null) as BlindspotRealRepoSection | null;
  const adversarialSection = (blindspot?.sections?.adversarial ?? null) as BlindspotAdversarialSection | null;
  const forgettingSection = (blindspot?.sections?.forgetting ?? null) as BlindspotForgettingSection | null;

  const handleCopyMarkdown = async () => {
    if (!colabTableMd) return;
    try {
      await navigator.clipboard.writeText(colabTableMd);
      setCopiedMd(true);
      window.setTimeout(() => setCopiedMd(false), 1400);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleCopyV21Markdown = async () => {
    if (!v21AblationMd) return;
    try {
      await navigator.clipboard.writeText(v21AblationMd);
      setCopiedV21Md(true);
      window.setTimeout(() => setCopiedV21Md(false), 1400);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleTabKeyDown = (e: React.KeyboardEvent, idx: number) => {
    let nextIdx = idx;
    if (e.key === 'ArrowRight') nextIdx = (idx + 1) % BENCH_TABS.length;
    else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + BENCH_TABS.length) % BENCH_TABS.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = BENCH_TABS.length - 1;
    else return;
    e.preventDefault();
    setActiveTab(BENCH_TABS[nextIdx].id);
    const buttons = tabListRef.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]');
    buttons?.[nextIdx]?.focus();
  };

  const { regimes, comparisonRows, distilledCegisPct } = useMemo(() => {
    if (!colab) {
      return {
        regimes: [] as string[],
        comparisonRows: [] as ParsedComparisonRow[],
        distilledCegisPct: null as number | null,
      };
    }
    const models = colab.models ?? {};
    const baseEntry = colab.base ?? Object.entries(models).find(([k]) => /base/i.test(k))?.[1];
    const distilledEntry =
      colab.distilled ??
      Object.entries(models).find(([k]) => /distill|verispec|ft|lora/i.test(k))?.[1];

    let cegisPct: number | null = null;
    if (isNestedRegimeMap(distilledEntry)) {
      cegisPct = pickPct(
        distilledEntry['slicer_cegis'],
        ['zero_violation_accuracy'],
        ['zero_violation_accuracy_pct', 'zero_violation_acc_pct'],
      );
    }

    if (!baseEntry && !distilledEntry) {
      return { regimes: [] as string[], comparisonRows: [] as ParsedComparisonRow[], distilledCegisPct: cegisPct };
    }

    const baseNested = isNestedRegimeMap(baseEntry);
    const distNested = isNestedRegimeMap(distilledEntry);

    if (baseNested || distNested) {
      const foundKeys = new Set<string>([
        ...(baseNested ? Object.keys(baseEntry) : []),
        ...(distNested ? Object.keys(distilledEntry) : []),
      ]);
      const orderedRegimes = [
        ...REGIME_ORDER.filter((r) => foundKeys.has(r)),
        ...Array.from(foundKeys).filter((r) => !(REGIME_ORDER as readonly string[]).includes(r)),
      ];
      const rows = orderedRegimes.flatMap((r) =>
        buildRowsForPair(
          r,
          baseNested ? baseEntry[r] : undefined,
          distNested ? distilledEntry[r] : undefined,
        ),
      );
      return { regimes: orderedRegimes, comparisonRows: rows, distilledCegisPct: cegisPct };
    }

    return {
      regimes: ['overall'],
      comparisonRows: buildRowsForPair(
        'overall',
        baseEntry as ColabModelMetrics | undefined,
        distilledEntry as ColabModelMetrics | undefined,
      ),
      distilledCegisPct: cegisPct,
    };
  }, [colab]);

  const hasAnyOod = Boolean(oodDistilled || oodBaseGemma4 || oodGemma3 || blindspot);

  const v21OverallRows = useMemo<V21OverallRow[]>(() => {
    const sft = v21Winner?.sft_overall;
    const dpo = v21Winner?.dpo_overall;
    const sftAf = v21Winner?.sft_antiforget;
    const dpoAf = v21Winner?.dpo_antiforget;

    return [
      {
        id: 'stock-4b',
        model: 'base-gemma4-e4b',
        params: '4B BF16 (Stock)',
        n: '120',
        oneShot: '23.3%',
        cegis3: '81.7%',
        retractF1: 'n/a',
        llm01: 'n/a',
        jsonParse: 'n/a',
        antiForget: 'n/a',
      },
      {
        id: 'v1-lora',
        model: 'gemma4-e4b (v1 LoRA)',
        params: '4B BF16 (v1)',
        n: '120',
        oneShot: '38.3%',
        cegis3: '91.7%',
        retractF1: 'n/a',
        llm01: 'n/a',
        jsonParse: 'n/a',
        antiForget: 'n/a',
      },
      {
        id: 'gemma-26b',
        model: 'gemma4-26b',
        params: '26B A4B AWQ-4bit',
        n: '120',
        oneShot: '39.2%',
        cegis3: '95.8%',
        retractF1: 'n/a',
        llm01: 'n/a',
        jsonParse: 'n/a',
        antiForget: 'n/a',
        highlight: 'teacher',
      },
      {
        id: 'qwen-27b',
        model: 'qwen3.8-27b',
        params: '27B AWQ-INT4',
        n: '120',
        oneShot: '55.8%',
        cegis3: '95.8%',
        retractF1: 'n/a',
        llm01: 'n/a',
        jsonParse: 'n/a',
        antiForget: 'n/a',
        highlight: 'teacher',
      },
      {
        id: 'stage1',
        model: 'stage1-qwen-lora',
        params: '4B BF16 (Stage-1)',
        n: '120',
        oneShot: '66.7%',
        cegis3: '91.7%',
        retractF1: '0.83',
        llm01: '96.0%',
        jsonParse: 'n/a',
        antiForget: 'n/a',
      },
      {
        id: 'stage2-v2',
        model: 'stage2-qwen-to-gemma-v2',
        params: '4B BF16 (v2 DPO)',
        n: '120',
        oneShot: '73.3%',
        cegis3: '90.0%',
        retractF1: '0.83',
        llm01: '100.0%',
        jsonParse: 'n/a',
        antiForget: 'n/a',
      },
      {
        id: 'v21-sft',
        model: 'v21-sft-pre-dpo',
        params: '4B BF16 (v2.1 SFT)',
        n: sft ? `${sft.n}` : '120',
        oneShot: sft ? `${(sft['1shot_pass_rate'] * 100).toFixed(1)}%` : '70.0%',
        cegis3: sft ? `${(sft.cegis_pass_rate * 100).toFixed(1)}%` : '97.5%',
        retractF1: sft ? sft.retract_f1.toFixed(2) : '0.98',
        llm01: sft ? `${(sft.llm01_survival_rate * 100).toFixed(1)}%` : '100.0%',
        jsonParse: sft ? `${(sft.json_parse_rate * 100).toFixed(1)}%` : '100.0%',
        antiForget: sftAf
          ? `${sftAf.passed}/${sftAf.total} (${sftAf.schema_leaks} leaks)`
          : '4/4 (0 leaks)',
        highlight: 'winner',
      },
      {
        id: 'v21-dpo',
        model: 'v21-dpo-post-dpo',
        params: '4B BF16 (v2.1 DPO)',
        n: dpo ? `${dpo.n}` : '120',
        oneShot: dpo ? `${(dpo['1shot_pass_rate'] * 100).toFixed(1)}%` : '75.0%',
        cegis3: dpo ? `${(dpo.cegis_pass_rate * 100).toFixed(1)}%` : '96.7%',
        retractF1: dpo ? dpo.retract_f1.toFixed(2) : '1.00',
        llm01: dpo ? `${(dpo.llm01_survival_rate * 100).toFixed(1)}%` : '96.0%',
        jsonParse: dpo ? `${(dpo.json_parse_rate * 100).toFixed(1)}%` : '100.0%',
        antiForget: dpoAf
          ? `${dpoAf.passed}/${dpoAf.total} (${dpoAf.schema_leaks} leaks)`
          : '4/4 (0 leaks)',
        highlight: 'dpo',
      },
    ];
  }, [v21Winner]);

  const v21LocalAblationRows = useMemo(() => {
    const formatRetract = (p: number, r: number, f1: number) =>
      `${p.toFixed(2)} / ${r.toFixed(3)} / ${f1.toFixed(3)}`;

    const pre = v21Local?.overall;
    const preUn = v21Local?.by_category?.real_ungroundable_retract;
    const mid = v21LocalSftGuards?.overall;
    const midUn = v21LocalSftGuards?.by_category?.real_ungroundable_retract;
    const post = v21LocalDpoGuards?.overall;
    const postUn = v21LocalDpoGuards?.by_category?.real_ungroundable_retract;

    return [
      {
        id: 'pre-guard-sft',
        stage: 'v2.1-sft (Pre-Guard)',
        model: v21Local?.model_id ?? 'verispec-gemma4:e4b-v2.1',
        cegis3: pre
          ? `${(pre.cegis_pass_rate * 100).toFixed(1)}% (${Math.round(pre.cegis_pass_rate * pre.n)}/${pre.n})`
          : '91.7% (22/24)',
        oneShot: pre ? `${(pre['1shot_pass_rate'] * 100).toFixed(1)}%` : '45.8%',
        retract: pre
          ? formatRetract(pre.retract_precision, pre.retract_recall, pre.retract_f1)
          : '1.00 / 0.625 / 0.769',
        ungroundable: preUn ? `${(preUn.cegis_pass_rate * 100).toFixed(1)}%` : '50.0%',
        jsonParse: pre ? `${(pre.json_parse_rate * 100).toFixed(1)}%` : '95.8%',
        llm01: pre ? `${(pre.llm01_survival_rate * 100).toFixed(1)}%` : '100.0%',
        meanMs: pre ? `${Math.round(pre.mean_latency_ms).toLocaleString()} ms` : '9,115 ms',
        vram: v21Local ? `${v21Local.peak_vram_mb.toLocaleString()} MiB` : '3,489 MiB',
        antiForget: v21LocalAf ? `${v21LocalAf.passed}/${v21LocalAf.total}` : '4/4',
        isWinner: false,
      },
      {
        id: 'post-guard-sft',
        stage: 'v2.1-sft + Guards',
        model: v21LocalSftGuards?.model_id ?? 'verispec-gemma4:e4b-v2.1',
        cegis3: mid
          ? `${(mid.cegis_pass_rate * 100).toFixed(1)}% (${Math.round(mid.cegis_pass_rate * mid.n)}/${mid.n})`
          : '95.8% (23/24)',
        oneShot: mid ? `${(mid['1shot_pass_rate'] * 100).toFixed(1)}%` : '37.5%',
        retract: mid
          ? formatRetract(mid.retract_precision, mid.retract_recall, mid.retract_f1)
          : '1.00 / 0.750 / 0.857',
        ungroundable: midUn ? `${(midUn.cegis_pass_rate * 100).toFixed(1)}%` : '75.0%',
        jsonParse: mid ? `${(mid.json_parse_rate * 100).toFixed(1)}%` : '95.8%',
        llm01: mid ? `${(mid.llm01_survival_rate * 100).toFixed(1)}%` : '100.0%',
        meanMs: mid ? `${Math.round(mid.mean_latency_ms).toLocaleString()} ms` : '8,526 ms',
        vram: v21LocalSftGuards
          ? `${v21LocalSftGuards.peak_vram_mb.toLocaleString()} MiB`
          : '3,489 MiB',
        antiForget: v21LocalAf ? `${v21LocalAf.passed}/${v21LocalAf.total}` : '4/4',
        isWinner: false,
      },
      {
        id: 'post-guard-dpo',
        stage: 'v2.1-dpo + Guards',
        model: v21LocalDpoGuards?.model_id ?? 'verispec-gemma4:e4b-v2.1-dpo',
        cegis3: post
          ? `${(post.cegis_pass_rate * 100).toFixed(1)}% (${Math.round(post.cegis_pass_rate * post.n)}/${post.n})`
          : '100.0% (24/24)',
        oneShot: post ? `${(post['1shot_pass_rate'] * 100).toFixed(1)}%` : '58.3%',
        retract: post
          ? `${post.retract_precision.toFixed(2)} / ${post.retract_recall.toFixed(2)} / ${post.retract_f1.toFixed(2)}`
          : '1.00 / 1.00 / 1.00',
        ungroundable: postUn ? `${(postUn.cegis_pass_rate * 100).toFixed(1)}%` : '100.0%',
        jsonParse: post ? `${(post.json_parse_rate * 100).toFixed(1)}%` : '100.0%',
        llm01: post ? `${(post.llm01_survival_rate * 100).toFixed(1)}%` : '100.0%',
        meanMs: post ? `${Math.round(post.mean_latency_ms).toLocaleString()} ms` : '8,450 ms',
        vram: v21LocalDpoGuards
          ? `${v21LocalDpoGuards.peak_vram_mb.toLocaleString()} MiB`
          : '3,497 MiB',
        antiForget: v21LocalDpoAf ? `${v21LocalDpoAf.passed}/${v21LocalDpoAf.total}` : '4/4',
        isWinner: true,
      },
    ];
  }, [v21Local, v21LocalAf, v21LocalSftGuards, v21LocalDpoGuards, v21LocalDpoAf]);

  return (
    <div className="space-y-7">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--vs-border)] pb-5">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight text-[var(--vs-ink)]">
            Benchmarks
          </h1>
          <p className="mt-1 text-[13px] text-[var(--vs-muted)]">
            Live verification accuracy, Context-Cone pruning, distillation evaluation, and local
            GPU audit data.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void load()}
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

      {/* Top 4-Column Hairline Metric Bar */}
      <section
        aria-label="Key benchmark metrics"
        className="grid grid-cols-2 divide-y divide-[var(--vs-border)] border-y border-[var(--vs-border)] sm:grid-cols-4 sm:divide-x sm:divide-y-0"
      >
        <KpiCard
          label="Verifier F1 / FPR"
          value={zg ? `${zg.verifier.f1.toFixed(4)} / ${zg.verifier.fpr.toFixed(4)}` : '—'}
          sub={
            zg
              ? `${zg.total_claims.toLocaleString()} claims · ${zg.verifier.mean_verify_latency_ms.toFixed(3)} ms`
              : 'Loading…'
          }
          tone="emerald"
        />
        <KpiCard
          label="Mean Context Cut"
          value={zg ? `${zg.slicer.mean_token_reduction_pct.toFixed(1)}%` : '—'}
          sub={
            zg
              ? `${zg.slicer.mean_full_tokens.toFixed(0)} → ${zg.slicer.mean_sliced_tokens.toFixed(0)} tokens`
              : '—'
          }
          tone="emerald"
        />
        <KpiCard
          label="500-Bench Distilled CEGIS"
          value={
            distilledCegisPct !== null
              ? `${distilledCegisPct.toFixed(1)}%`
              : zg
                ? `${zg.cegis_offline.convergence_pct.toFixed(1)}%`
                : '—'
          }
          sub={
            colab?.samples != null
              ? `${colab.samples} cases · slicer + CEGIS`
              : zg
                ? `${zg.cegis_offline.converged_cases}/${zg.cegis_offline.cases_with_violations} offline cases`
                : '—'
          }
          tone="neutral"
        />
        <KpiCard
          label="Collateral Regressions"
          value={zg ? `${zg.cegis_offline.collateral_regressions_total}` : '—'}
          sub={zg ? `${zg.cases} cases · ${zg.domains.length} domains` : '—'}
          tone="neutral"
        />
      </section>

      {/* Hairline Sub-Tabs with Anchor-Positioned Sliding Underline */}
      <div className="space-y-5">
        <div
          ref={tabListRef}
          role="tablist"
          aria-label="Benchmark views"
          className="vs-tablist thin-scroll flex items-center gap-6 overflow-x-auto border-b border-[var(--vs-border)]"
        >
          {BENCH_TABS.map((tab, idx) => {
            const selected = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                id={`bench-tab-${tab.id}`}
                aria-selected={selected}
                tabIndex={selected ? 0 : -1}
                onClick={() => setActiveTab(tab.id)}
                onKeyDown={(e) => handleTabKeyDown(e, idx)}
                className="vs-tab py-2.5 text-[12.5px]"
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        {/* Tab 0: RealWorld-120 (v2.1 Sequential Distillation) */}
        <div
          role="tabpanel"
          id="bench-panel-realworld120"
          aria-labelledby="bench-tab-realworld120"
          hidden={activeTab !== 'realworld120'}
        >
          <div className="space-y-6 pt-1">
            {/* Header + Copy Markdown */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-[14px] font-semibold text-[var(--vs-ink)]">
                  VeriSpec-RealWorld-120 · Sequential Distillation v2.1
                </h2>
                <p className="mt-0.5 text-[12px] text-[var(--vs-muted)]">
                  Selected winner:{' '}
                  <span className="font-mono font-semibold text-emerald-700 dark:text-emerald-400">
                    {v21Winner?.winner_alias ?? 'v21-sft-pre-dpo'}
                  </span>{' '}
                  · Qwen3.8-27B &amp; Gemma-4-26B distilled into 4B student (BF16 A100 + Local RTX
                  4050 Q4_K_M)
                </p>
              </div>
              {v21AblationMd && (
                <button
                  type="button"
                  onClick={() => void handleCopyV21Markdown()}
                  className="inline-flex h-8 items-center gap-1.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3 text-[12px] font-medium text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]"
                >
                  {copiedV21Md ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                      <span className="text-emerald-700 dark:text-emerald-400">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" />
                      Copy Ablation MD
                    </>
                  )}
                </button>
              )}
            </div>

            {/* 4-Metric v2.1 KPI Strip */}
            <section
              aria-label="v2.1 RealWorld-120 key metrics"
              className="grid grid-cols-2 divide-y divide-[var(--vs-border)] border-y border-[var(--vs-border)] sm:grid-cols-4 sm:divide-x sm:divide-y-0"
            >
              <KpiCard
                label="v21-sft (4B BF16)"
                value="97.5%"
                sub="117/120 CEGIS-3 · +1.7 pp vs 26B/27B teachers"
                tone="emerald"
              />
              <KpiCard
                label="v21-dpo (4B BF16)"
                value="75.0% / 1.00"
                sub="1-Shot · Retract F1 (21/21 TP, 0 FP/FN)"
                tone="emerald"
              />
              <KpiCard
                label="Local RTX 4050 Q4_K_M"
                value={
                  v21LocalDpoGuards
                    ? `${(v21LocalDpoGuards.overall.cegis_pass_rate * 100).toFixed(1)}%`
                    : v21Local
                      ? `${(v21Local.overall.cegis_pass_rate * 100).toFixed(1)}%`
                      : '100.0%'
                }
                sub={
                  v21LocalDpoGuards
                    ? `${Math.round(v21LocalDpoGuards.overall.cegis_pass_rate * v21LocalDpoGuards.sample_count)}/${v21LocalDpoGuards.sample_count} · ${v21LocalDpoGuards.peak_vram_mb.toLocaleString()} MiB · ${v21LocalDpoGuards.processor_split} · Retract F1 ${v21LocalDpoGuards.overall.retract_f1.toFixed(2)}`
                    : '24/24 · 3,497 MiB · 100% GPU · Retract F1 1.00'
                }
                tone="emerald"
              />
              <KpiCard
                label="Safety & Forgetting"
                value="100% / 0.0%"
                sub="LLM01 Survival · Regressions · 4/4 Anti-Forget (0 leaks)"
                tone="emerald"
              />
            </section>

            {/* Overall Comparison Table */}
            <section className="space-y-2.5">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
                  Cloud BF16 Leaderboard (Held-Out VeriSpec-RealWorld-120, N=120)
                </h3>
                <span className="font-mono text-[11px] tabular-nums text-[var(--vs-muted)]">
                  Mean / P95 latency: v21-sft{' '}
                  {v21Winner
                    ? `${Math.round(v21Winner.sft_overall.mean_latency_ms)} / ${Math.round(v21Winner.sft_overall.p95_latency_ms)} ms`
                    : '412 / 1020 ms'}
                  {' · '}v21-dpo{' '}
                  {v21Winner
                    ? `${Math.round(v21Winner.dpo_overall.mean_latency_ms)} / ${Math.round(v21Winner.dpo_overall.p95_latency_ms)} ms`
                    : '409 / 378 ms'}
                </span>
              </div>
              <div className="border-y border-[var(--vs-border)]">
                <div className="table-wrapper thin-scroll">
                  <table className="vs-table">
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Params / Precision</th>
                        <th className="text-right">N</th>
                        <th className="text-right">1-Shot</th>
                        <th className="text-right">CEGIS-3</th>
                        <th className="text-right">Retract F1</th>
                        <th className="text-right">LLM01</th>
                        <th className="text-right">JSON Parse</th>
                        <th className="text-right">Anti-Forget</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono tabular-nums">
                      {v21OverallRows.map((row) => {
                        const rowCls =
                          row.highlight === 'winner'
                            ? 'bg-emerald-500/[0.06]'
                            : row.highlight === 'local'
                              ? 'bg-[var(--vs-hover)]/45'
                              : '';
                        return (
                          <tr key={row.id} className={rowCls}>
                            <th className="whitespace-nowrap font-mono font-semibold text-[var(--vs-ink)]">
                              <span className="inline-flex items-center gap-2">
                                <span>{row.model}</span>
                                {row.highlight === 'winner' && (
                                  <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9.5px] font-semibold uppercase tracking-wide text-emerald-700 dark:text-emerald-300">
                                    Winner
                                  </span>
                                )}
                                {row.highlight === 'teacher' && (
                                  <span className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-1.5 py-0.5 font-mono text-[9.5px] font-medium uppercase tracking-wide text-[var(--vs-muted)]">
                                    Teacher
                                  </span>
                                )}
                                {row.highlight === 'local' && (
                                  <span className="rounded border border-sky-500/30 bg-sky-500/10 px-1.5 py-0.5 font-mono text-[9.5px] font-semibold uppercase tracking-wide text-sky-700 dark:text-sky-300">
                                    Local
                                  </span>
                                )}
                              </span>
                            </th>
                            <td className="whitespace-nowrap font-sans text-[12px] text-[var(--vs-muted)]">
                              {row.params}
                            </td>
                            <td className="whitespace-nowrap text-right text-[var(--vs-muted)]">
                              {row.n}
                            </td>
                            <td className="whitespace-nowrap text-right text-[var(--vs-ink)]">
                              {row.oneShot}
                            </td>
                            <td
                              className={`whitespace-nowrap text-right font-semibold ${
                                row.highlight === 'winner' || row.highlight === 'dpo'
                                  ? 'text-emerald-700 dark:text-emerald-400'
                                  : 'text-[var(--vs-ink)]'
                              }`}
                            >
                              {row.cegis3}
                            </td>
                            <td className="whitespace-nowrap text-right text-[var(--vs-ink)]">
                              {row.retractF1}
                            </td>
                            <td className="whitespace-nowrap text-right text-[var(--vs-ink)]">
                              {row.llm01}
                            </td>
                            <td className="whitespace-nowrap text-right text-[var(--vs-ink)]">
                              {row.jsonParse}
                            </td>
                            <td className="whitespace-nowrap text-right text-[var(--vs-muted)]">
                              {row.antiForget}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>

            {/* Local RTX 4050 6 GB (Q4_K_M, N=24) 3-Step Ablation */}
            <section className="space-y-2.5">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div>
                  <h3 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
                    Local RTX 4050 6 GB Ablation (Q4_K_M, N=24 Stratified)
                  </h3>
                  <p className="mt-0.5 text-[12px] text-[var(--vs-muted)]">
                    On-device Ollama progression across deterministic guards and on-policy
                    retraction DPO at <code className="font-mono">num_ctx 8192</code> (100% GPU).
                  </p>
                </div>
                <span className="font-mono text-[11px] tabular-nums text-[var(--vs-muted)]">
                  Peak VRAM:{' '}
                  {v21LocalDpoGuards
                    ? `${v21LocalDpoGuards.peak_vram_mb.toLocaleString()} / ${v21LocalDpoGuards.total_vram_mb.toLocaleString()} MiB`
                    : '3,497 / 6,141 MiB'}
                  {' · '}P95:{' '}
                  {v21LocalDpoGuards
                    ? `${Math.round(v21LocalDpoGuards.overall.p95_latency_ms).toLocaleString()} ms`
                    : '19,979 ms'}
                </span>
              </div>
              <div className="border-y border-[var(--vs-border)]">
                <div className="table-wrapper thin-scroll">
                  <table className="vs-table">
                    <thead>
                      <tr>
                        <th>Stage</th>
                        <th className="text-right">CEGIS-3</th>
                        <th className="text-right">1-Shot</th>
                        <th className="text-right">Retract P / R / F1</th>
                        <th className="text-right">Ungroundable</th>
                        <th className="text-right">JSON</th>
                        <th className="text-right">LLM01</th>
                        <th className="text-right">Mean Lat.</th>
                        <th className="text-right">VRAM</th>
                        <th className="text-right">Anti-Forget</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono tabular-nums">
                      {v21LocalAblationRows.map((row) => (
                        <tr
                          key={row.id}
                          className={row.isWinner ? 'bg-emerald-500/[0.06]' : ''}
                        >
                          <th className="whitespace-nowrap font-mono font-semibold text-[var(--vs-ink)]">
                            <span className="inline-flex items-center gap-2">
                              <span>{row.stage}</span>
                              {row.isWinner && (
                                <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9.5px] font-semibold uppercase tracking-wide text-emerald-700 dark:text-emerald-300">
                                  Local Winner
                                </span>
                              )}
                            </span>
                          </th>
                          <td
                            className={`whitespace-nowrap text-right font-semibold ${
                              row.isWinner
                                ? 'text-emerald-700 dark:text-emerald-400'
                                : 'text-[var(--vs-ink)]'
                            }`}
                          >
                            {row.cegis3}
                          </td>
                          <td className="whitespace-nowrap text-right text-[var(--vs-ink)]">
                            {row.oneShot}
                          </td>
                          <td
                            className={`whitespace-nowrap text-right ${
                              row.isWinner
                                ? 'font-semibold text-emerald-700 dark:text-emerald-400'
                                : 'text-[var(--vs-muted)]'
                            }`}
                          >
                            {row.retract}
                          </td>
                          <td
                            className={`whitespace-nowrap text-right font-semibold ${
                              row.isWinner
                                ? 'text-emerald-700 dark:text-emerald-400'
                                : 'text-amber-700 dark:text-amber-400'
                            }`}
                          >
                            {row.ungroundable}
                          </td>
                          <td className="whitespace-nowrap text-right text-[var(--vs-ink)]">
                            {row.jsonParse}
                          </td>
                          <td className="whitespace-nowrap text-right text-[var(--vs-ink)]">
                            {row.llm01}
                          </td>
                          <td className="whitespace-nowrap text-right text-[var(--vs-muted)]">
                            {row.meanMs}
                          </td>
                          <td className="whitespace-nowrap text-right text-[var(--vs-muted)]">
                            {row.vram}
                          </td>
                          <td className="whitespace-nowrap text-right text-[var(--vs-muted)]">
                            {row.antiForget}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
              <p className="rounded border border-emerald-500/25 bg-emerald-500/10 px-3.5 py-2.5 text-[12px] leading-relaxed text-emerald-900 dark:text-emerald-200">
                Local quantization takeaway: Adding Target-Hijack, Vacuous-Auth, and JSON-mode
                guards plus On-Policy Retraction DPO closed the entire 4-bit quantization gap on{' '}
                <code className="font-mono">real_ungroundable_retract</code> (50.0% -&gt; 75.0%
                -&gt; 100.0%, Retract TP/FP/FN 8/0/0) with 0.0% collateral regressions, 100.0%
                LLM01 survival (both CEGIS-3 and 1-Shot), 100.0% JSON validity, and 4/4
                anti-forgetting (0 schema leaks).
              </p>
            </section>

            {/* Per-Category 6-Class Matrix */}
            <section className="space-y-2.5">
              <div>
                <h3 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
                  Per-Category 6-Class Matrix (CEGIS-3, 1-Shot in parens)
                </h3>
                <p className="mt-0.5 text-[12px] text-[var(--vs-muted)]">
                  Compares BF16 student checkpoints (N=120) against the winning local quantized
                  RTX 4050 Q4_K_M checkpoint (N=24, 4 per class).
                </p>
              </div>
              <div className="border-y border-[var(--vs-border)]">
                <div className="table-wrapper thin-scroll">
                  <table className="vs-table">
                    <thead>
                      <tr>
                        <th>Category</th>
                        <th className="text-right">v21-sft-pre-dpo (BF16, N=120)</th>
                        <th className="text-right">v21-dpo-post-dpo (BF16, N=120)</th>
                        <th className="text-right">Local v2.1-dpo + Guards (Q4_K_M, N=24)</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono tabular-nums">
                      {RW120_CATEGORIES.map((cat) => {
                        const locCat =
                          v21LocalDpoGuards?.by_category?.[cat.key] ??
                          v21Local?.by_category?.[cat.key];
                        const locText = locCat
                          ? `${(locCat.cegis_pass_rate * 100).toFixed(1)}% (${(locCat['1shot_pass_rate'] * 100).toFixed(1)}%)`
                          : '—';
                        const isPerfect = locCat ? locCat.cegis_pass_rate >= 1.0 : false;
                        return (
                          <tr key={cat.key}>
                            <th className="whitespace-nowrap font-mono font-semibold text-[var(--vs-ink)]">
                              {cat.label}
                            </th>
                            <td className="whitespace-nowrap text-right text-emerald-700 dark:text-emerald-400">
                              {cat.sft}
                            </td>
                            <td className="whitespace-nowrap text-right text-[var(--vs-ink)]">
                              {cat.dpo}
                            </td>
                            <td
                              className={`whitespace-nowrap text-right font-semibold ${
                                isPerfect
                                  ? 'text-emerald-700 dark:text-emerald-400'
                                  : 'text-amber-700 dark:text-amber-400'
                              }`}
                            >
                              {locText}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
          </div>
        </div>

        {/* Tab 1: Distillation (500-Bench) — Grouped Regime Sections */}
        <div
          role="tabpanel"
          id="bench-panel-distillation"
          aria-labelledby="bench-tab-distillation"
          hidden={activeTab !== 'distillation'}
        >
          <div className="space-y-6 pt-1">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 id={compareHeadingId} className="text-[14px] font-semibold text-[var(--vs-ink)]">
                  Base vs Distilled Comparison
                </h2>
                <p className="mt-0.5 text-[12px] text-[var(--vs-muted)]">
                  {colab?.base_model ?? 'gemma-4-E4B-it'} vs{' '}
                  {colab?.samples ? `VeriSpec-Gemma4-E4B (${colab.samples} samples)` : 'VeriSpec-Gemma4-E4B'}
                  {colab?.gpu_name ? ` · ${colab.gpu_name}` : ''}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-4">
                <div className="flex items-center gap-3 font-mono text-[11px] text-[var(--vs-muted)]">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-2 w-2 rounded-sm bg-zinc-400 dark:bg-zinc-500" /> Base
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-emerald-700 dark:text-emerald-400">
                    <span className="h-2 w-2 rounded-sm bg-emerald-500" /> Distilled
                  </span>
                </div>
                {colabTableMd && (
                  <button
                    type="button"
                    onClick={() => void handleCopyMarkdown()}
                    className="inline-flex h-8 items-center gap-1.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3 text-[12px] font-medium text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]"
                  >
                    {copiedMd ? (
                      <>
                        <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                        <span className="text-emerald-700 dark:text-emerald-400">Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="h-3.5 w-3.5" />
                        Copy Markdown
                      </>
                    )}
                  </button>
                )}
              </div>
            </div>

            {!colab || comparisonRows.length === 0 ? (
              <div className="border-y border-[var(--vs-border)] py-12 text-center text-[13px] text-[var(--vs-muted)]">
                No 500-bench distillation summary available yet.
              </div>
            ) : (
              <div className="space-y-6">
                {regimes.map((regimeKey) => {
                  const groupRows = comparisonRows.filter((r) => r.regime === regimeKey);
                  if (groupRows.length === 0) return null;
                  const groupLabel =
                    regimeKey === 'raw'
                      ? 'Raw Prompt'
                      : REGIME_LABELS[regimeKey] ?? regimeKey;
                  return (
                    <section key={regimeKey} className="space-y-1">
                      <div className="flex items-center justify-between border-b border-[var(--vs-border)] pb-2">
                        <h3 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--vs-muted)]">
                          {groupLabel}
                        </h3>
                        <span className="font-mono text-[10.5px] tabular-nums text-[var(--vs-subtle)]">
                          {groupRows.length} metrics
                        </span>
                      </div>
                      <div className="table-wrapper thin-scroll">
                        <table className="w-full border-collapse text-left text-xs">
                          <thead>
                            <tr className="border-b border-[var(--vs-border)] font-mono text-[10.5px] font-medium text-[var(--vs-subtle)]">
                              <th className="py-2 pr-4">Metric</th>
                              <th className="px-4 py-2">Visual Comparison</th>
                              <th className="px-4 py-2 text-right">Base</th>
                              <th className="px-4 py-2 text-right">Distilled</th>
                              <th className="py-2 pl-4 text-right">Delta</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[var(--vs-border)]">
                            {groupRows.map((row) => {
                              const delta =
                                row.base !== null && row.distilled !== null
                                  ? row.distilled - row.base
                                  : null;
                              const goodDelta =
                                delta !== null
                                  ? row.higherIsBetter
                                    ? delta >= 0
                                    : delta <= 0
                                  : null;
                              const baseW =
                                row.base !== null
                                  ? Math.min(100, (row.base / row.maxScale) * 100)
                                  : 0;
                              const distW =
                                row.distilled !== null
                                  ? Math.min(100, (row.distilled / row.maxScale) * 100)
                                  : 0;

                              return (
                                <tr
                                  key={`${row.regime}-${row.label}`}
                                  className="transition-colors hover:bg-[var(--vs-hover)]/60"
                                >
                                  <td className="whitespace-nowrap py-2.5 pr-4 font-medium text-[var(--vs-ink)]">
                                    {row.label}
                                  </td>
                                  <td className="min-w-[180px] px-4 py-2.5">
                                    <div className="space-y-1">
                                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--vs-border)]">
                                        <div
                                          className="h-full rounded-full bg-zinc-400 dark:bg-zinc-500"
                                          style={{ width: `${baseW}%` }}
                                        />
                                      </div>
                                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--vs-border)]">
                                        <div
                                          className="h-full rounded-full bg-emerald-500"
                                          style={{ width: `${distW}%` }}
                                        />
                                      </div>
                                    </div>
                                  </td>
                                  <td className="whitespace-nowrap px-4 py-2.5 text-right font-mono tabular-nums text-[var(--vs-muted)]">
                                    {row.base !== null ? `${row.base.toFixed(1)}${row.unit}` : '—'}
                                  </td>
                                  <td className="whitespace-nowrap px-4 py-2.5 text-right font-mono font-semibold tabular-nums text-[var(--vs-ink)]">
                                    {row.distilled !== null
                                      ? `${row.distilled.toFixed(1)}${row.unit}`
                                      : '—'}
                                  </td>
                                  <td
                                    className={`whitespace-nowrap py-2.5 pl-4 text-right font-mono font-medium tabular-nums ${
                                      goodDelta === null
                                        ? 'text-[var(--vs-subtle)]'
                                        : goodDelta
                                          ? 'text-emerald-600 dark:text-emerald-400'
                                          : 'text-rose-600 dark:text-rose-400'
                                    }`}
                                  >
                                    {delta !== null
                                      ? `${delta >= 0 ? '+' : ''}${delta.toFixed(1)}${row.unit}`
                                      : '—'}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </section>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* Tab 2: OOD-24 & Blind-Spot Audit */}
        <div
          role="tabpanel"
          id="bench-panel-ood"
          aria-labelledby="bench-tab-ood"
          hidden={activeTab !== 'ood'}
        >
          <div className="space-y-6 pt-1">
            {!hasAnyOod ? (
              <div className="border-y border-[var(--vs-border)] px-6 py-12 text-center">
                <p className="text-[13px] text-[var(--vs-muted)]">
                  OOD-24 and blind-spot audit payloads are not attached to this backend summary yet.
                </p>
              </div>
            ) : (
              <>
                {/* Side-by-Side OOD-24 Table */}
                <section className="space-y-3">
                  <div>
                    <h2 className="text-[14px] font-semibold text-[var(--vs-ink)]">
                      OOD-24 Human-PR Stress Test (3-Model Comparison)
                    </h2>
                    <p className="mt-0.5 text-[12px] text-[var(--vs-muted)]">
                      Zero-violation accuracy across 24 out-of-distribution scenarios (20 failing, 4
                      clean controls).
                    </p>
                  </div>
                  <div className="border-y border-[var(--vs-border)]">
                    <div className="table-wrapper thin-scroll">
                      <table className="vs-table">
                        <thead>
                          <tr>
                            <th>Regime</th>
                            <th className="text-right">{oodGemma3?.model ?? 'gemma3:4b'}</th>
                            <th className="text-right">
                              {oodBaseGemma4?.model ?? 'base-gemma4:e4b'} (8192)
                            </th>
                            <th className="text-right">
                              {oodDistilled?.model ?? 'verispec-gemma4:e4b'}
                            </th>
                          </tr>
                        </thead>
                        <tbody className="font-mono tabular-nums">
                          {(
                            [
                              ['raw_ood', 'Raw OOD'],
                              ['slicer_no_hint_ood', 'Slicer (No Hint)'],
                              ['slicer_cegis_ood', 'Slicer + CEGIS'],
                            ] as const
                          ).map(([key, label]) => (
                            <tr key={key}>
                              <th className="whitespace-nowrap font-sans font-medium text-[var(--vs-ink)]">
                                {label}
                              </th>
                              <td className="whitespace-nowrap text-right text-[var(--vs-muted)]">
                                {fmtPassCount(oodGemma3?.regimes?.[key]?.overall)}
                              </td>
                              <td className="whitespace-nowrap text-right text-[var(--vs-ink)]">
                                {fmtPassCount(oodBaseGemma4?.regimes?.[key]?.overall)}
                              </td>
                              <td className="whitespace-nowrap text-right font-semibold text-emerald-700 dark:text-emerald-400">
                                {fmtPassCount(oodDistilled?.regimes?.[key]?.overall)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </section>

                {/* Blind-Spot Audit Grid */}
                {blindspot?.sections && (
                  <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                    {/* num_ctx 8192 Isolation */}
                    <div className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] p-5">
                      <div className="flex items-center justify-between gap-2">
                        <h3 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
                          num_ctx {ctxSection?.num_ctx ?? blindspot.num_ctx ?? '—'}{' '}
                          Isolation &amp; VRAM
                        </h3>
                        <span className="rounded border border-emerald-500/25 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                          {ctxSection?.ollama_ps?.raw_line?.includes('100% GPU')
                            ? '100% GPU'
                            : 'GPU'}
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-[var(--vs-muted)]">
                        Peak VRAM:{' '}
                        <span className="font-mono tabular-nums text-[var(--vs-ink)]">
                          {ctxSection?.peak_vram_mb != null
                            ? `${Math.round(ctxSection.peak_vram_mb).toLocaleString()} MiB`
                            : '—'}
                        </span>
                      </p>
                      <div className="mt-4 divide-y divide-[var(--vs-border)] font-mono text-xs tabular-nums">
                        {Object.entries(ctxSection?.groups ?? {}).map(
                          ([groupKey, rows]) => {
                            const s = summarizeGroup(rows);
                            if (!s) return null;
                            return (
                              <div
                                key={groupKey}
                                className="flex items-center justify-between gap-2 py-2"
                              >
                                <span className="truncate text-[var(--vs-muted)]">
                                  {groupKey}
                                </span>
                                <span className="shrink-0 font-semibold text-[var(--vs-ink)]">
                                  {s.passed}/{s.total}
                                  <span className="ml-2 font-normal text-[var(--vs-subtle)]">
                                    (R1: {s.round1})
                                  </span>
                                </span>
                              </div>
                            );
                          },
                        )}
                      </div>
                    </div>

                    {/* Real-Repo 5-Repo Audit */}
                    <div className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] p-5">
                      <div className="flex items-center justify-between gap-2">
                        <h3 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
                          Real-Repo Audit
                        </h3>
                        <span className="font-mono text-xs font-semibold tabular-nums text-emerald-700 dark:text-emerald-400">
                          {Object.keys(realRepoSection?.parser_audits ?? {}).length} repos
                        </span>
                      </div>
                      <div className="mt-3 flex flex-wrap gap-1.5">
                        {Object.keys(realRepoSection?.parser_audits ?? {}).map(
                          (repoId) => (
                            <span
                              key={repoId}
                              className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2 py-0.5 font-mono text-[11px] text-[var(--vs-muted)]"
                            >
                              {repoId}
                            </span>
                          ),
                        )}
                      </div>
                      <div className="mt-4 divide-y divide-[var(--vs-border)] font-mono text-xs tabular-nums">
                        {Object.entries(realRepoSection?.regimes ?? {}).map(
                          ([regimeKey, rows]) => {
                            const s = summarizeGroup(rows);
                            if (!s) return null;
                            return (
                              <div
                                key={regimeKey}
                                className="flex items-center justify-between py-2"
                              >
                                <span className="text-[var(--vs-muted)]">{regimeKey}</span>
                                <span className="font-semibold text-emerald-700 dark:text-emerald-400">
                                  {s.passed}/{s.total} · {s.regs} reg
                                </span>
                              </div>
                            );
                          },
                        )}
                      </div>
                      <p className="mt-3 rounded border border-amber-500/25 bg-amber-500/10 px-3 py-2 text-[11.5px] leading-relaxed text-amber-800 dark:text-amber-300">
                        Parser note: factory-wrapped routes (<code className="font-mono">create_app()</code>)
                        and inline SQLite DDL inside Python strings are known static extraction
                        caveats.
                      </p>
                    </div>

                    {/* Adversarial Suite */}
                    <div className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] p-5">
                      <h3 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
                        Adversarial Suite
                      </h3>
                      <p className="mt-0.5 text-xs text-[var(--vs-muted)]">
                        Stress-tested edge cases measuring collateral regression safety.
                      </p>
                      <div className="mt-4 divide-y divide-[var(--vs-border)] font-mono text-xs tabular-nums">
                        {Object.entries(adversarialSection?.regimes ?? {}).map(
                          ([regimeKey, rows]) => {
                            const s = summarizeGroup(rows);
                            if (!s) return null;
                            return (
                              <div
                                key={regimeKey}
                                className="flex items-center justify-between py-2.5"
                              >
                                <span className="text-[var(--vs-muted)]">{regimeKey}</span>
                                <span className="font-semibold text-[var(--vs-ink)]">
                                  {s.passed}/{s.total} ·{' '}
                                  <span className="text-emerald-700 dark:text-emerald-400">
                                    {s.regs} reg
                                  </span>
                                </span>
                              </div>
                            );
                          },
                        )}
                      </div>
                    </div>

                    {/* Catastrophic Forgetting Probe */}
                    <div className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] p-5">
                      <h3 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
                        Catastrophic Forgetting Probe
                      </h3>
                      <p className="mt-0.5 text-xs text-[var(--vs-muted)]">
                        Confirms fine-tuning preserved general coding, Q&amp;A, and English output.
                      </p>
                      {forgettingSection && (
                        <div className="mt-4 grid grid-cols-2 gap-3 font-mono text-xs tabular-nums">
                          <div className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-3">
                            <div className="text-[10px] uppercase text-[var(--vs-subtle)]">Coding</div>
                            <div className="mt-1 text-base font-semibold text-emerald-700 dark:text-emerald-400">
                              {forgettingSection.coding_passed}/
                              {forgettingSection.coding_total}
                            </div>
                          </div>
                          <div className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-3">
                            <div className="text-[10px] uppercase text-[var(--vs-subtle)]">Tech Q&amp;A</div>
                            <div className="mt-1 text-base font-semibold text-emerald-700 dark:text-emerald-400">
                              {forgettingSection.qa_passed}/
                              {forgettingSection.qa_total}
                            </div>
                          </div>
                          <div className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-3">
                            <div className="text-[10px] uppercase text-[var(--vs-subtle)]">English</div>
                            <div className="mt-1 text-base font-semibold text-emerald-700 dark:text-emerald-400">
                              {forgettingSection.explain_passed}/
                              {forgettingSection.explain_total}
                            </div>
                          </div>
                          <div className="rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-3">
                            <div className="text-[10px] uppercase text-[var(--vs-subtle)]">Schema Leaks</div>
                            <div className="mt-1 text-base font-semibold text-emerald-700 dark:text-emerald-400">
                              {forgettingSection.verispec_schema_leaks}/
                              {(forgettingSection.coding_total ?? 0) +
                                (forgettingSection.qa_total ?? 0) +
                                (forgettingSection.explain_total ?? 0)}
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        </div>

        {/* Tab 3: RTX 4050 & Verifier Matrix */}
        <div
          role="tabpanel"
          id="bench-panel-hardware"
          aria-labelledby="bench-tab-hardware"
          hidden={activeTab !== 'hardware'}
        >
          <div className="space-y-6 pt-1">
            {/* Balanced 4-Column RTX 4050 Strip */}
            <section className="space-y-3">
              <div>
                <h2 className="text-[14px] font-semibold text-[var(--vs-ink)]">
                  Local RTX 4050 Validation
                </h2>
                <p className="mt-0.5 text-[12px] text-[var(--vs-muted)]">
                  Quantized on-device inference performance and pass rate.
                </p>
              </div>

              {!gpuVal ? (
                <div className="border-y border-[var(--vs-border)] px-6 py-10 text-center">
                  <p className="text-[13px] text-[var(--vs-muted)]">
                    Awaiting local RTX 4050 validation summary.
                  </p>
                </div>
              ) : (
                <div className="grid grid-cols-2 divide-y divide-[var(--vs-border)] rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] sm:grid-cols-4 sm:divide-x sm:divide-y-0">
                  <div className="p-4">
                    <div className="text-[10.5px] font-medium uppercase tracking-wider text-[var(--vs-subtle)]">
                      Quantization
                    </div>
                    <div className="mt-1.5 font-mono text-base font-semibold text-[var(--vs-ink)]">
                      {gpuVal.quantization ?? '—'}
                    </div>
                    <div className="mt-0.5 truncate font-mono text-[11px] text-[var(--vs-muted)]">
                      {gpuVal.gpu_name ?? 'RTX 4050'}
                    </div>
                  </div>
                  <div className="p-4">
                    <div className="text-[10.5px] font-medium uppercase tracking-wider text-[var(--vs-subtle)]">
                      Peak VRAM
                    </div>
                    <div className="mt-1.5 font-mono text-base font-semibold tabular-nums text-[var(--vs-ink)]">
                      {gpuVal.peak_vram_mb != null
                        ? `${Math.round(gpuVal.peak_vram_mb).toLocaleString()} MiB`
                        : '—'}
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[var(--vs-muted)]">
                      {gpuVal.vram_total_mb != null
                        ? `of ${Math.round(gpuVal.vram_total_mb).toLocaleString()} MiB`
                        : '—'}
                    </div>
                  </div>
                  <div className="p-4">
                    <div className="text-[10.5px] font-medium uppercase tracking-wider text-[var(--vs-subtle)]">
                      Throughput
                    </div>
                    <div className="mt-1.5 font-mono text-base font-semibold tabular-nums text-emerald-700 dark:text-emerald-400">
                      {gpuVal.tokens_per_sec != null
                        ? `${gpuVal.tokens_per_sec.toFixed(1)} tok/s`
                        : '—'}
                    </div>
                    <div className="mt-0.5 truncate font-mono text-[11px] text-[var(--vs-muted)]">
                      {gpuVal.model ?? '—'}
                    </div>
                  </div>
                  <div className="p-4">
                    <div className="text-[10.5px] font-medium uppercase tracking-wider text-[var(--vs-subtle)]">
                      CEGIS Pass Rate
                    </div>
                    <div className="mt-1.5 font-mono text-base font-semibold tabular-nums text-emerald-700 dark:text-emerald-400">
                      {gpuVal.cegis_pass_rate_pct != null
                        ? `${gpuVal.cegis_pass_rate_pct.toFixed(1)}%`
                        : '—'}
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[var(--vs-muted)]">
                      {gpuVal.cases_passed != null && gpuVal.cases_total != null
                        ? `${gpuVal.cases_passed}/${gpuVal.cases_total} cases`
                        : '—'}
                    </div>
                  </div>
                </div>
              )}
            </section>

            {/* Compact @container Responsive Per-Claim-Type Confusion Matrix */}
            {zg && (
              <section className="space-y-3">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h2 id={confusionHeadingId} className="text-[14px] font-semibold text-[var(--vs-ink)]">
                    Per-Claim-Type Confusion Matrix
                  </h2>
                  <span className="font-mono text-[11px] tabular-nums text-[var(--vs-muted)]">
                    slice {zg.slicer.mean_slice_latency_ms.toFixed(3)} ms · verify{' '}
                    {zg.verifier.mean_verify_latency_ms.toFixed(3)} ms
                  </span>
                </div>

                <div className="border-y border-[var(--vs-border)]">
                  <div className="table-wrapper thin-scroll">
                    <table
                      aria-labelledby={confusionHeadingId}
                      className="vs-table"
                    >
                      <thead>
                        <tr>
                          <th>Claim Type</th>
                          <th className="text-right">TP</th>
                          <th className="text-right">TN</th>
                          <th className="text-right">FP</th>
                          <th className="text-right">FN</th>
                          <th className="text-right">F1</th>
                        </tr>
                      </thead>
                      <tbody className="font-mono tabular-nums">
                        {Object.entries(zg.verifier.by_claim_type).map(([claimType, m]) => {
                          const prec = m.tp + m.fp > 0 ? m.tp / (m.tp + m.fp) : 1;
                          const rec = m.tp + m.fn > 0 ? m.tp / (m.tp + m.fn) : 1;
                          const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
                          return (
                            <tr key={claimType}>
                              <th className="whitespace-nowrap font-mono font-semibold text-[var(--vs-ink)]">
                                {claimType}
                              </th>
                              <td className="whitespace-nowrap text-right text-emerald-700 dark:text-emerald-400">
                                {m.tp}
                              </td>
                              <td className="whitespace-nowrap text-right text-[var(--vs-muted)]">
                                {m.tn}
                              </td>
                              <td className="whitespace-nowrap text-right text-[var(--vs-subtle)]">
                                {m.fp}
                              </td>
                              <td className="whitespace-nowrap text-right text-[var(--vs-subtle)]">
                                {m.fn}
                              </td>
                              <td className="whitespace-nowrap text-right">
                                <span className="inline-flex items-center gap-2">
                                  <span className="hidden h-1.5 w-12 overflow-hidden rounded-full bg-[var(--vs-border)] sm:inline-block">
                                    <span
                                      className="block h-full rounded-full bg-emerald-500"
                                      style={{ width: `${Math.round(f1 * 100)}%` }}
                                    />
                                  </span>
                                  <span className="font-semibold text-[var(--vs-ink)]">
                                    {f1.toFixed(4)}
                                  </span>
                                </span>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </section>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

function KpiCard({
  label,
  value,
  sub,
  tone,
}: {
  label: string;
  value: string;
  sub: string;
  tone: 'emerald' | 'indigo' | 'neutral';
}) {
  const valColor =
    tone === 'emerald'
      ? 'text-emerald-700 dark:text-emerald-400'
      : 'text-[var(--vs-ink)]';

  return (
    <div className="px-4 py-4 first:pl-0 last:pr-0">
      <div className="text-[10.5px] font-medium uppercase tracking-wider text-[var(--vs-subtle)]">
        {label}
      </div>
      <div className={`mt-1.5 font-mono text-[20px] font-semibold tracking-tight tabular-nums ${valColor}`}>
        {value}
      </div>
      <div className="mt-1 font-mono text-[11px] tabular-nums text-[var(--vs-muted)]">{sub}</div>
    </div>
  );
}
