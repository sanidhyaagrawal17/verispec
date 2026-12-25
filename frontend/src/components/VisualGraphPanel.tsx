import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { ArrowUpRight, Box, X } from 'lucide-react';
import type {
  Claim,
  Counterexample,
  RiskFactNode,
  RiskGraphEdge,
  RiskOverviewResponse,
  SlicedContext,
  ThemeMode,
} from '../types';
import { ContextCone3D } from './ContextCone3D';

export interface VisualGraphPanelProps {
  theme: ThemeMode;
  claims: Claim[];
  counterexamples: Counterexample[];
  slicedContext: SlicedContext | null;
  riskOverview: RiskOverviewResponse | null;
  onJumpToLocation: (filePath: string, line: number) => void;
}

type NodeStatus = 'violated' | 'verified' | 'neutral';

interface FlowClaimNode {
  id: string;
  title: string;
  target: string;
  status: NodeStatus;
  file: string | null;
  line: number | null;
  detail: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

interface FlowSymbolNode {
  id: string;
  label: string;
  location: string;
  status: NodeStatus;
  file: string | null;
  line: number | null;
  detail: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

interface FlowEdge {
  source: FlowClaimNode;
  target: FlowSymbolNode;
  status: NodeStatus;
}

function normalizeStatus(status: string): NodeStatus {
  const s = status.toLowerCase();
  if (s.includes('fail') || s.includes('violat') || s.includes('error') || s.includes('conflict')) {
    return 'violated';
  }
  if (s.includes('pass') || s.includes('verif') || s.includes('ok') || s.includes('valid')) {
    return 'verified';
  }
  return 'neutral';
}

function statusRank(status: NodeStatus): number {
  if (status === 'violated') return 0;
  if (status === 'verified') return 1;
  return 2;
}

function formatLocation(file: string | null, line: number | null, fallback = ''): string {
  if (!file) return fallback;
  return line && line > 0 ? `${file}:${line}` : file;
}

export function VisualGraphPanel({
  theme,
  claims,
  counterexamples,
  slicedContext,
  riskOverview,
  onJumpToLocation,
}: VisualGraphPanelProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const coneTitleId = useId();
  const [coneOpen, setConeOpen] = useState(false);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);

  const openConeDialog = () => {
    setConeOpen(true);
    dialogRef.current?.showModal();
  };

  const closeConeDialog = () => {
    dialogRef.current?.close();
    setConeOpen(false);
  };

  // Safari light-dismiss fallback for <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (typeof HTMLDialogElement === 'undefined' || 'closedBy' in HTMLDialogElement.prototype) {
      return;
    }
    const handleClick = (e: MouseEvent) => {
      if (e.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        e.clientX >= rect.left &&
        e.clientX <= rect.right &&
        e.clientY >= rect.top &&
        e.clientY <= rect.bottom;
      if (!inside) dialog.close();
    };
    dialog.addEventListener('click', handleClick);
    return () => dialog.removeEventListener('click', handleClick);
  }, []);

  const graph = useMemo(() => {
    const failingByClaim = new Map<string, Counterexample>();
    for (const ce of counterexamples) {
      if (!failingByClaim.has(ce.claim_id)) {
        failingByClaim.set(ce.claim_id, ce);
      }
    }

    const claimNodesRaw: Omit<FlowClaimNode, 'x' | 'y' | 'w' | 'h'>[] = [];
    const symbolNodesRaw: Omit<FlowSymbolNode, 'x' | 'y' | 'w' | 'h'>[] = [];
    const rawEdges: { source: string; target: string; status: NodeStatus }[] = [];

    const hasBackendGraph =
      riskOverview && riskOverview.fact_nodes.length > 0 && riskOverview.graph_edges.length > 0;

    if (hasBackendGraph && riskOverview) {
      const claimMetaMap = new Map(claims.map((c) => [c.claim_id, c]));
      const nodeById = new Map<string, RiskFactNode>();
      for (const fn of riskOverview.fact_nodes) {
        nodeById.set(fn.id, fn);
      }

      const rawClaimFacts = riskOverview.fact_nodes.filter(
        (fn) => fn.kind.toLowerCase() === 'claim',
      );
      const rawSymbolFacts = riskOverview.fact_nodes.filter((fn) => {
        const k = fn.kind.toLowerCase();
        return k !== 'claim' && k !== 'file' && k !== 'source' && k !== 'artifact';
      });

      const claimIdsSet = new Set(rawClaimFacts.map((c) => c.id));
      const symbolIdsSet = new Set(rawSymbolFacts.map((s) => s.id));

      for (const fn of rawClaimFacts) {
        const meta = claimMetaMap.get(fn.id) ?? claimMetaMap.get(fn.label);
        const ce = failingByClaim.get(fn.id) ?? (meta ? failingByClaim.get(meta.claim_id) : undefined);
        const status: NodeStatus = ce ? 'violated' : normalizeStatus(fn.status);
        claimNodesRaw.push({
          id: fn.id,
          title: meta?.claim_id ?? fn.label,
          target: meta?.target || meta?.claim_type || fn.detail || fn.label,
          status,
          file: ce?.file_path ?? fn.file,
          line: ce?.line_start ?? fn.line,
          detail: meta?.text || fn.detail || fn.label,
        });
      }

      for (const fn of rawSymbolFacts) {
        const status = normalizeStatus(fn.status);
        symbolNodesRaw.push({
          id: fn.id,
          label: fn.label,
          location: formatLocation(fn.file, fn.line, fn.kind),
          status,
          file: fn.file,
          line: fn.line,
          detail: fn.detail || fn.label,
        });
      }

      for (const e of riskOverview.graph_edges as RiskGraphEdge[]) {
        if (claimIdsSet.has(e.source) && symbolIdsSet.has(e.target)) {
          const sStatus = normalizeStatus(nodeById.get(e.source)?.status ?? '');
          const tStatus = normalizeStatus(nodeById.get(e.target)?.status ?? '');
          const status: NodeStatus =
            sStatus === 'violated' || tStatus === 'violated'
              ? 'violated'
              : sStatus === 'verified' || tStatus === 'verified'
                ? 'verified'
                : 'neutral';
          rawEdges.push({ source: e.source, target: e.target, status });
        }
      }

      if (rawEdges.length === 0 && claimNodesRaw.length > 0 && symbolNodesRaw.length > 0) {
        claimNodesRaw.forEach((cn, i) => {
          const sym = symbolNodesRaw[i % symbolNodesRaw.length];
          rawEdges.push({
            source: cn.id,
            target: sym.id,
            status: cn.status === 'violated' || sym.status === 'violated' ? 'violated' : cn.status,
          });
        });
      }
    }

    if (claimNodesRaw.length === 0) {
      for (const claim of claims) {
        const ce = failingByClaim.get(claim.claim_id);
        const status: NodeStatus = ce ? 'violated' : 'verified';
        claimNodesRaw.push({
          id: claim.claim_id,
          title: claim.claim_id,
          target: claim.target || claim.claim_type,
          status,
          file: ce?.file_path ?? null,
          line: ce?.line_start ?? null,
          detail: claim.text,
        });

        const symId = `sym:${claim.claim_id}`;
        const symLabel = ce
          ? ce.ground_truth_value
          : claim.target || claim.claim_type.replace(/_/g, ' ');
        symbolNodesRaw.push({
          id: symId,
          label: symLabel,
          location: formatLocation(ce?.file_path ?? null, ce?.line_start ?? null, claim.claim_type),
          status,
          file: ce?.file_path ?? null,
          line: ce?.line_start ?? null,
          detail: ce ? ce.ground_truth_value : claim.text,
        });

        rawEdges.push({
          source: claim.claim_id,
          target: symId,
          status,
        });
      }
    }

    // Sort violated claims FIRST so the fault edge is visible above the fold at scrollTop = 0
    claimNodesRaw.sort((a, b) => statusRank(a.status) - statusRank(b.status));

    const symbolOrderRank = new Map<string, number>();
    rawEdges.forEach((e, idx) => {
      if (e.status === 'violated') {
        symbolOrderRank.set(e.target, Math.min(symbolOrderRank.get(e.target) ?? 999, idx));
      }
    });
    const claimIndexMap = new Map(claimNodesRaw.map((c, i) => [c.id, i]));
    const firstConnectedClaimIdx = new Map<string, number>();
    for (const e of rawEdges) {
      const cIdx = claimIndexMap.get(e.source);
      if (cIdx !== undefined) {
        const prev = firstConnectedClaimIdx.get(e.target);
        if (prev === undefined || cIdx < prev) {
          firstConnectedClaimIdx.set(e.target, cIdx);
        }
      }
    }

    symbolNodesRaw.sort((a, b) => {
      const sDiff = statusRank(a.status) - statusRank(b.status);
      if (sDiff !== 0) return sDiff;
      const aEdge = symbolOrderRank.get(a.id) ?? 999;
      const bEdge = symbolOrderRank.get(b.id) ?? 999;
      if (aEdge !== bEdge) return aEdge - bEdge;
      const aClaim = firstConnectedClaimIdx.get(a.id) ?? 999;
      const bClaim = firstConnectedClaimIdx.get(b.id) ?? 999;
      return aClaim - bClaim;
    });

    // Generous 2-column top-aligned layout with readable >=10.5px typography
    const width = 356;
    const leftX = 4;
    const leftW = 112;
    const rightX = 160;
    const rightW = 192;
    const topY = 28;
    const nodeH = 50;
    const rowGap = 10;

    const placedClaims: FlowClaimNode[] = claimNodesRaw.map((c, idx) => ({
      ...c,
      x: leftX,
      y: topY + idx * (nodeH + rowGap),
      w: leftW,
      h: nodeH,
    }));

    const placedSymbols: FlowSymbolNode[] = symbolNodesRaw.map((s, idx) => ({
      ...s,
      x: rightX,
      y: topY + idx * (nodeH + rowGap),
      w: rightW,
      h: nodeH,
    }));

    const claimMap = new Map(placedClaims.map((c) => [c.id, c]));
    const symbolMap = new Map(placedSymbols.map((s) => [s.id, s]));

    const edges: FlowEdge[] = [];
    for (const e of rawEdges) {
      const s = claimMap.get(e.source);
      const t = symbolMap.get(e.target);
      if (s && t) edges.push({ source: s, target: t, status: e.status });
    }

    const rows = Math.max(placedClaims.length, placedSymbols.length, 1);
    const height = topY + rows * (nodeH + rowGap) + 12;

    return {
      claims: placedClaims,
      symbols: placedSymbols,
      edges,
      width,
      height,
    };
  }, [claims, counterexamples, riskOverview]);

  const selectedNode = useMemo(() => {
    if (!selectedNodeId) return null;
    const c = graph.claims.find((n) => n.id === selectedNodeId);
    if (c) {
      return {
        label: `${c.title} · ${c.target}`,
        file: c.file,
        line: c.line,
        detail: c.detail,
      };
    }
    const s = graph.symbols.find((n) => n.id === selectedNodeId);
    if (s) {
      return {
        label: s.label,
        file: s.file,
        line: s.line,
        detail: s.detail,
      };
    }
    return null;
  }, [graph.claims, graph.symbols, selectedNodeId]);

  const savedPct =
    slicedContext?.token_reduction_pct ?? riskOverview?.tokens_saved_pct ?? 0;

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* Header Token Pruning Meter */}
      <div className="shrink-0 border-b border-[var(--vs-border)] px-3.5 py-2.5">
        <div className="flex items-center justify-between text-[11.5px]">
          <span className="font-medium text-[var(--vs-ink)]">Context pruning</span>
          <span className="font-mono text-[11px] tabular-nums text-emerald-700 dark:text-emerald-400">
            −{savedPct.toFixed(1)}%
            {slicedContext
              ? ` · ${slicedContext.full_token_estimate} → ${slicedContext.sliced_token_estimate} tok`
              : ''}
          </span>
        </div>
        <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--vs-border)]">
          <div
            className="h-full rounded-full bg-emerald-600/85 transition-all dark:bg-emerald-500/85"
            style={{ width: `${Math.max(4, Math.min(100, savedPct))}%` }}
          />
        </div>
      </div>

      {/* Top-Aligned 2-Column Claim -> Verified Symbol SVG */}
      <div className="thin-scroll min-h-0 flex-1 overflow-auto px-2 py-2.5">
        <svg
          viewBox={`0 0 ${graph.width} ${graph.height}`}
          className="w-full select-none"
          role="img"
          aria-label="Top-aligned dependency flow linking PR claims to verified ground-truth symbols"
        >
          {/* Column Headers */}
          <text
            x={6}
            y={15}
            fill="var(--vs-subtle)"
            fontSize="10.5"
            fontWeight={600}
            fontFamily="'JetBrains Mono', ui-monospace, monospace"
            letterSpacing="0.06em"
          >
            PR CLAIMS
          </text>
          <text
            x={162}
            y={15}
            fill="var(--vs-subtle)"
            fontSize="10.5"
            fontWeight={600}
            fontFamily="'JetBrains Mono', ui-monospace, monospace"
            letterSpacing="0.06em"
          >
            VERIFIED SYMBOLS
          </text>

          {/* Curved Bezier Edges */}
          {graph.edges.map((edge, idx) => {
            const x1 = edge.source.x + edge.source.w;
            const y1 = edge.source.y + edge.source.h / 2;
            const x2 = edge.target.x;
            const y2 = edge.target.y + edge.target.h / 2;
            const mx = (x1 + x2) / 2;
            const isViolated = edge.status === 'violated';
            const stroke = isViolated
              ? '#e11d48'
              : edge.status === 'verified'
                ? '#10b981'
                : '#71717a';
            return (
              <path
                key={idx}
                d={`M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`}
                fill="none"
                stroke={stroke}
                strokeWidth={isViolated ? 1.85 : 1.25}
                strokeOpacity={isViolated ? 0.9 : 0.45}
                strokeDasharray={isViolated ? '4 2.5' : undefined}
              />
            );
          })}

          {/* Left Column: PR Claims */}
          {graph.claims.map((node) => {
            const isSelected = node.id === selectedNodeId;
            const isViolated = node.status === 'violated';
            const stroke = isViolated
              ? '#e11d48'
              : node.status === 'verified'
                ? '#10b981'
                : 'var(--vs-border-strong)';
            const dotColor = isViolated
              ? '#e11d48'
              : node.status === 'verified'
                ? '#10b981'
                : '#71717a';

            return (
              <g
                key={node.id}
                transform={`translate(${node.x}, ${node.y})`}
                className="cursor-pointer"
                onClick={() => {
                  setSelectedNodeId(node.id);
                  if (node.file && node.line && node.line > 0) {
                    onJumpToLocation(node.file, node.line);
                  }
                }}
              >
                <rect
                  width={node.w}
                  height={node.h}
                  rx={6}
                  fill="var(--vs-canvas)"
                  stroke={isSelected ? 'var(--vs-ink)' : stroke}
                  strokeWidth={isSelected ? 1.6 : isViolated ? 1.25 : 1}
                />
                <circle cx={11} cy={17} r={3.2} fill={dotColor} />
                <foreignObject x={19} y={5} width={node.w - 24} height={node.h - 10}>
                  <div className="flex h-full flex-col justify-center overflow-hidden leading-tight">
                    <div className="truncate font-mono text-[11px] font-semibold text-[var(--vs-ink)]">
                      {node.title}
                    </div>
                    <div className="mt-0.5 truncate text-[10.5px] text-[var(--vs-muted)]">
                      {node.target}
                    </div>
                  </div>
                </foreignObject>
              </g>
            );
          })}

          {/* Right Column: Verified Ground-Truth Symbols */}
          {graph.symbols.map((node) => {
            const isSelected = node.id === selectedNodeId;
            const isViolated = node.status === 'violated';
            const stroke = isViolated
              ? '#e11d48'
              : node.status === 'verified'
                ? '#10b981'
                : 'var(--vs-border-strong)';
            const dotColor = isViolated
              ? '#e11d48'
              : node.status === 'verified'
                ? '#10b981'
                : '#71717a';

            return (
              <g
                key={node.id}
                transform={`translate(${node.x}, ${node.y})`}
                className="cursor-pointer"
                onClick={() => {
                  setSelectedNodeId(node.id);
                  if (node.file && node.line && node.line > 0) {
                    onJumpToLocation(node.file, node.line);
                  }
                }}
              >
                <rect
                  width={node.w}
                  height={node.h}
                  rx={6}
                  fill="var(--vs-canvas)"
                  stroke={isSelected ? 'var(--vs-ink)' : stroke}
                  strokeWidth={isSelected ? 1.6 : isViolated ? 1.25 : 1}
                />
                <circle cx={11} cy={17} r={3.2} fill={dotColor} />
                <foreignObject x={19} y={5} width={node.w - 24} height={node.h - 10}>
                  <div className="flex h-full flex-col justify-center overflow-hidden leading-tight">
                    <div className="truncate text-[11px] font-medium text-[var(--vs-ink)]">
                      {node.label}
                    </div>
                    {node.location && (
                      <div className="mt-0.5 truncate font-mono text-[10.5px] text-[var(--vs-subtle)]">
                        {node.location}
                      </div>
                    )}
                  </div>
                </foreignObject>
              </g>
            );
          })}
        </svg>

        {/* Selected Node Detail Strip */}
        {selectedNode && (
          <div className="mx-2 mt-2 border-t border-[var(--vs-border)] pt-2.5 text-[12px]">
            <div className="flex items-center justify-between gap-2">
              <span className="min-w-0 break-words font-mono text-[11px] font-semibold text-[var(--vs-ink)]">
                {selectedNode.label}
              </span>
              {selectedNode.file && selectedNode.line && selectedNode.line > 0 && (
                <button
                  type="button"
                  onClick={() => onJumpToLocation(selectedNode.file!, selectedNode.line!)}
                  className="inline-flex shrink-0 items-center gap-0.5 font-mono text-[11px] text-[var(--vs-muted)] hover:text-[var(--vs-ink)]"
                >
                  <span>
                    {selectedNode.file}:{selectedNode.line}
                  </span>
                  <ArrowUpRight className="h-3 w-3" />
                </button>
              )}
            </div>
            <p className="mt-1 break-words text-[11.5px] leading-relaxed text-[var(--vs-muted)]">
              {selectedNode.detail}
            </p>
          </div>
        )}
      </div>

      {/* Footer: On-Demand 3D Cone Dialog Trigger */}
      <div className="shrink-0 border-t border-[var(--vs-border)] px-3.5 py-2.5">
        <button
          type="button"
          onClick={openConeDialog}
          className="inline-flex w-full items-center justify-center gap-1.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-1.5 text-[12px] font-medium text-[var(--vs-ink)] transition-colors hover:border-[var(--vs-border-strong)] hover:bg-[var(--vs-hover)]"
        >
          <Box className="h-3.5 w-3.5 text-[var(--vs-muted)]" />
          <span>3D Cone View</span>
        </button>
      </div>

      {/* Native <dialog closedby="any"> hosting ContextCone3D on demand */}
      <dialog
        ref={dialogRef}
        {...({ closedby: 'any' } as Record<string, unknown>)}
        aria-labelledby={coneTitleId}
        onClose={() => setConeOpen(false)}
        className="verispec-dialog"
        style={{ width: 'min(920px, calc(100vw - 2rem))', maxHeight: 'min(88vh, 720px)' }}
      >
        <div className="flex items-center justify-between border-b border-[var(--vs-border)] px-4 py-2.5">
          <h2 id={coneTitleId} className="text-[13px] font-semibold text-[var(--vs-ink)]">
            3D Dependency Cone
          </h2>
          <button
            type="button"
            onClick={closeConeDialog}
            className="inline-flex h-7 w-7 items-center justify-center rounded text-[var(--vs-muted)] hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
            aria-label="Close 3D Cone View"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="h-[520px] w-full p-3">
          {coneOpen && (
            <ContextCone3D
              theme={theme}
              claims={claims}
              counterexamples={counterexamples}
              slicedContext={slicedContext}
              fullHeight
            />
          )}
        </div>
      </dialog>
    </div>
  );
}
