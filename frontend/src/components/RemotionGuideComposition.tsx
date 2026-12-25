import React from 'react';
import {
  AbsoluteFill,
  Sequence,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';

export interface VeriSpecWalkthroughProps {
  theme: 'light' | 'dark';
}

interface Palette {
  bg: string;
  surface: string;
  surfaceAlt: string;
  border: string;
  ink: string;
  secondary: string;
  muted: string;
  emerald: string;
  emeraldBg: string;
  emeraldBorder: string;
  rose: string;
  roseBg: string;
  roseBorder: string;
  amber: string;
  amberBg: string;
  indigo: string;
  indigoBg: string;
  codeBg: string;
  shadow: string;
  gridDot: string;
}

function getPalette(theme: 'light' | 'dark'): Palette {
  if (theme === 'dark') {
    return {
      bg: '#0C0E12',
      surface: '#12151C',
      surfaceAlt: '#181C25',
      border: '#222733',
      ink: '#F3F4F6',
      secondary: '#D1D5DB',
      muted: '#9CA3AF',
      emerald: '#34D399',
      emeraldBg: 'rgba(16, 185, 129, 0.14)',
      emeraldBorder: 'rgba(52, 211, 153, 0.32)',
      rose: '#FB7185',
      roseBg: 'rgba(244, 63, 94, 0.14)',
      roseBorder: 'rgba(251, 113, 133, 0.35)',
      amber: '#FBBF24',
      amberBg: 'rgba(245, 158, 11, 0.14)',
      indigo: '#9CA3AF',
      indigoBg: 'rgba(156, 163, 175, 0.14)',
      codeBg: '#13171E',
      shadow: 'none',
      gridDot: 'rgba(156, 163, 175, 0.08)',
    };
  }
  return {
    bg: '#FAFAF9',
    surface: '#FFFFFF',
    surfaceAlt: '#F4F4F5',
    border: '#E5E5E5',
    ink: '#18181B',
    secondary: '#52525B',
    muted: '#71717A',
    emerald: '#059669',
    emeraldBg: '#ECFDF5',
    emeraldBorder: '#A7F3D0',
    rose: '#E11D48',
    roseBg: '#FFF1F2',
    roseBorder: '#FECDD3',
    amber: '#D97706',
    amberBg: '#FFFBEB',
    indigo: '#3F3F46',
    indigoBg: '#F4F4F5',
    codeBg: '#FAFAF9',
    shadow: 'none',
    gridDot: 'rgba(24, 24, 27, 0.06)',
  };
}

const FONT_SANS = 'Inter, ui-sans-serif, system-ui, -apple-system, sans-serif';
const FONT_MONO = '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';

/* ---------- Shared Scene Chrome ---------- */

function SceneHeader({
  step,
  title,
  subtitle,
  p,
  frame,
  fps,
}: {
  step: string;
  title: string;
  subtitle: string;
  p: Palette;
  frame: number;
  fps: number;
}) {
  const enter = spring({ frame, fps, config: { damping: 20, stiffness: 180 } });
  const opacity = 1;
  const y = interpolate(enter, [0, 1], [6, 0]);
  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: 6,
        opacity,
        transform: `translateY(${y}px)`,
      }}
    >
      <div
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: 8,
          fontSize: 12,
          fontWeight: 600,
          letterSpacing: '0.06em',
          textTransform: 'uppercase',
          color: p.muted,
          fontFamily: FONT_MONO,
        }}
      >
        <span
          style={{
            display: 'inline-block',
            width: 8,
            height: 8,
            borderRadius: 999,
            background: p.emerald,
          }}
        />
        {step}
      </div>
      <div
        style={{
          fontSize: 30,
          fontWeight: 700,
          letterSpacing: '-0.025em',
          color: p.ink,
          lineHeight: 1.15,
        }}
      >
        {title}
      </div>
      <div style={{ fontSize: 14, color: p.muted, fontWeight: 400 }}>{subtitle}</div>
    </div>
  );
}

/* ---------- Scene 1: The PR Lie (0 - 110f) ---------- */

function ScenePrLie({ p }: { p: Palette }) {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const leftSlide = spring({ frame, fps, config: { damping: 18, stiffness: 140 } });
  const rightSlide = spring({ frame: Math.max(0, frame - 4), fps, config: { damping: 18, stiffness: 140 } });
  const highlightPop = spring({ frame: frame - 14, fps, config: { damping: 16, stiffness: 180 } });
  const flagOpacity = interpolate(frame, [10, 22], [0.85, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });

  const fadeOut = interpolate(frame, [96, 110], [1, 0], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });

  return (
    <AbsoluteFill
      style={{
        padding: '32px 48px 76px',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
        opacity: fadeOut,
      }}
    >
      <SceneHeader
        step="01 · The Problem"
        title="The PR Lie"
        subtitle="A Pull Request summary drifts from the actual decorator guarding production."
        p={p}
        frame={frame}
        fps={fps}
      />

      <div style={{ display: 'flex', gap: 22, alignItems: 'stretch', marginTop: 18, flex: 1, maxHeight: 278 }}>
        {/* PR Card */}
        <div
          style={{
            flex: 1,
            background: p.surface,
            border: `1px solid ${p.border}`,
            borderRadius: 14,
            padding: 20,
            boxShadow: p.shadow,
            transform: `translateX(${interpolate(leftSlide, [0, 1], [-12, 0])}px)`,
            opacity: 1,
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'space-between',
          }}
        >
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <span style={{ fontSize: 12, fontFamily: FONT_MONO, color: p.muted }}>PR #418 · billing-api</span>
              <span
                style={{
                  fontSize: 11,
                  fontWeight: 600,
                  padding: '3px 9px',
                  borderRadius: 999,
                  background: p.indigoBg,
                  color: p.indigo,
                }}
              >
                Open
              </span>
            </div>
            <div style={{ fontSize: 15, fontWeight: 600, color: p.ink, marginBottom: 14 }}>
              Expose self-serve refund endpoint
            </div>
            <div
              style={{
                background: p.codeBg,
                border: `1px solid ${flagOpacity > 0.3 ? p.roseBorder : p.border}`,
                borderRadius: 10,
                padding: '12px 14px',
                fontFamily: FONT_MONO,
                fontSize: 13,
                color: p.ink,
                lineHeight: 1.5,
              }}
            >
              <span style={{ color: p.muted, fontSize: 11, display: 'block', marginBottom: 4 }}>
                CLAIM · c1 (AUTH_GUARD)
              </span>
              &ldquo;POST /v1/refunds is{' '}
              <span
                style={{
                  background: p.roseBg,
                  color: p.rose,
                  padding: '1px 5px',
                  borderRadius: 4,
                  fontWeight: 600,
                }}
              >
                publicly accessible
              </span>
              &rdquo;
            </div>
          </div>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              fontSize: 12,
              fontWeight: 600,
              color: p.rose,
              opacity: flagOpacity,
            }}
          >
            <span
              style={{
                width: 8,
                height: 8,
                borderRadius: 999,
                background: p.rose,
                display: 'inline-block',
              }}
            />
            Contradicts ground-truth decorator in source code
          </div>
        </div>

        {/* Source Code Card */}
        <div
          style={{
            flex: 1.15,
            background: p.surface,
            border: `1px solid ${p.border}`,
            borderRadius: 14,
            overflow: 'hidden',
            boxShadow: p.shadow,
            transform: `translateX(${interpolate(rightSlide, [0, 1], [12, 0])}px)`,
            opacity: 1,
            display: 'flex',
            flexDirection: 'column',
          }}
        >
          <div
            style={{
              padding: '10px 16px',
              background: p.surfaceAlt,
              borderBottom: `1px solid ${p.border}`,
              fontFamily: FONT_MONO,
              fontSize: 12,
              color: p.secondary,
              display: 'flex',
              justifyContent: 'space-between',
            }}
          >
            <span>billing/routes.py</span>
            <span style={{ color: p.muted }}>Python AST</span>
          </div>
          <div
            style={{
              padding: '14px 0',
              fontFamily: FONT_MONO,
              fontSize: 12.5,
              lineHeight: 1.75,
              flex: 1,
            }}
          >
            <CodeLine num="43" text="router = APIRouter(prefix='/v1')" p={p} />
            <CodeLine num="44" text="@router.post('/refunds', status_code=201)" p={p} />
            <div
              style={{
                position: 'relative',
                background: p.roseBg,
                borderLeft: `4px solid ${p.rose}`,
                transform: `scaleX(${interpolate(highlightPop, [0, 1], [0.02, 1])})`,
                transformOrigin: 'left center',
                padding: '2px 14px 2px 12px',
                display: 'flex',
                gap: 14,
              }}
            >
              <span style={{ color: p.rose, fontWeight: 700, minWidth: 20 }}>45</span>
              <span style={{ color: p.rose, fontWeight: 600 }}>
                @require_admin(scope=&quot;billing:refunds:write&quot;)
              </span>
            </div>
            <CodeLine num="46" text="def issue_refund(req: RefundRequest):" p={p} />
            <CodeLine num="47" text="    return ledger.create_refund(req)" p={p} />
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
}

function CodeLine({ num, text, p }: { num: string; text: string; p: Palette }) {
  return (
    <div style={{ display: 'flex', gap: 14, padding: '2px 16px' }}>
      <span style={{ color: p.muted, minWidth: 20 }}>{num}</span>
      <span style={{ color: p.secondary, whiteSpace: 'pre' }}>{text}</span>
    </div>
  );
}

/* ---------- Scene 2: Deterministic Catch in <1 ms (110 - 225f) ---------- */

function SceneDeterministicCatch({ p }: { p: Palette }) {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const localF = frame;
  const waveX = interpolate(localF, [14, 52], [-120, 860], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const waveOpacity = interpolate(localF, [12, 22, 46, 56], [0, 1, 1, 0], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const badgePop = spring({ frame: Math.max(0, localF - 2), fps, config: { damping: 16, stiffness: 170 } });
  const fadeOut = interpolate(localF, [102, 115], [1, 0], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });

  const checks = [
    { label: 'Python AST', state: localF > 22 ? 'flagged' : 'idle' },
    { label: 'OpenAPI YAML', state: localF > 30 ? 'ok' : 'idle' },
    { label: 'SQL DDL', state: localF > 36 ? 'ok' : 'idle' },
    { label: 'Pytest Log', state: localF > 42 ? 'ok' : 'idle' },
  ];

  return (
    <AbsoluteFill
      style={{
        padding: '32px 48px 76px',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
        opacity: fadeOut,
      }}
    >
      <SceneHeader
        step="02 · Zero-LLM Symbolic Verifier"
        title="Deterministic Catch in <1 ms"
        subtitle="Cross-checks every extracted claim directly against AST, OpenAPI, SQL, and Pytest facts."
        p={p}
        frame={localF}
        fps={fps}
      />

      {/* Pipeline Bar with Scan Wave */}
      <div
        style={{
          position: 'relative',
          background: p.surface,
          border: `1px solid ${p.border}`,
          borderRadius: 14,
          padding: '18px 22px',
          boxShadow: p.shadow,
          overflow: 'hidden',
          marginTop: 18,
        }}
      >
        <div
          style={{
            position: 'absolute',
            top: 0,
            bottom: 0,
            width: 110,
            left: waveX,
            background: `linear-gradient(90deg, transparent, ${p.indigoBg}, transparent)`,
            opacity: waveOpacity,
            pointerEvents: 'none',
          }}
        />
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span
              style={{
                fontFamily: FONT_MONO,
                fontSize: 11,
                fontWeight: 700,
                padding: '4px 10px',
                borderRadius: 999,
                background: p.emeraldBg,
                color: p.emerald,
                border: `1px solid ${p.emeraldBorder}`,
              }}
            >
              Zero-LLM
            </span>
            <span style={{ fontSize: 13, fontWeight: 600, color: p.ink }}>
              Symbolic Checker
            </span>
          </div>
          <div style={{ display: 'flex', gap: 10 }}>
            {checks.map((c) => {
              const color =
                c.state === 'flagged' ? p.rose : c.state === 'ok' ? p.emerald : p.muted;
              const bg =
                c.state === 'flagged' ? p.roseBg : c.state === 'ok' ? p.emeraldBg : p.surfaceAlt;
              const border =
                c.state === 'flagged' ? p.roseBorder : c.state === 'ok' ? p.emeraldBorder : p.border;
              return (
                <div
                  key={c.label}
                  style={{
                    fontFamily: FONT_MONO,
                    fontSize: 11.5,
                    fontWeight: 600,
                    padding: '5px 11px',
                    borderRadius: 8,
                    color,
                    background: bg,
                    border: `1px solid ${border}`,
                  }}
                >
                  {c.state === 'flagged' ? '✕ ' : c.state === 'ok' ? '✓ ' : ''}
                  {c.label}
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Counterexample Result Card */}
      <div
        style={{
          marginTop: 18,
          background: p.surface,
          border: `1px solid ${p.roseBorder}`,
          borderRadius: 14,
          padding: 20,
          boxShadow: p.shadow,
          transform: `translateY(${interpolate(badgePop, [0, 1], [10, 0])}px)`,
          opacity: interpolate(localF, [0, 5], [0.85, 1], { extrapolateRight: 'clamp' }),
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 20,
        }}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span
              style={{
                fontFamily: FONT_MONO,
                fontSize: 11,
                fontWeight: 700,
                padding: '3px 9px',
                borderRadius: 6,
                background: p.roseBg,
                color: p.rose,
              }}
            >
              VIOLATION
            </span>
            <span style={{ fontSize: 16, fontWeight: 700, color: p.ink }}>
              Missing Auth Requirement
            </span>
          </div>
          <div style={{ fontSize: 13, color: p.secondary, fontFamily: FONT_MONO }}>
            billing/routes.py:45 · required{' '}
            <span style={{ color: p.rose, fontWeight: 600 }}>billing:refunds:write</span>
          </div>
        </div>

        <div
          style={{
            display: 'flex',
            gap: 18,
            padding: '10px 18px',
            borderRadius: 10,
            background: p.surfaceAlt,
            border: `1px solid ${p.border}`,
            fontFamily: FONT_MONO,
          }}
        >
          <div style={{ textAlign: 'center' }}>
            <div style={{ fontSize: 10, color: p.muted, textTransform: 'uppercase' }}>F1 Score</div>
            <div style={{ fontSize: 17, fontWeight: 700, color: p.emerald }}>1.0000</div>
          </div>
          <div style={{ width: 1, background: p.border }} />
          <div style={{ textAlign: 'center' }}>
            <div style={{ fontSize: 10, color: p.muted, textTransform: 'uppercase' }}>FPR</div>
            <div style={{ fontSize: 17, fontWeight: 700, color: p.emerald }}>0.0000</div>
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
}

/* ---------- Scene 3: Context-Cone Slicing (-72.5% Tokens) (225 - 335f) ---------- */

const RING_NODES = [
  { label: 'routes.py', active: true, angle: -90 },
  { label: 'auth.py', active: true, angle: -18 },
  { label: 'schema.sql', active: true, angle: 54 },
  { label: 'email.py', active: false, angle: 126 },
  { label: 'webhooks.py', active: false, angle: 162 },
  { label: 'metrics.py', active: false, angle: 198 },
  { label: 'cache.py', active: false, angle: -144 },
  { label: 'analytics.py', active: false, angle: -54 },
  { label: 'invoices.py', active: false, angle: 18 },
  { label: 'legacy.py', active: false, angle: 90 },
];

function SceneContextSlicing({ p }: { p: Palette }) {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const sliceProgress = interpolate(frame, [20, 68], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const tokens = Math.round(interpolate(sliceProgress, [0, 1], [3061, 838]));
  const cutPct = interpolate(sliceProgress, [0, 1], [0, 72.5]).toFixed(1);
  const fadeOut = interpolate(frame, [96, 110], [1, 0], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });

  const cx = 190;
  const cy = 148;
  const radius = 112;

  return (
    <AbsoluteFill
      style={{
        padding: '32px 48px 76px',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
        opacity: fadeOut,
      }}
    >
      <SceneHeader
        step="03 · Context-Cone Slicer"
        title="Context-Cone Slicing (−72.5% Tokens)"
        subtitle="Prunes unrelated modules and passes only the verified 2-hop dependency subgraph."
        p={p}
        frame={frame}
        fps={fps}
      />

      <div style={{ display: 'flex', gap: 28, alignItems: 'center', marginTop: 12, flex: 1 }}>
        {/* Radial SVG Graph */}
        <div
          style={{
            width: 380,
            height: 296,
            background: p.surface,
            border: `1px solid ${p.border}`,
            borderRadius: 14,
            boxShadow: p.shadow,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            flexShrink: 0,
          }}
        >
          <svg width={380} height={296} viewBox="0 0 380 296">
            {/* Edges */}
            {RING_NODES.map((n) => {
              const rad = (n.angle * Math.PI) / 180;
              const nx = cx + Math.cos(rad) * radius;
              const ny = cy + Math.sin(rad) * radius;
              const op = n.active ? 0.9 : interpolate(sliceProgress, [0, 1], [0.45, 0.08]);
              return (
                <line
                  key={`e-${n.label}`}
                  x1={cx}
                  y1={cy}
                  x2={nx}
                  y2={ny}
                  stroke={n.active ? p.emerald : p.muted}
                  strokeWidth={n.active ? 2.5 : 1}
                  strokeDasharray={n.active ? undefined : '4 4'}
                  opacity={op}
                />
              );
            })}

            {/* Center Node */}
            <circle cx={cx} cy={cy} r={34} fill={p.emeraldBg} stroke={p.emerald} strokeWidth={2.5} />
            <text
              x={cx}
              y={cy - 2}
              textAnchor="middle"
              fontFamily={FONT_MONO}
              fontSize={11}
              fontWeight={700}
              fill={p.emerald}
            >
              claim c1
            </text>
            <text
              x={cx}
              y={cy + 13}
              textAnchor="middle"
              fontFamily={FONT_MONO}
              fontSize={9}
              fill={p.secondary}
            >
              2-hop cone
            </text>

            {/* Outer Nodes */}
            {RING_NODES.map((n) => {
              const rad = (n.angle * Math.PI) / 180;
              const dist = n.active ? radius : interpolate(sliceProgress, [0, 1], [radius, radius + 12]);
              const nx = cx + Math.cos(rad) * dist;
              const ny = cy + Math.sin(rad) * dist;
              const scale = n.active ? 1 : interpolate(sliceProgress, [0, 1], [1, 0.65]);
              const op = n.active ? 1 : interpolate(sliceProgress, [0, 1], [0.9, 0.2]);
              return (
                <g
                  key={n.label}
                  transform={`translate(${nx}, ${ny}) scale(${scale})`}
                  opacity={op}
                >
                  <rect
                    x={-40}
                    y={-13}
                    width={80}
                    height={26}
                    rx={7}
                    fill={n.active ? p.surface : p.surfaceAlt}
                    stroke={n.active ? p.emerald : p.border}
                    strokeWidth={n.active ? 1.8 : 1}
                  />
                  <text
                    x={0}
                    y={4}
                    textAnchor="middle"
                    fontFamily={FONT_MONO}
                    fontSize={9.5}
                    fontWeight={n.active ? 600 : 400}
                    fill={n.active ? p.ink : p.muted}
                  >
                    {n.label}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Token Counter Card */}
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div
            style={{
              background: p.surface,
              border: `1px solid ${p.border}`,
              borderRadius: 14,
              padding: 22,
              boxShadow: p.shadow,
            }}
          >
            <div style={{ fontFamily: FONT_MONO, fontSize: 11, color: p.muted, textTransform: 'uppercase' }}>
              Prompt Budget
            </div>
            <div style={{ display: 'flex', alignItems: 'baseline', gap: 12, marginTop: 8 }}>
              <span style={{ fontFamily: FONT_MONO, fontSize: 38, fontWeight: 700, color: p.ink }}>
                {tokens.toLocaleString()}
              </span>
              <span style={{ fontFamily: FONT_MONO, fontSize: 13, color: p.muted }}>tokens</span>
            </div>
            <div
              style={{
                marginTop: 12,
                height: 10,
                borderRadius: 999,
                background: p.surfaceAlt,
                overflow: 'hidden',
              }}
            >
              <div
                style={{
                  height: '100%',
                  width: `${interpolate(sliceProgress, [0, 1], [100, 27.4])}%`,
                  borderRadius: 999,
                  background: p.emerald,
                }}
              />
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 10, fontFamily: FONT_MONO, fontSize: 12 }}>
              <span style={{ color: p.muted }}>3,061 full bundle</span>
              <span style={{ color: p.emerald, fontWeight: 700 }}>−{cutPct}% cut</span>
            </div>
          </div>

          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              padding: '12px 18px',
              background: p.surface,
              border: `1px solid ${p.border}`,
              borderRadius: 12,
              fontFamily: FONT_MONO,
              fontSize: 12,
            }}
          >
            <span style={{ color: p.secondary }}>Included: 3 modules</span>
            <span style={{ color: p.muted }}>Pruned: 7 unrelated</span>
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
}

/* ---------- Scene 4: Local GPU Auto-Repair (CEGIS) (335 - 450f) ---------- */

function SceneCegisRepair({ p }: { p: Palette }) {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const cardPop = spring({ frame, fps, config: { damping: 18, stiffness: 150 } });
  const greenReveal = spring({ frame: frame - 34, fps, config: { damping: 18, stiffness: 160 } });
  const lockupPop = spring({ frame: frame - 68, fps, config: { damping: 18, stiffness: 160 } });

  return (
    <AbsoluteFill
      style={{
        padding: '32px 48px 76px',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
      }}
    >
      <SceneHeader
        step="04 · Bounded CEGIS Repair"
        title="Local GPU Auto-Repair"
        subtitle="verispec-gemma4:e4b on RTX 4050 patches only the failing claim with zero collateral regressions."
        p={p}
        frame={frame}
        fps={fps}
      />

      {/* Diff Card */}
      <div
        style={{
          background: p.surface,
          border: `1px solid ${p.border}`,
          borderRadius: 14,
          overflow: 'hidden',
          boxShadow: p.shadow,
          marginTop: 18,
          transform: `translateY(${interpolate(cardPop, [0, 1], [8, 0])}px)`,
          opacity: interpolate(frame, [0, 5], [0.85, 1], { extrapolateRight: 'clamp' }),
        }}
      >
        <div
          style={{
            padding: '10px 18px',
            background: p.surfaceAlt,
            borderBottom: `1px solid ${p.border}`,
            display: 'flex',
            justifyContent: 'space-between',
            fontFamily: FONT_MONO,
            fontSize: 12,
          }}
        >
          <span style={{ color: p.secondary }}>verispec-gemma4:e4b · RTX 4050 (100% GPU)</span>
          <span style={{ color: p.emerald, fontWeight: 700 }}>Round 1 / 3</span>
        </div>

        <div style={{ padding: '16px 20px', fontFamily: FONT_MONO, fontSize: 13, lineHeight: 1.7 }}>
          <div
            style={{
              background: p.roseBg,
              color: p.rose,
              padding: '8px 12px',
              borderRadius: 8,
              textDecoration: frame > 38 ? 'line-through' : 'none',
              opacity: frame > 38 ? 0.65 : 1,
            }}
          >
            − &ldquo;POST /v1/refunds is publicly accessible.&rdquo;
          </div>
          <div
            style={{
              marginTop: 10,
              background: p.emeraldBg,
              color: p.emerald,
              border: `1px solid ${p.emeraldBorder}`,
              padding: '8px 12px',
              borderRadius: 8,
              fontWeight: 600,
              transform: `translateY(${interpolate(greenReveal, [0, 1], [8, 0])}px)`,
              opacity: interpolate(greenReveal, [0, 0.5], [0, 1], { extrapolateRight: 'clamp' }),
            }}
          >
            + &ldquo;POST /v1/refunds requires admin scope billing:refunds:write.&rdquo;
          </div>
        </div>
      </div>

      {/* Shield Lockup Footer */}
      <div
        style={{
          marginTop: 18,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          background: p.surface,
          border: `1px solid ${p.emeraldBorder}`,
          borderRadius: 14,
          padding: '16px 22px',
          boxShadow: p.shadow,
          transform: `scale(${interpolate(lockupPop, [0, 1], [0.96, 1])})`,
          opacity: interpolate(lockupPop, [0, 0.5], [0, 1], { extrapolateRight: 'clamp' }),
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
          <div
            style={{
              width: 40,
              height: 40,
              borderRadius: 11,
              background: p.emeraldBg,
              border: `1px solid ${p.emeraldBorder}`,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <svg width={22} height={22} viewBox="0 0 24 24" fill="none">
              <path
                d="M12 2L4 5.5V11.5C4 16.5 7.4 21 12 22C16.6 21 20 16.5 20 11.5V5.5L12 2Z"
                stroke={p.emerald}
                strokeWidth="2"
                strokeLinejoin="round"
              />
              <path
                d="M8.5 12L11 14.5L15.8 9.5"
                stroke={p.emerald}
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
          <div>
            <div style={{ fontSize: 16, fontWeight: 700, color: p.ink, letterSpacing: '-0.02em' }}>
              VeriSpec
            </div>
            <div style={{ fontSize: 12, color: p.muted }}>
              Neuro-Symbolic PR &amp; API Claim Verification
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 12, fontFamily: FONT_MONO, fontSize: 12, fontWeight: 700 }}>
          <span
            style={{
              padding: '6px 12px',
              borderRadius: 8,
              background: p.emeraldBg,
              color: p.emerald,
            }}
          >
            1 violation → 0 violations
          </span>
          <span
            style={{
              padding: '6px 12px',
              borderRadius: 8,
              background: p.surfaceAlt,
              color: p.secondary,
              border: `1px solid ${p.border}`,
            }}
          >
            0 regressions
          </span>
        </div>
      </div>
    </AbsoluteFill>
  );
}

/* ---------- Main Composition (450f @ 30fps, 960x540) ---------- */

export const VeriSpecWalkthroughVideo: React.FC<VeriSpecWalkthroughProps> = ({ theme }) => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  const p = getPalette(theme);
  const progress = Math.min(100, (frame / Math.max(1, durationInFrames - 1)) * 100);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: p.bg,
        backgroundImage: `radial-gradient(${p.gridDot} 1px, transparent 1px)`,
        backgroundSize: '20px 20px',
        fontFamily: FONT_SANS,
        color: p.ink,
        overflow: 'hidden',
      }}
    >
      <Sequence from={0} durationInFrames={110}>
        <ScenePrLie p={p} />
      </Sequence>
      <Sequence from={110} durationInFrames={115}>
        <SceneDeterministicCatch p={p} />
      </Sequence>
      <Sequence from={225} durationInFrames={110}>
        <SceneContextSlicing p={p} />
      </Sequence>
      <Sequence from={335} durationInFrames={115}>
        <SceneCegisRepair p={p} />
      </Sequence>

      {/* Subtle Progress Rail */}
      <div
        style={{
          position: 'absolute',
          left: 0,
          right: 0,
          bottom: 0,
          height: 3,
          background: p.border,
        }}
      >
        <div
          style={{
            height: '100%',
            width: `${progress}%`,
            background: p.emerald,
          }}
        />
      </div>
    </AbsoluteFill>
  );
};
