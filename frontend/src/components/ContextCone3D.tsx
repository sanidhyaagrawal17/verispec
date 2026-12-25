import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { Pause, Play, RotateCcw } from 'lucide-react';
import type { Claim, Counterexample, SlicedContext, ThemeMode } from '../types';

export interface ContextConeSelectedNode {
  id: string;
  label: string;
  kind: string;
  detail: string;
}

export interface ContextCone3DProps {
  theme: ThemeMode;
  claims: Claim[];
  counterexamples: Counterexample[];
  slicedContext: SlicedContext | null;
  fullHeight?: boolean;
  onSelectNode?: (node: ContextConeSelectedNode | null) => void;
}

interface NodeMeta {
  id: string;
  label: string;
  subtitle: string;
  layer: 'claim' | 'fact' | 'pruned';
  status: 'verified' | 'violation' | 'retained' | 'pruned';
}

type ViewMode = 'cone' | 'full';

function seededRand(seed: number): number {
  const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453123;
  return x - Math.floor(x);
}

function classifyFactColor(factId: string, isDark: boolean): number {
  const lower = factId.toLowerCase();
  if (lower.includes('sql') || lower.includes('db') || lower.includes('index') || lower.includes('table')) {
    return isDark ? 0xfbbf24 : 0xd97706; // amber
  }
  if (lower.includes('route') || lower.includes('endpoint') || lower.includes('openapi') || lower.includes('api')) {
    return isDark ? 0x60a5fa : 0x2563eb; // blue
  }
  return isDark ? 0x34d399 : 0x059669; // emerald
}

export function ContextCone3D({
  theme,
  claims,
  counterexamples,
  slicedContext,
  fullHeight = false,
  onSelectNode,
}: ContextCone3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>('cone');
  const [autoRotate, setAutoRotate] = useState(true);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [hovered, setHovered] = useState<{
    meta: NodeMeta;
    x: number;
    y: number;
    width: number;
  } | null>(null);

  const viewModeRef = useRef<ViewMode>(viewMode);
  const autoRotateRef = useRef<boolean>(autoRotate);
  const resetViewRef = useRef<(() => void) | null>(null);
  const onSelectNodeRef = useRef(onSelectNode);
  const pinnedNodeIdRef = useRef<string | null>(null);

  useEffect(() => {
    onSelectNodeRef.current = onSelectNode;
  }, [onSelectNode]);

  useEffect(() => {
    viewModeRef.current = viewMode;
  }, [viewMode]);

  useEffect(() => {
    autoRotateRef.current = autoRotate;
  }, [autoRotate]);

  const violationByClaim = useMemo(() => {
    const map = new Map<string, Counterexample[]>();
    for (const ce of counterexamples) {
      const list = map.get(ce.claim_id) ?? [];
      list.push(ce);
      map.set(ce.claim_id, list);
    }
    return map;
  }, [counterexamples]);

  const stats = useMemo(() => {
    const fullTokens = slicedContext?.full_token_estimate ?? 0;
    const slicedTokens = slicedContext?.sliced_token_estimate ?? 0;
    const prunedTokens = Math.max(0, fullTokens - slicedTokens);
    const prunedPct = slicedContext
      ? slicedContext.token_reduction_pct
      : fullTokens > 0
        ? (prunedTokens / fullTokens) * 100
        : 0;
    const keptFacts = slicedContext?.included_fact_ids.length ?? 0;
    const prunedSymbolCount = slicedContext
      ? Math.max(18, Math.min(96, Math.round(prunedTokens / 14)))
      : 32;
    return {
      fullTokens,
      slicedTokens,
      prunedTokens,
      prunedPct,
      keptFacts,
      prunedSymbolCount,
    };
  }, [slicedContext]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'default',
      });
    } catch {
      setWebglError('WebGL is unavailable in this browser context.');
      return;
    }

    setWebglError(null);
    const isDark = theme === 'dark';

    const width = Math.max(240, container.clientWidth);
    const height = Math.max(220, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    container.replaceChildren();
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(44, width / height, 0.1, 100);

    // Spherical orbit state
    let theta = 0.72;
    let phi = 1.05;
    let radius = 11.2;
    let isDragging = false;
    let lastX = 0;
    let lastY = 0;

    const updateCamera = () => {
      const clampedPhi = Math.max(0.28, Math.min(Math.PI - 0.28, phi));
      camera.position.set(
        radius * Math.sin(clampedPhi) * Math.cos(theta),
        radius * Math.cos(clampedPhi),
        radius * Math.sin(clampedPhi) * Math.sin(theta),
      );
      camera.lookAt(0, 0.1, 0);
    };
    updateCamera();

    resetViewRef.current = () => {
      theta = 0.72;
      phi = 1.05;
      radius = 11.2;
      updateCamera();
    };

    // Lights
    const ambient = new THREE.AmbientLight(0xffffff, isDark ? 0.75 : 0.9);
    scene.add(ambient);
    const keyLight = new THREE.DirectionalLight(0xffffff, isDark ? 0.9 : 0.7);
    keyLight.position.set(8, 12, 10);
    scene.add(keyLight);

    const rootGroup = new THREE.Group();
    scene.add(rootGroup);

    // Cone frustum wireframe separating retained 2-hop cone from pruned repo shell
    const coneGeo = new THREE.CylinderGeometry(3.5, 1.55, 4.4, 28, 1, true);
    const coneMat = new THREE.MeshBasicMaterial({
      color: isDark ? 0x34d399 : 0x059669,
      transparent: true,
      opacity: isDark ? 0.08 : 0.06,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const coneMesh = new THREE.Mesh(coneGeo, coneMat);
    coneMesh.position.y = -0.15;
    rootGroup.add(coneMesh);

    const coneWireGeo = new THREE.WireframeGeometry(coneGeo);
    const coneWireMat = new THREE.LineBasicMaterial({
      color: isDark ? 0x34d399 : 0x059669,
      transparent: true,
      opacity: isDark ? 0.28 : 0.24,
    });
    const coneWire = new THREE.LineSegments(coneWireGeo, coneWireMat);
    coneWire.position.y = -0.15;
    rootGroup.add(coneWire);

    // Interactive pickable meshes + node registry
    const pickables: THREE.Mesh[] = [];
    const metaByUuid = new Map<string, NodeMeta>();
    const geometriesToDispose: THREE.BufferGeometry[] = [coneGeo, coneWireGeo];
    const materialsToDispose: THREE.Material[] = [coneMat, coneWireMat];

    const claimGeo = new THREE.SphereGeometry(0.32, 22, 22);
    const haloGeo = new THREE.SphereGeometry(0.48, 16, 16);
    const factGeo = new THREE.SphereGeometry(0.18, 16, 16);
    const prunedGeo = new THREE.SphereGeometry(0.1, 10, 10);
    geometriesToDispose.push(claimGeo, haloGeo, factGeo, prunedGeo);

    // 1. Center ring: PR Claims
    const claimPositions: THREE.Vector3[] = [];
    const effectiveClaims: Claim[] =
      claims.length > 0
        ? claims
        : [
            {
              claim_id: 'C1',
              claim_type: 'AUTH_GUARD',
              text: 'PR Claim pending verification',
              target: 'POST /v1/endpoint',
              attributes: {},
            },
          ];

    const claimRingRadius = effectiveClaims.length === 1 ? 0 : 1.15;
    effectiveClaims.forEach((claim, i) => {
      const angle = (i / Math.max(1, effectiveClaims.length)) * Math.PI * 2;
      const pos = new THREE.Vector3(
        Math.cos(angle) * claimRingRadius,
        -1.65,
        Math.sin(angle) * claimRingRadius,
      );
      claimPositions.push(pos);

      const ces = violationByClaim.get(claim.claim_id) ?? [];
      const isViolation = ces.length > 0;
      const color = isViolation
        ? isDark
          ? 0xfb7185
          : 0xe11d48
        : isDark
          ? 0x34d399
          : 0x059669;

      const mat = new THREE.MeshStandardMaterial({
        color,
        roughness: 0.25,
        metalness: 0.15,
        emissive: color,
        emissiveIntensity: isViolation ? 0.55 : 0.25,
      });
      materialsToDispose.push(mat);

      const mesh = new THREE.Mesh(claimGeo, mat);
      mesh.position.copy(pos);
      rootGroup.add(mesh);
      pickables.push(mesh);

      metaByUuid.set(mesh.uuid, {
        id: claim.claim_id,
        label: `${claim.claim_id} · ${claim.target || claim.claim_type}`,
        subtitle: isViolation
          ? `Violation: ${ces[0].violation_type.replace(/_/g, ' ')}`
          : 'Verified PR Claim',
        layer: 'claim',
        status: isViolation ? 'violation' : 'verified',
      });

      if (isViolation) {
        const haloMat = new THREE.MeshBasicMaterial({
          color,
          transparent: true,
          opacity: 0.22,
          depthWrite: false,
        });
        materialsToDispose.push(haloMat);
        const halo = new THREE.Mesh(haloGeo, haloMat);
        halo.position.copy(pos);
        rootGroup.add(halo);
      }
    });

    // 2. Inner 2-hop cone: Retained Ground-Truth Facts
    const factIds =
      slicedContext && slicedContext.included_fact_ids.length > 0
        ? slicedContext.included_fact_ids
        : ['route::POST /v1/refunds', 'auth::require_admin', 'openapi::refunds', 'sql::refund_ledger', 'pytest::suite'];

    const maxFacts = Math.min(factIds.length, 32);
    const activeEdgePositions: number[] = [];

    for (let i = 0; i < maxFacts; i++) {
      const fid = factIds[i];
      const frac = maxFacts > 1 ? i / (maxFacts - 1) : 0.5;
      const layerY = -0.15 + frac * 1.65;
      const ringR = 1.65 + (frac * 1.35) + (seededRand(i + 3) - 0.5) * 0.28;
      const angle = i * 2.39996 + 0.4; // golden angle spread

      const pos = new THREE.Vector3(
        Math.cos(angle) * ringR,
        layerY,
        Math.sin(angle) * ringR,
      );

      const color = classifyFactColor(fid, isDark);
      const mat = new THREE.MeshStandardMaterial({
        color,
        roughness: 0.35,
        metalness: 0.1,
        emissive: color,
        emissiveIntensity: 0.18,
      });
      materialsToDispose.push(mat);

      const mesh = new THREE.Mesh(factGeo, mat);
      mesh.position.copy(pos);
      rootGroup.add(mesh);
      pickables.push(mesh);

      metaByUuid.set(mesh.uuid, {
        id: fid,
        label: fid,
        subtitle: 'Retained inside 2-hop causal cone',
        layer: 'fact',
        status: 'retained',
      });

      const targetClaimPos = claimPositions[i % claimPositions.length];
      activeEdgePositions.push(
        targetClaimPos.x,
        targetClaimPos.y,
        targetClaimPos.z,
        pos.x,
        pos.y,
        pos.z,
      );
    }

    const activeEdgesGeo = new THREE.BufferGeometry();
    activeEdgesGeo.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(activeEdgePositions, 3),
    );
    const activeEdgesMat = new THREE.LineBasicMaterial({
      color: isDark ? 0x60a5fa : 0x3b82f6,
      transparent: true,
      opacity: isDark ? 0.45 : 0.36,
    });
    geometriesToDispose.push(activeEdgesGeo);
    materialsToDispose.push(activeEdgesMat);
    rootGroup.add(new THREE.LineSegments(activeEdgesGeo, activeEdgesMat));

    // 3. Outer shell: Pruned repository symbols
    const prunedMeshes: THREE.Mesh[] = [];
    const prunedMaterials: THREE.MeshBasicMaterial[] = [];
    const prunedEdgePositions: number[] = [];

    const prunedCount = stats.prunedSymbolCount;
    for (let i = 0; i < prunedCount; i++) {
      const u = seededRand(i * 3 + 11);
      const v = seededRand(i * 5 + 23);
      const thetaP = u * Math.PI * 2;
      const shellR = 4.35 + v * 1.9;
      const shellY = 0.65 + (seededRand(i * 7 + 31) - 0.3) * 3.1;

      const pos = new THREE.Vector3(
        Math.cos(thetaP) * shellR,
        shellY,
        Math.sin(thetaP) * shellR,
      );

      const mat = new THREE.MeshBasicMaterial({
        color: isDark ? 0x64748b : 0x94a3b8,
        transparent: true,
        opacity: viewModeRef.current === 'full' ? 0.72 : 0.2,
      });
      prunedMaterials.push(mat);
      materialsToDispose.push(mat);

      const mesh = new THREE.Mesh(prunedGeo, mat);
      mesh.position.copy(pos);
      rootGroup.add(mesh);
      prunedMeshes.push(mesh);
      pickables.push(mesh);

      const mockSymbols = [
        'billing/legacy_csv.py',
        'utils/mailer.py',
        'analytics/funnel.py',
        'cron/nightly_sync.py',
        'admin/audit_export.py',
        'core/i18n_strings.py',
      ];
      metaByUuid.set(mesh.uuid, {
        id: `pruned-${i}`,
        label: `${mockSymbols[i % mockSymbols.length]}::sym_${i + 1}`,
        subtitle: 'Pruned before local GPU repair',
        layer: 'pruned',
        status: 'pruned',
      });

      if (i % 2 === 0) {
        const innerAngle = thetaP + (seededRand(i) - 0.5) * 0.4;
        prunedEdgePositions.push(
          Math.cos(innerAngle) * 2.5,
          0.95,
          Math.sin(innerAngle) * 2.5,
          pos.x,
          pos.y,
          pos.z,
        );
      }
    }

    const prunedEdgesGeo = new THREE.BufferGeometry();
    prunedEdgesGeo.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(prunedEdgePositions, 3),
    );
    const prunedEdgesMat = new THREE.LineBasicMaterial({
      color: isDark ? 0x475569 : 0xcbd5e1,
      transparent: true,
      opacity: viewModeRef.current === 'full' ? 0.35 : 0.08,
    });
    geometriesToDispose.push(prunedEdgesGeo);
    materialsToDispose.push(prunedEdgesMat);
    rootGroup.add(new THREE.LineSegments(prunedEdgesGeo, prunedEdgesMat));

    // Raycaster for hover tooltips + click selection
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2(-99, -99);
    let pointerDownX = 0;
    let pointerDownY = 0;

    const toSelectedNode = (meta: NodeMeta): ContextConeSelectedNode => ({
      id: meta.id,
      label: meta.label,
      kind:
        meta.layer === 'claim'
          ? meta.status === 'violation'
            ? 'Violation Claim'
            : 'Verified Claim'
          : meta.layer === 'fact'
            ? 'Retained Fact'
            : 'Pruned Symbol',
      detail: meta.subtitle,
    });

    const onPointerDown = (e: PointerEvent) => {
      isDragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      pointerDownX = e.clientX;
      pointerDownY = e.clientY;
      renderer.domElement.setPointerCapture(e.pointerId);
    };

    const onPointerMove = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      if (isDragging) {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;
        theta += dx * 0.008;
        phi -= dy * 0.008;
        updateCamera();
        setHovered(null);
        return;
      }

      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickables, false);
      if (hits.length > 0) {
        const meta = metaByUuid.get(hits[0].object.uuid);
        if (meta) {
          setHovered({
            meta,
            x: e.clientX - rect.left,
            y: e.clientY - rect.top,
            width: rect.width,
          });
          if (!pinnedNodeIdRef.current) {
            onSelectNodeRef.current?.(toSelectedNode(meta));
          }
          renderer.domElement.style.cursor = 'pointer';
          return;
        }
      }
      setHovered(null);
      renderer.domElement.style.cursor = isDragging ? 'grabbing' : 'grab';
    };

    const onPointerUp = (e: PointerEvent) => {
      const dist = Math.hypot(e.clientX - pointerDownX, e.clientY - pointerDownY);
      isDragging = false;
      try {
        renderer.domElement.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore if not captured.
      }
      if (dist < 5) {
        const rect = renderer.domElement.getBoundingClientRect();
        pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointer, camera);
        const hits = raycaster.intersectObjects(pickables, false);
        if (hits.length > 0) {
          const meta = metaByUuid.get(hits[0].object.uuid);
          if (meta) {
            pinnedNodeIdRef.current = meta.id;
            onSelectNodeRef.current?.(toSelectedNode(meta));
            return;
          }
        }
        pinnedNodeIdRef.current = null;
        onSelectNodeRef.current?.(null);
      }
    };

    const onPointerLeave = () => {
      isDragging = false;
      setHovered(null);
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      radius = Math.max(5.5, Math.min(20, radius + e.deltaY * 0.008));
      updateCamera();
    };

    const dom = renderer.domElement;
    dom.style.cursor = 'grab';
    dom.addEventListener('pointerdown', onPointerDown);
    dom.addEventListener('pointermove', onPointerMove);
    dom.addEventListener('pointerup', onPointerUp);
    dom.addEventListener('pointerleave', onPointerLeave);
    dom.addEventListener('wheel', onWheel, { passive: false });

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(200, Math.floor(entry.contentRect.width));
        const h = Math.max(180, Math.floor(entry.contentRect.height));
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    resizeObserver.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = window.requestAnimationFrame(animate);
      if (autoRotateRef.current && !isDragging) {
        theta += 0.0028;
        updateCamera();
      }
      const isFull = viewModeRef.current === 'full';
      const targetPrunedOpacity = isFull ? 0.78 : 0.16;
      const targetEdgeOpacity = isFull ? 0.34 : 0.07;
      for (const mat of prunedMaterials) {
        mat.opacity += (targetPrunedOpacity - mat.opacity) * 0.12;
      }
      prunedEdgesMat.opacity += (targetEdgeOpacity - prunedEdgesMat.opacity) * 0.12;
      coneMat.opacity += ((isFull ? 0.04 : isDark ? 0.09 : 0.07) - coneMat.opacity) * 0.12;
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      window.cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      dom.removeEventListener('pointerdown', onPointerDown);
      dom.removeEventListener('pointermove', onPointerMove);
      dom.removeEventListener('pointerup', onPointerUp);
      dom.removeEventListener('pointerleave', onPointerLeave);
      dom.removeEventListener('wheel', onWheel);
      for (const g of geometriesToDispose) g.dispose();
      for (const m of materialsToDispose) m.dispose();
      renderer.dispose();
    };
  }, [theme, claims, violationByClaim, slicedContext, stats.prunedSymbolCount]);

  return (
    <div
      className={`flex flex-col gap-3 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] p-3.5 ${
        fullHeight ? 'h-full min-h-0' : ''
      }`}
    >
      {/* Controls Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div
          role="group"
          aria-label="Context cone view mode"
          className="inline-flex rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-0.5"
        >
          <button
            type="button"
            onClick={() => setViewMode('cone')}
            className={`rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
              viewMode === 'cone'
                ? 'bg-[var(--vs-surface)] text-[var(--vs-ink)]'
                : 'text-[var(--vs-muted)] hover:text-[var(--vs-ink)]'
            }`}
          >
            Pruned 2-Hop Cone
          </button>
          <button
            type="button"
            onClick={() => setViewMode('full')}
            className={`rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
              viewMode === 'full'
                ? 'bg-[var(--vs-surface)] text-[var(--vs-ink)]'
                : 'text-[var(--vs-muted)] hover:text-[var(--vs-ink)]'
            }`}
          >
            Full Repo Graph
          </button>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setAutoRotate((prev) => !prev)}
            className="inline-flex items-center gap-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2 py-1 text-[11px] font-medium text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]"
            title={autoRotate ? 'Pause orbit rotation' : 'Resume orbit rotation'}
          >
            {autoRotate ? (
              <>
                <Pause className="h-3 w-3" aria-hidden="true" />
                <span>Pause</span>
              </>
            ) : (
              <>
                <Play className="h-3 w-3" aria-hidden="true" />
                <span>Rotate</span>
              </>
            )}
          </button>
          <button
            type="button"
            onClick={() => resetViewRef.current?.()}
            className="inline-flex items-center gap-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2 py-1 text-[11px] font-medium text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]"
            title="Reset 3D camera"
          >
            <RotateCcw className="h-3 w-3" aria-hidden="true" />
            <span>Reset</span>
          </button>
        </div>
      </div>

      {/* Interactive 3D Viewport */}
      <div
        className={`relative w-full overflow-hidden rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] ${
          fullHeight ? 'min-h-[340px] flex-1' : 'h-[300px]'
        }`}
      >
        {webglError ? (
          <div className="flex h-full flex-col items-center justify-center gap-3 p-4 text-center">
            <svg
              viewBox="0 0 320 180"
              className="w-full max-w-xs"
              role="img"
              aria-label="Context Cone diagram"
            >
              <polygon
                points="36,24 284,24 198,152 122,152"
                fill="rgba(5, 150, 105, 0.08)"
                stroke="#059669"
                strokeWidth="1.5"
              />
              <ellipse
                cx="160"
                cy="24"
                rx="124"
                ry="11"
                fill="rgba(113, 113, 122, 0.12)"
                stroke="#71717A"
                strokeWidth="1.2"
              />
              <ellipse
                cx="160"
                cy="152"
                rx="38"
                ry="6"
                fill="rgba(225, 29, 72, 0.18)"
                stroke="#E11D48"
                strokeWidth="1.4"
              />
              <text
                x="160"
                y="28"
                textAnchor="middle"
                fill="var(--vs-muted)"
                fontFamily="JetBrains Mono, monospace"
                fontSize="11"
              >
                {stats.fullTokens > 0 ? `${stats.fullTokens.toLocaleString()} full tokens` : 'Full Repo Graph'}
              </text>
              <text
                x="160"
                y="92"
                textAnchor="middle"
                fill="#059669"
                fontFamily="JetBrains Mono, monospace"
                fontSize="11"
              >
                {stats.slicedTokens > 0 ? `${stats.slicedTokens.toLocaleString()} kept tokens` : '2-Hop Causal Cone'}
              </text>
              <text
                x="160"
                y="172"
                textAnchor="middle"
                fill="#E11D48"
                fontFamily="JetBrains Mono, monospace"
                fontSize="11"
              >
                {claims.length} PR claims
              </text>
            </svg>
            <p className="text-[11px] text-[var(--vs-muted)]">{webglError}</p>
          </div>
        ) : (
          <>
            <div ref={containerRef} className="h-full w-full" />
            <div className="pointer-events-none absolute left-2.5 top-2.5 rounded border border-[var(--vs-border)] bg-[var(--vs-surface)]/90 px-2 py-1 font-mono text-[10px] text-[var(--vs-muted)] backdrop-blur-sm">
              Drag to orbit · Scroll to zoom
            </div>
            {hovered && (
              <div
                className="pointer-events-none absolute z-10 max-w-[260px] rounded-md border border-[var(--vs-border-strong)] bg-[var(--vs-surface)]/95 px-2.5 py-1.5 backdrop-blur-sm"
                style={{
                  left: Math.max(8, Math.min(hovered.x + 12, Math.max(8, hovered.width - 270))),
                  top: Math.max(8, hovered.y - 44),
                }}
              >
                <div className="truncate font-mono text-[11px] font-semibold text-[var(--vs-ink)]">
                  {hovered.meta.label}
                </div>
                <div className="text-[10px] text-[var(--vs-muted)]">
                  {hovered.meta.subtitle}
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {/* Legend + Metrics Footer */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--vs-muted)]">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-rose-500" />
            Violation
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            Verified / Kept
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-blue-500" />
            API Fact
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-500" />
            SQL Fact
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-zinc-400" />
            Pruned
          </span>
        </div>
        <div className="font-mono text-[11px] font-medium tabular-nums text-emerald-700 dark:text-emerald-400">
          {slicedContext
            ? `${stats.keptFacts} facts kept · ${stats.prunedPct.toFixed(1)}% pruned`
            : `${claims.length} claims · Preview cone`}
        </div>
      </div>
    </div>
  );
}
