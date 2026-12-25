import { useEffect, useId, useRef, useState } from 'react';
import { Cpu, Loader2, RefreshCw, Trash2, X } from 'lucide-react';
import type { AuthUser, RuntimeInfo } from '../types';

export interface RuntimeModalProps {
  open: boolean;
  onClose: () => void;
  runtime: RuntimeInfo | null;
  authUser?: AuthUser | null;
  useMockLlm: boolean;
  onToggleMockLlm: (v: boolean) => void;
  selectedModel: string;
  onSelectModel: (m: string) => void;
  maxRounds: number;
  onChangeMaxRounds: (r: number) => void;
  onRefreshRuntime: () => void;
  onUnloadGpu: () => Promise<{ unloaded: string[] } | void>;
}

export function RuntimeModal({
  open,
  onClose,
  runtime,
  authUser = null,
  useMockLlm,
  onToggleMockLlm,
  selectedModel,
  onSelectModel,
  maxRounds,
  onChangeMaxRounds,
  onRefreshRuntime,
  onUnloadGpu,
}: RuntimeModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();
  const [unloading, setUnloading] = useState(false);
  const [unloadMsg, setUnloadMsg] = useState<string | null>(null);

  const handleUnload = async () => {
    setUnloading(true);
    setUnloadMsg(null);
    try {
      const res = await onUnloadGpu();
      if (res && Array.isArray(res.unloaded)) {
        setUnloadMsg(
          res.unloaded.length > 0
            ? `Unloaded ${res.unloaded.length} model${res.unloaded.length === 1 ? '' : 's'} from VRAM.`
            : 'VRAM is already clear.',
        );
      } else {
        setUnloadMsg('Unload requested.');
      }
    } catch (err) {
      setUnloadMsg(err instanceof Error ? err.message : 'Failed to unload VRAM.');
    } finally {
      setUnloading(false);
    }
  };

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Keep state synced on close/cancel + Safari light-dismiss fallback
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

    const needsFallback =
      typeof HTMLDialogElement !== 'undefined' && !('closedBy' in HTMLDialogElement.prototype);

    const handleBackdropClick = (event: MouseEvent) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!inside) dialog.close();
    };

    if (needsFallback) {
      dialog.addEventListener('click', handleBackdropClick);
    }

    return () => {
      dialog.removeEventListener('close', handleClose);
      dialog.removeEventListener('cancel', handleCancel);
      if (needsFallback) {
        dialog.removeEventListener('click', handleBackdropClick);
      }
    };
  }, [onClose]);

  const vramUsed = runtime?.vram_used_mb ?? null;
  const vramTotal = runtime?.vram_total_mb ?? null;
  const gpuUtilPct = runtime?.gpu_util_pct ?? null;
  const vramPct =
    vramUsed !== null && vramTotal !== null && vramTotal > 0
      ? Math.min(100, Math.max(0, (vramUsed / vramTotal) * 100))
      : 0;

  const repairModel = selectedModel || runtime?.llm_model || 'verispec-gemma4:e4b';
  const riskModel = runtime?.risk_model ?? runtime?.llm_model ?? repairModel;

  const modelOptions = Array.from(
    new Set(
      [
        ...(runtime?.available_models ?? []),
        runtime?.llm_model && runtime.llm_model !== 'deterministic-mock'
          ? runtime.llm_model
          : '',
        selectedModel,
      ].filter(Boolean),
    ),
  );

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: 'any' } as Record<string, unknown>)}
      aria-labelledby={titleId}
      className="verispec-dialog"
    >
      <div className="flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-[var(--vs-border)] px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] text-[var(--vs-ink)]">
              <Cpu className="h-4 w-4" />
            </div>
            <div>
              <h2
                id={titleId}
                className="text-[15px] font-semibold leading-tight text-[var(--vs-ink)]"
              >
                Runtime &amp; Models
              </h2>
              <p className="text-[11.5px] text-[var(--vs-muted)]">
                Local GPU backend, CEGIS repair model, and AI risk overview model.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={onRefreshRuntime}
              title="Refresh hardware status"
              aria-label="Refresh hardware status"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => dialogRef.current?.close()}
              aria-label="Close runtime settings"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Body */}
        <div className="thin-scroll space-y-5 px-5 py-4">
          {/* Active Models */}
          <section className="grid grid-cols-1 gap-4 border-b border-[var(--vs-border)] pb-4 sm:grid-cols-2">
            <div>
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--vs-subtle)]">
                CEGIS Repair Model
              </div>
              <div className="mt-1 font-mono text-[12.5px] font-semibold text-[var(--vs-ink)]">
                {useMockLlm ? 'deterministic-mock' : repairModel}
              </div>
              <p className="mt-0.5 text-[11px] text-[var(--vs-muted)]">
                Used for bounded counterexample-guided claim patching.
              </p>
            </div>
            <div>
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--vs-subtle)]">
                AI Risk Overview Model
              </div>
              <div className="mt-1 font-mono text-[12.5px] font-semibold text-[var(--vs-ink)]">
                {riskModel}
              </div>
              <p className="mt-0.5 text-[11px] text-[var(--vs-muted)]">
                Set <code className="font-mono text-[var(--vs-ink)]">VERISPEC_RISK_MODEL</code> to hot-swap a dedicated ~2B model.
              </p>
            </div>
          </section>

          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
            {/* Hardware Telemetry */}
            <section className="space-y-2.5">
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--vs-subtle)]">
                Hardware
              </div>

              <div className="space-y-2.5 text-xs">
                <div>
                  <div className="text-[11px] text-[var(--vs-muted)]">GPU Device</div>
                  <div className="mt-0.5 font-mono text-[12px] font-medium text-[var(--vs-ink)]">
                    {runtime?.gpu_name ?? 'Not detected'}
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-[var(--vs-muted)]">Local Model Server</div>
                  <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[12px]">
                    <span
                      className={`h-2 w-2 rounded-full ${
                        runtime?.ollama_available ? 'bg-emerald-500' : 'bg-zinc-400'
                      }`}
                    />
                    <span
                      className={
                        runtime?.ollama_available
                          ? 'text-emerald-700 dark:text-emerald-400'
                          : 'text-[var(--vs-muted)]'
                      }
                    >
                      {runtime?.ollama_available ? 'Connected' : 'Offline / Mock'}
                    </span>
                  </div>
                </div>

                {vramUsed !== null && vramTotal !== null && (
                  <div className="space-y-1.5 border-t border-[var(--vs-border)] pt-2.5">
                    <div className="flex items-center justify-between font-mono text-[11px] tabular-nums">
                      <span className="text-[var(--vs-muted)]">VRAM</span>
                      <span className="text-[var(--vs-ink)]">
                        {Math.round(vramUsed).toLocaleString()} /{' '}
                        {Math.round(vramTotal).toLocaleString()} MB ({vramPct.toFixed(0)}%)
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--vs-border)]">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          vramPct > 90
                            ? 'bg-rose-500'
                            : vramPct > 75
                              ? 'bg-amber-500'
                              : 'bg-emerald-500'
                        }`}
                        style={{ width: `${vramPct}%` }}
                      />
                    </div>
                  </div>
                )}

                {gpuUtilPct !== null && (
                  <div className="flex items-center justify-between font-mono text-[11px] tabular-nums">
                    <span className="text-[var(--vs-muted)]">Core Load</span>
                    <span className="text-[var(--vs-ink)]">{Math.round(gpuUtilPct)}%</span>
                  </div>
                )}

                <div className="space-y-1.5 border-t border-[var(--vs-border)] pt-2.5">
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="text-[var(--vs-muted)]">Keep-Alive Policy</span>
                    <span className="font-mono text-[var(--vs-ink)]">
                      {runtime?.keep_alive
                        ? `Auto-unload (${runtime.keep_alive})`
                        : 'Auto-unload after 30s idle'}
                    </span>
                  </div>

                  <div>
                    <div className="text-[11px] text-[var(--vs-muted)]">Loaded in VRAM</div>
                    {runtime?.loaded_models && runtime.loaded_models.length > 0 ? (
                      <div className="mt-1 flex flex-wrap gap-1">
                        {runtime.loaded_models.map((m) => (
                          <span
                            key={m}
                            className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] text-emerald-800 dark:text-emerald-300"
                          >
                            {m}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <div className="mt-0.5 font-mono text-[10.5px] text-[var(--vs-subtle)]">
                        None (idle)
                      </div>
                    )}
                  </div>

                  {runtime?.llm_base_url && (
                    <div className="flex items-center justify-between gap-2 text-[11px]">
                      <span className="text-[var(--vs-muted)]">Model Endpoint</span>
                      <span className="truncate font-mono text-[var(--vs-ink)]">
                        {runtime.llm_base_url}
                      </span>
                    </div>
                  )}

                  {authUser?.role === 'admin' && (
                    <>
                      <button
                        type="button"
                        onClick={() => void handleUnload()}
                        disabled={unloading || !runtime?.ollama_available}
                        className="mt-1 inline-flex h-7 w-full items-center justify-center gap-1.5 rounded-md border border-[var(--vs-border-strong)] bg-[var(--vs-canvas)] px-2.5 text-[11.5px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)] disabled:opacity-45"
                      >
                        {unloading ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Trash2 className="h-3.5 w-3.5 text-[var(--vs-muted)]" />
                        )}
                        <span>{unloading ? 'Unloading VRAM...' : 'Unload GPU VRAM'}</span>
                      </button>

                      {unloadMsg && (
                        <div className="font-mono text-[10.5px] text-[var(--vs-muted)]">
                          {unloadMsg}
                        </div>
                      )}
                    </>
                  )}
                </div>
              </div>
            </section>

            {/* Engine Toggle */}
            <section className="space-y-2.5">
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--vs-subtle)]">
                Repair Mode
              </div>

              <div className="grid grid-cols-1 gap-2">
                <button
                  type="button"
                  onClick={() => onToggleMockLlm(false)}
                  className={`rounded-md border px-3 py-2 text-left transition-colors ${
                    !useMockLlm
                      ? 'border-[var(--vs-accent)] bg-[var(--vs-accent)] text-[var(--vs-accent-ink)]'
                      : 'border-[var(--vs-border)] bg-transparent text-[var(--vs-muted)] hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]'
                  }`}
                >
                  <div className="text-xs font-semibold">Live Ollama GPU</div>
                  <div
                    className={`mt-0.5 text-[11px] ${
                      !useMockLlm ? 'opacity-75' : 'text-[var(--vs-subtle)]'
                    }`}
                  >
                    Runs selected fine-tuned SLM locally
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => onToggleMockLlm(true)}
                  className={`rounded-md border px-3 py-2 text-left transition-colors ${
                    useMockLlm
                      ? 'border-[var(--vs-accent)] bg-[var(--vs-accent)] text-[var(--vs-accent-ink)]'
                      : 'border-[var(--vs-border)] bg-transparent text-[var(--vs-muted)] hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)]'
                  }`}
                >
                  <div className="text-xs font-semibold">Deterministic Mock</div>
                  <div
                    className={`mt-0.5 text-[11px] ${
                      useMockLlm ? 'opacity-75' : 'text-[var(--vs-subtle)]'
                    }`}
                  >
                    Instant zero-GPU offline baseline
                  </div>
                </button>
              </div>

              {!useMockLlm && (
                <div className="space-y-1 pt-0.5">
                  <label
                    htmlFor="runtime-model-select"
                    className="text-[11px] font-medium text-[var(--vs-muted)]"
                  >
                    Model Override
                  </label>
                  {modelOptions.length > 0 ? (
                    <select
                      id="runtime-model-select"
                      value={selectedModel}
                      onChange={(e) => onSelectModel(e.target.value)}
                      className="h-8 w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2.5 font-mono text-[11px] text-[var(--vs-ink)] outline-none focus:border-[var(--vs-border-strong)]"
                    >
                      {modelOptions.map((model) => (
                        <option
                          key={model}
                          value={model}
                          className="bg-[var(--vs-surface)] text-[var(--vs-ink)]"
                        >
                          {model}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      id="runtime-model-select"
                      type="text"
                      value={selectedModel}
                      onChange={(e) => onSelectModel(e.target.value)}
                      placeholder="verispec-gemma4:e4b"
                      className="h-8 w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2.5 font-mono text-[11px] text-[var(--vs-ink)] outline-none focus:border-[var(--vs-border-strong)]"
                    />
                  )}
                </div>
              )}
            </section>
          </div>

          {/* Max Auto-Fix Rounds Slider */}
          <section className="space-y-1.5 border-t border-[var(--vs-border)] pt-4">
            <div className="flex items-center justify-between text-xs">
              <label
                htmlFor="max-rounds-range"
                className="font-medium text-[var(--vs-muted)]"
              >
                Max Auto-Fix Rounds
              </label>
              <span className="font-mono font-semibold tabular-nums text-[var(--vs-ink)]">
                {maxRounds}
              </span>
            </div>
            <input
              id="max-rounds-range"
              type="range"
              min={1}
              max={6}
              step={1}
              value={maxRounds}
              onChange={(e) => onChangeMaxRounds(Number(e.target.value))}
              className="vs-range w-full"
            />
            <div className="flex justify-between font-mono text-[10px] text-[var(--vs-subtle)]">
              <span>1</span>
              <span>default 3</span>
              <span>6</span>
            </div>
          </section>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between border-t border-[var(--vs-border)] bg-[var(--vs-canvas)] px-5 py-3">
          <span className="font-mono text-[11px] text-[var(--vs-muted)]">
            VeriSpec v{runtime?.version ?? '0.1.0'}
          </span>
          <button
            type="button"
            onClick={() => dialogRef.current?.close()}
            className="inline-flex h-8 items-center rounded-md bg-[var(--vs-accent)] px-4 text-xs font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90"
          >
            Done
          </button>
        </div>
      </div>
    </dialog>
  );
}
