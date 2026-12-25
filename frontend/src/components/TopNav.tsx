import { useId, useRef } from 'react';
import {
  CircleHelp,
  ExternalLink,
  LogOut,
  Moon,
  Plus,
  Search,
  Settings,
  ShieldCheck,
  Shield,
  Sun,
  Trash2,
} from 'lucide-react';
import { IS_STATIC_DEMO } from '../api';
import type { ActiveRoute, AuthUser, RuntimeInfo, ThemeMode } from '../types';

export interface TopNavProps {
  activeRoute: ActiveRoute;
  onNavigate: (route: ActiveRoute) => void;
  prCount: number;
  runtime: RuntimeInfo | null;
  runtimeLoading: boolean;
  runtimeError: string | null;
  useMockLlm: boolean;
  theme: ThemeMode;
  authUser: AuthUser | null;
  onToggleTheme: () => void;
  onOpenCommandPalette: () => void;
  onOpenGuide: () => void;
  onOpenNewPr: () => void;
  onOpenRuntime: () => void;
  onUnloadGpu?: () => Promise<unknown>;
  onOpenAuth: (mode?: 'signin' | 'signup') => void;
  onSignOut: () => void;
}

const NAV_ITEMS: { route: ActiveRoute; label: string }[] = [
  { route: '/review', label: 'Review' },
  { route: '/prs', label: 'Pull Requests' },
  { route: '/insights', label: 'Insights' },
];

function shortGpuLabel(runtime: RuntimeInfo | null): string {
  if (!runtime?.gpu_name) return 'Local';
  const match = runtime.gpu_name.match(/(RTX\s*\d{4}(?:\s*Ti)?|GTX\s*\d{4}|M[1-4](?:\s*Pro|\s*Max)?)/i);
  return match ? match[1].replace(/\s+/g, ' ').trim() : runtime.gpu_name.slice(0, 14);
}

function userInitials(user: AuthUser): string {
  const base = (user.display_name || user.email || 'U').trim();
  const parts = base.split(/[\s._-]+/).filter(Boolean);
  if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
  return base.slice(0, 2).toUpperCase();
}

export function TopNav({
  activeRoute,
  onNavigate,
  prCount,
  runtime,
  runtimeLoading,
  runtimeError,
  useMockLlm,
  theme,
  authUser,
  onToggleTheme,
  onOpenCommandPalette,
  onOpenGuide,
  onOpenNewPr,
  onOpenRuntime,
  onUnloadGpu,
  onOpenAuth,
  onSignOut,
}: TopNavProps) {
  const popoverId = useId();
  const popoverRef = useRef<HTMLDivElement | null>(null);

  let statusText = 'Connecting…';
  let statusDot = 'bg-zinc-400 vs-pulse';

  if (runtimeLoading && !runtime && !runtimeError) {
    statusText = 'Connecting…';
    statusDot = 'bg-zinc-400 vs-pulse';
  } else if (useMockLlm) {
    statusText = 'Mock';
    statusDot = 'bg-amber-500';
  } else if (runtimeError && !runtime) {
    statusText = 'Offline';
    statusDot = 'bg-rose-500';
  } else if (runtime) {
    const gpu = shortGpuLabel(runtime);
    if (runtime.ollama_available && runtime.llm_ready) {
      statusText = `${gpu} · Ready`;
      statusDot = 'bg-emerald-500';
    } else if (runtime.llm_mode === 'mock') {
      statusText = 'Mock';
      statusDot = 'bg-amber-500';
    } else {
      statusText = `${gpu} · Idle`;
      statusDot = 'bg-zinc-400';
    }
  }

  const hidePopover = () => {
    const el = popoverRef.current as (HTMLDivElement & { hidePopover?: () => void }) | null;
    try {
      el?.hidePopover?.();
    } catch {
      // Ignore if popover API unsupported
    }
  };

  return (
    <header className="sticky top-0 z-30 flex h-12 shrink-0 items-center justify-between gap-4 border-b border-[var(--vs-border)] bg-[var(--vs-surface)] px-4">
      {/* Left: Brand + flat hairline-underlined nav */}
      <div className="flex h-full min-w-0 items-center gap-6">
        <button
          type="button"
          onClick={() => onNavigate('/review')}
          className="flex shrink-0 items-center gap-2 text-[var(--vs-ink)] transition-opacity hover:opacity-80"
          aria-label="VeriSpec home"
        >
          <ShieldCheck className="h-[18px] w-[18px] text-[var(--vs-ink)]" strokeWidth={2.1} />
          <span className="text-[14px] font-semibold tracking-tight">VeriSpec</span>
        </button>

        <nav aria-label="Primary navigation" className="flex h-full items-stretch">
          <div role="tablist" aria-label="Views" className="vs-tablist h-full gap-5">
            {NAV_ITEMS.map((item) => {
              const selected = activeRoute === item.route;
              return (
                <button
                  key={item.route}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  onClick={() => onNavigate(item.route)}
                  className="vs-tab h-full px-0.5 text-[13px]"
                >
                  <span>{item.label}</span>
                  {item.route === '/prs' && (
                    <span className="font-mono text-[11px] tabular-nums text-[var(--vs-subtle)]">
                      {prCount}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </nav>
      </div>

      {/* Right: Search, Guide, Single primary CTA, Auth / Account, GPU status, Theme */}
      <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
        <button
          type="button"
          onClick={onOpenCommandPalette}
          className="hidden h-[30px] items-center gap-2 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2.5 text-[12px] text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)] md:inline-flex"
          title="Open command palette (Ctrl/Cmd+K)"
        >
          <Search className="h-3.5 w-3.5" />
          <kbd className="font-mono text-[10.5px] text-[var(--vs-subtle)]">⌘K</kbd>
        </button>

        <button
          type="button"
          onClick={onOpenGuide}
          className="inline-flex h-[30px] items-center gap-1.5 rounded-md px-2 text-[12px] text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
          title="Open quick guide"
        >
          <CircleHelp className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">Guide</span>
        </button>

        <button
          type="button"
          onClick={onOpenNewPr}
          className="inline-flex h-[30px] items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-2.5 text-[12px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90"
        >
          <Plus className="h-3.5 w-3.5" />
          <span>Check PR</span>
        </button>

        <div className="mx-0.5 hidden h-4 w-px bg-[var(--vs-border)] sm:block" />

        {!IS_STATIC_DEMO && (
          <button
            type="button"
            onClick={onOpenRuntime}
            className="hidden h-[30px] items-center gap-1.5 rounded-md px-2 text-[11.5px] font-medium text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)] lg:inline-flex"
            title="Inspect local runtime & GPU status"
          >
            <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${statusDot}`} />
            <span className="font-mono">{statusText}</span>
          </button>
        )}

        {!IS_STATIC_DEMO &&
          authUser?.role === 'admin' &&
          onUnloadGpu &&
          runtime?.loaded_models &&
          runtime.loaded_models.length > 0 && (
            <button
              type="button"
              onClick={() => void onUnloadGpu()}
              className="hidden h-[30px] items-center gap-1 rounded-md border border-[var(--vs-border)] px-2 font-mono text-[10.5px] text-[var(--vs-muted)] transition-colors hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-700 dark:hover:text-rose-300 lg:inline-flex"
              title={`Unload ${runtime.loaded_models.length} loaded model(s) from GPU VRAM`}
              aria-label="Unload GPU VRAM"
            >
              <Trash2 className="h-3 w-3" />
              <span>Unload VRAM</span>
            </button>
          )}

        {/* Auth state / Static Showcase pill */}
        {IS_STATIC_DEMO ? (
          <div className="flex items-center gap-1.5">
            <span className="inline-flex h-[26px] items-center rounded-full border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2.5 font-mono text-[10.5px] font-medium text-[var(--vs-ink)]">
              Static Showcase
            </span>
            <a
              href="https://github.com/sanidhyaagrawal17/verispec"
              target="_blank"
              rel="noreferrer"
              className="hidden h-[30px] items-center gap-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2.5 text-[12px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)] sm:inline-flex"
            >
              <span>Self-host</span>
              <ExternalLink className="h-3 w-3 text-[var(--vs-subtle)]" />
            </a>
          </div>
        ) : !authUser ? (
          <div className="flex items-center gap-1.5">
            <span className="hidden rounded-full border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2 py-0.5 font-mono text-[10.5px] font-medium text-[var(--vs-subtle)] xl:inline-flex">
              Demo Sandbox
            </span>
            <button
              type="button"
              onClick={() => onOpenAuth('signin')}
              className="inline-flex h-[30px] items-center rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2.5 text-[12px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
            >
              Sign in
            </button>
          </div>
        ) : (
          <>
            <button
              type="button"
              {...({ popovertarget: popoverId } as Record<string, unknown>)}
              className="vs-user-trigger inline-flex h-[30px] w-[30px] items-center justify-center rounded-full border border-[var(--vs-border-strong)] bg-[var(--vs-canvas)] font-mono text-[11px] font-semibold text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
              aria-label="Open account menu"
              title={`${authUser.display_name || authUser.email} (${authUser.role})`}
            >
              {userInitials(authUser)}
            </button>
            <div
              ref={popoverRef}
              id={popoverId}
              {...({ popover: 'auto' } as Record<string, unknown>)}
              className="vs-user-popover"
            >
              <div className="border-b border-[var(--vs-border)] px-2.5 py-2">
                <div className="truncate text-[12.5px] font-semibold text-[var(--vs-ink)]">
                  {authUser.display_name || authUser.email}
                </div>
                <div className="truncate font-mono text-[11px] text-[var(--vs-muted)]">
                  {authUser.email}
                </div>
                <div className="mt-1.5 flex items-center gap-1.5 font-mono text-[10px]">
                  <span className="rounded bg-[var(--vs-hover)] px-1.5 py-0.5 uppercase text-[var(--vs-ink)]">
                    {authUser.role}
                  </span>
                  {authUser.org_name && (
                    <span className="truncate text-[var(--vs-subtle)]">{authUser.org_name}</span>
                  )}
                </div>
              </div>
              <div className="mt-1 space-y-0.5">
                <button
                  type="button"
                  onClick={() => {
                    hidePopover();
                    onNavigate('/account');
                  }}
                  className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-[12.5px] text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
                >
                  <Settings className="h-3.5 w-3.5 text-[var(--vs-subtle)]" />
                  <span>Account &amp; GitHub</span>
                </button>
                {authUser.role === 'admin' && (
                  <button
                    type="button"
                    onClick={() => {
                      hidePopover();
                      onNavigate('/admin');
                    }}
                    className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-[12.5px] text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
                  >
                    <Shield className="h-3.5 w-3.5 text-emerald-500" />
                    <span>Admin Console</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    hidePopover();
                    onSignOut();
                  }}
                  className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-[12.5px] text-rose-700 transition-colors hover:bg-rose-500/10 dark:text-rose-300"
                >
                  <LogOut className="h-3.5 w-3.5" />
                  <span>Sign out</span>
                </button>
              </div>
            </div>
          </>
        )}

        <button
          type="button"
          onClick={onToggleTheme}
          className="inline-flex h-[30px] w-[30px] items-center justify-center rounded-md text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
          aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
          title={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
        >
          {theme === 'light' ? <Moon className="h-3.5 w-3.5" /> : <Sun className="h-3.5 w-3.5" />}
        </button>
      </div>
    </header>
  );
}
