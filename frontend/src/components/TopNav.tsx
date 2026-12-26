import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import {
  Activity,
  CircleHelp,
  ExternalLink,
  LogOut,
  Menu,
  Moon,
  Plus,
  Search,
  Settings,
  Shield,
  ShieldCheck,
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
  const navMenuId = useId();
  const userPopoverId = useId();

  const headerRef = useRef<HTMLElement | null>(null);
  const headerInnerRef = useRef<HTMLDivElement | null>(null);
  const leftClusterRef = useRef<HTMLDivElement | null>(null);
  const rightClusterRef = useRef<HTMLDivElement | null>(null);
  const navMenuRef = useRef<HTMLUListElement | null>(null);
  const userPopoverRef = useRef<HTMLDivElement | null>(null);

  const [isWide, setIsWide] = useState(true);
  const [fallbackNavOpen, setFallbackNavOpen] = useState(false);

  const isWideRef = useRef(true);
  const lastCollapsedWidthRef = useRef<number | null>(null);
  const rafRef = useRef<number | null>(null);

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

  const hideUserPopover = () => {
    const el = userPopoverRef.current as (HTMLDivElement & { hidePopover?: () => void }) | null;
    try {
      el?.hidePopover?.();
    } catch {
      // Ignore if popover API unsupported
    }
  };

  const hideNavMenu = useCallback(() => {
    setFallbackNavOpen(false);
    const el = navMenuRef.current as (HTMLUListElement & { hidePopover?: () => void }) | null;
    try {
      el?.hidePopover?.();
    } catch {
      // Ignore if popover API unsupported or not open
    }
  }, []);

  const measureHeader = useCallback((force = false) => {
    const headerEl = headerRef.current;
    const innerEl = headerInnerRef.current;
    const menuEl = navMenuRef.current as (HTMLUListElement & { showPopover?: () => void }) | null;
    if (!headerEl || !innerEl || !menuEl) return;

    const currentWidth = headerEl.clientWidth;
    if (
      !force &&
      !isWideRef.current &&
      lastCollapsedWidthRef.current !== null &&
      currentWidth <= lastCollapsedWidthRef.current
    ) {
      return;
    }

    let wasOpen = false;
    try {
      wasOpen = menuEl.matches(':popover-open');
    } catch {
      wasOpen = false;
    }

    headerEl.classList.add('is-measuring', 'is-wide');
    menuEl.removeAttribute('popover');

    const leftEl = leftClusterRef.current;
    const rightEl = rightClusterRef.current;
    const innerStyle = window.getComputedStyle(innerEl);
    const padX =
      (Number.parseFloat(innerStyle.paddingLeft) || 0) +
      (Number.parseFloat(innerStyle.paddingRight) || 0);
    const availableWidth = Math.max(0, innerEl.clientWidth - padX);
    const safeGap = 20;
    const requiredWidth =
      leftEl && rightEl
        ? leftEl.getBoundingClientRect().width + rightEl.getBoundingClientRect().width + safeGap
        : innerEl.scrollWidth;

    const fits =
      requiredWidth <= availableWidth + 1 && innerEl.scrollWidth <= innerEl.clientWidth + 1;

    if (fits) {
      headerEl.classList.add('is-wide');
      menuEl.removeAttribute('popover');
      lastCollapsedWidthRef.current = null;
      setFallbackNavOpen(false);
    } else {
      headerEl.classList.remove('is-wide');
      menuEl.setAttribute('popover', 'auto');
      lastCollapsedWidthRef.current = currentWidth;
      if (wasOpen) {
        try {
          menuEl.showPopover?.();
        } catch {
          // Ignore if popover cannot be reopened
        }
      }
    }

    if (isWideRef.current !== fits) {
      isWideRef.current = fits;
      setIsWide(fits);
    }

    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    rafRef.current = requestAnimationFrame(() => {
      headerEl.classList.remove('is-measuring');
      rafRef.current = null;
    });
  }, []);

  useLayoutEffect(() => {
    measureHeader(true);
  }, [measureHeader, prCount, authUser, runtime?.loaded_models?.length, runtime?.llm_ready, useMockLlm]);

  useEffect(() => {
    const headerEl = headerRef.current;
    const menuEl = navMenuRef.current;
    const leftEl = leftClusterRef.current;
    const rightEl = rightClusterRef.current;
    if (!headerEl || !menuEl) return;

    const onWindowResize = () => measureHeader(true);
    window.addEventListener('resize', onWindowResize);
    if (typeof document !== 'undefined' && document.fonts?.ready) {
      void document.fonts.ready.then(() => measureHeader(true));
    }

    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver((entries) => {
        const force = entries.some(
          (entry) =>
            entry.target === menuEl || entry.target === leftEl || entry.target === rightEl,
        );
        measureHeader(force);
      });

      observer.observe(headerEl);
      observer.observe(menuEl);
      if (leftEl) observer.observe(leftEl);
      if (rightEl) observer.observe(rightEl);
    }

    return () => {
      window.removeEventListener('resize', onWindowResize);
      observer?.disconnect();
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [measureHeader]);

  const handleMenuBtnClick = () => {
    const el = navMenuRef.current;
    if (el && !('showPopover' in el)) {
      setFallbackNavOpen((prev) => !prev);
    }
  };

  return (
    <header
      ref={headerRef}
      className={`vs-site-header${isWide ? ' is-wide' : ''}`}
    >
      <div ref={headerInnerRef} className="vs-header-inner">
        {/* Left: Brand + single adaptive <nav> */}
        <div
          ref={leftClusterRef}
          className="flex h-full shrink-0 items-center gap-4 whitespace-nowrap sm:gap-5"
        >
          <button
            type="button"
            onClick={() => onNavigate('/review')}
            className="flex min-h-[30px] shrink-0 items-center gap-2 whitespace-nowrap text-[var(--vs-ink)] transition-opacity hover:opacity-80"
            aria-label="VeriSpec home"
          >
            <ShieldCheck
              className="h-[18px] w-[18px] shrink-0 text-[var(--vs-ink)]"
              strokeWidth={2.1}
              aria-hidden="true"
            />
            <span className="text-[14px] font-semibold tracking-tight">VeriSpec</span>
          </button>

          <nav aria-label="Primary navigation" className="flex h-full shrink-0 items-center">
            <button
              type="button"
              className="vs-nav-menu-btn"
              {...({ popovertarget: navMenuId } as Record<string, unknown>)}
              aria-controls={navMenuId}
              aria-label="Open navigation menu"
              onClick={handleMenuBtnClick}
            >
              <Menu className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Menu</span>
            </button>

            <ul
              id={navMenuId}
              ref={navMenuRef}
              className={`vs-nav-menu${fallbackNavOpen ? ' is-fallback-open' : ''}`}
            >
              {NAV_ITEMS.map((item) => {
                const selected = activeRoute === item.route;
                return (
                  <li key={item.route} className="shrink-0">
                    <button
                      type="button"
                      aria-current={selected ? 'page' : undefined}
                      onClick={() => {
                        hideNavMenu();
                        onNavigate(item.route);
                      }}
                      className="vs-nav-link"
                    >
                      <span>{item.label}</span>
                      {item.route === '/prs' && (
                        <span className="font-mono text-[11px] tabular-nums text-[var(--vs-subtle)]">
                          {prCount}
                        </span>
                      )}
                    </button>
                  </li>
                );
              })}

              {/* Secondary utilities shown only when nav is collapsed into popover */}
              <li className="vs-nav-collapsed-only my-1 border-t border-[var(--vs-border)]" aria-hidden="true" />
              <li className="vs-nav-collapsed-only">
                <button
                  type="button"
                  onClick={() => {
                    hideNavMenu();
                    onOpenGuide();
                  }}
                  className="vs-nav-link text-[12.5px]"
                >
                  <span className="inline-flex items-center gap-2">
                    <CircleHelp className="h-3.5 w-3.5 shrink-0 text-[var(--vs-subtle)]" aria-hidden="true" />
                    <span>Quick Guide</span>
                  </span>
                </button>
              </li>
              <li className="vs-nav-collapsed-only">
                <button
                  type="button"
                  onClick={() => {
                    hideNavMenu();
                    onOpenCommandPalette();
                  }}
                  className="vs-nav-link text-[12.5px]"
                >
                  <span className="inline-flex items-center gap-2">
                    <Search className="h-3.5 w-3.5 shrink-0 text-[var(--vs-subtle)]" aria-hidden="true" />
                    <span>Command Palette</span>
                  </span>
                  <kbd className="font-mono text-[10px] text-[var(--vs-subtle)]">⌘K</kbd>
                </button>
              </li>
              {IS_STATIC_DEMO ? (
                <li className="vs-nav-collapsed-only">
                  <a
                    href="https://github.com/sanidhyaagrawal17/verispec"
                    target="_blank"
                    rel="noopener noreferrer"
                    onClick={hideNavMenu}
                    className="vs-nav-link text-[12.5px]"
                  >
                    <span className="inline-flex items-center gap-2">
                      <ExternalLink className="h-3.5 w-3.5 shrink-0 text-[var(--vs-subtle)]" aria-hidden="true" />
                      <span>Self-host on GitHub</span>
                    </span>
                  </a>
                </li>
              ) : (
                <li className="vs-nav-collapsed-only">
                  <button
                    type="button"
                    onClick={() => {
                      hideNavMenu();
                      onOpenRuntime();
                    }}
                    className="vs-nav-link text-[12.5px]"
                  >
                    <span className="inline-flex items-center gap-2">
                      <Activity className="h-3.5 w-3.5 shrink-0 text-[var(--vs-subtle)]" aria-hidden="true" />
                      <span>Runtime &amp; GPU</span>
                    </span>
                    <span className="inline-flex items-center gap-1.5 font-mono text-[10.5px] text-[var(--vs-subtle)]">
                      <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${statusDot}`} />
                      {statusText}
                    </span>
                  </button>
                </li>
              )}
            </ul>
          </nav>
        </div>

        {/* Right: Progressive-priority actions & utilities */}
        <div
          ref={rightClusterRef}
          className="flex shrink-0 items-center gap-1.5 whitespace-nowrap sm:gap-2"
        >
          <button
            type="button"
            onClick={onOpenCommandPalette}
            className="hidden h-[30px] min-w-[30px] shrink-0 items-center gap-2 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2.5 text-[12px] text-[var(--vs-muted)] transition-colors hover:border-[var(--vs-border-strong)] hover:text-[var(--vs-ink)] lg:inline-flex"
            aria-label="Open command palette"
            title="Open command palette (Ctrl/Cmd+K)"
          >
            <Search className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <kbd className="font-mono text-[10.5px] text-[var(--vs-subtle)]">⌘K</kbd>
          </button>

          <button
            type="button"
            onClick={onOpenGuide}
            className="inline-flex h-[30px] min-h-[30px] min-w-[30px] shrink-0 items-center justify-center gap-1.5 rounded-md px-2 text-[12px] text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
            aria-label="Open quick guide"
            title="Open quick guide"
          >
            <CircleHelp className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span className="hidden xl:inline">Guide</span>
          </button>

          <button
            type="button"
            onClick={onOpenNewPr}
            className="inline-flex h-[30px] min-h-[30px] min-w-[30px] shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md bg-[var(--vs-accent)] px-2.5 text-[12px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90"
          >
            <Plus className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Check PR</span>
          </button>

          <div className="mx-0.5 hidden h-4 w-px shrink-0 bg-[var(--vs-border)] lg:block" aria-hidden="true" />

          {!IS_STATIC_DEMO && (
            <button
              type="button"
              onClick={onOpenRuntime}
              className="hidden h-[30px] min-w-[30px] shrink-0 items-center gap-1.5 rounded-md px-2 text-[11.5px] font-medium text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)] lg:inline-flex"
              aria-label={`Runtime status: ${statusText}`}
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
                className="hidden h-[30px] min-w-[30px] shrink-0 items-center gap-1 rounded-md border border-[var(--vs-border)] px-2 font-mono text-[10.5px] text-[var(--vs-muted)] transition-colors hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-700 dark:hover:text-rose-300 xl:inline-flex"
                title={`Unload ${runtime.loaded_models.length} loaded model(s) from GPU VRAM`}
                aria-label="Unload GPU VRAM"
              >
                <Trash2 className="h-3 w-3 shrink-0" aria-hidden="true" />
                <span>Unload VRAM</span>
              </button>
            )}

          {IS_STATIC_DEMO ? (
            <div className="flex shrink-0 items-center gap-1.5">
              <span className="hidden h-[26px] shrink-0 items-center rounded-full border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2.5 font-mono text-[10.5px] font-medium text-[var(--vs-ink)] lg:inline-flex">
                Static Showcase
              </span>
              <a
                href="https://github.com/sanidhyaagrawal17/verispec"
                target="_blank"
                rel="noopener noreferrer"
                className="hidden h-[30px] shrink-0 items-center gap-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2.5 text-[12px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)] xl:inline-flex"
              >
                <span>Self-host</span>
                <ExternalLink className="h-3 w-3 shrink-0 text-[var(--vs-subtle)]" aria-hidden="true" />
              </a>
            </div>
          ) : !authUser ? (
            <div className="flex shrink-0 items-center gap-1.5">
              <span className="hidden shrink-0 rounded-full border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2 py-0.5 font-mono text-[10.5px] font-medium text-[var(--vs-subtle)] xl:inline-flex">
                Demo Sandbox
              </span>
              <button
                type="button"
                onClick={() => onOpenAuth('signin')}
                className="inline-flex h-[30px] min-h-[30px] shrink-0 items-center whitespace-nowrap rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2.5 text-[12px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
              >
                Sign in
              </button>
            </div>
          ) : (
            <>
              <button
                type="button"
                {...({ popovertarget: userPopoverId } as Record<string, unknown>)}
                className="vs-user-trigger inline-flex h-[30px] min-h-[30px] w-[30px] min-w-[30px] shrink-0 items-center justify-center rounded-full border border-[var(--vs-border-strong)] bg-[var(--vs-canvas)] font-mono text-[11px] font-semibold text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
                aria-label="Open account menu"
                title={`${authUser.display_name || authUser.email} (${authUser.role})`}
              >
                {userInitials(authUser)}
              </button>
              <div
                ref={userPopoverRef}
                id={userPopoverId}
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
                      hideUserPopover();
                      onNavigate('/account');
                    }}
                    className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-[12.5px] text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
                  >
                    <Settings className="h-3.5 w-3.5 shrink-0 text-[var(--vs-subtle)]" aria-hidden="true" />
                    <span>Account &amp; GitHub</span>
                  </button>
                  {authUser.role === 'admin' && (
                    <button
                      type="button"
                      onClick={() => {
                        hideUserPopover();
                        onNavigate('/admin');
                      }}
                      className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-[12.5px] text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
                    >
                      <Shield className="h-3.5 w-3.5 shrink-0 text-emerald-500" aria-hidden="true" />
                      <span>Admin Console</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      hideUserPopover();
                      onSignOut();
                    }}
                    className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-[12.5px] text-rose-700 transition-colors hover:bg-rose-500/10 dark:text-rose-300"
                  >
                    <LogOut className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>Sign out</span>
                  </button>
                </div>
              </div>
            </>
          )}

          <button
            type="button"
            onClick={onToggleTheme}
            className="inline-flex h-[30px] min-h-[30px] w-[30px] min-w-[30px] shrink-0 items-center justify-center rounded-md text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
            aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
            title={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
          >
            {theme === 'light' ? (
              <Moon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            ) : (
              <Sun className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>
    </header>
  );
}
