import { useEffect, useId, useRef, useState } from 'react';
import { AlertCircle, Loader2, ShieldCheck, X } from 'lucide-react';
import { postLogin, postRegister } from '../api';
import type { AuthUser } from '../types';

export interface AuthModalProps {
  open: boolean;
  initialMode?: 'signin' | 'signup';
  onClose: () => void;
  onAuthenticated: (user: AuthUser, csrfToken: string) => void;
}

type AuthTab = 'signin' | 'signup';

export function AuthModal({
  open,
  initialMode = 'signin',
  onClose,
  onAuthenticated,
}: AuthModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();
  const errorId = useId();

  const [tab, setTab] = useState<AuthTab>(initialMode);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Sign-In state
  const [loginEmail, setLoginEmail] = useState('');
  const [loginPassword, setLoginPassword] = useState('');
  const [loginDirty, setLoginDirty] = useState(false);

  // Sign-Up state
  const [regName, setRegName] = useState('');
  const [regOrg, setRegOrg] = useState('');
  const [regEmail, setRegEmail] = useState('');
  const [regPassword, setRegPassword] = useState('');
  const [regDirty, setRegDirty] = useState(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      setTab(initialMode);
      setError(null);
      setLoginDirty(false);
      setRegDirty(false);
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open, initialMode]);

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

    const hasClosedBy =
      typeof HTMLDialogElement !== 'undefined' && 'closedBy' in HTMLDialogElement.prototype;
    const handleClick = (e: MouseEvent) => {
      if (hasClosedBy || e.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        e.clientX >= rect.left &&
        e.clientX <= rect.right &&
        e.clientY >= rect.top &&
        e.clientY <= rect.bottom;
      if (!inside) dialog.close();
    };
    dialog.addEventListener('click', handleClick);

    return () => {
      dialog.removeEventListener('close', handleClose);
      dialog.removeEventListener('cancel', handleCancel);
      dialog.removeEventListener('click', handleClick);
    };
  }, [onClose]);

  const handleSignIn = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoginDirty(true);
    setError(null);

    if (!loginEmail.trim() || !loginPassword) {
      setError('Enter both your email address and password.');
      return;
    }

    setBusy(true);
    try {
      const res = await postLogin({
        email: loginEmail.trim(),
        password: loginPassword,
      });
      setLoginPassword('');
      onAuthenticated(res.user, res.csrf_token);
      dialogRef.current?.close();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to sign in.');
    } finally {
      setBusy(false);
    }
  };

  const handleSignUp = async (e: React.FormEvent) => {
    e.preventDefault();
    setRegDirty(true);
    setError(null);

    if (!regEmail.trim() || !regPassword) {
      setError('Email and password are required.');
      return;
    }
    if (regPassword.length < 10 || !/[A-Za-z]/.test(regPassword) || !/\d/.test(regPassword)) {
      setError('Password must be at least 10 characters and include a letter and a digit.');
      return;
    }

    setBusy(true);
    try {
      const res = await postRegister({
        email: regEmail.trim(),
        password: regPassword,
        display_name: regName.trim() || undefined,
        org_name: regOrg.trim() || undefined,
      });
      setRegPassword('');
      onAuthenticated(res.user, res.csrf_token);
      dialogRef.current?.close();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to create account.');
    } finally {
      setBusy(false);
    }
  };

  const loginEmailInvalid = loginDirty && !loginEmail.trim().includes('@');
  const loginPasswordInvalid = loginDirty && loginPassword.length === 0;
  const regEmailInvalid = regDirty && !regEmail.trim().includes('@');
  const regPasswordInvalid =
    regDirty &&
    (regPassword.length < 10 || !/[A-Za-z]/.test(regPassword) || !/\d/.test(regPassword));

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: 'any' } as Record<string, unknown>)}
      aria-labelledby={titleId}
      className="verispec-dialog w-[min(460px,calc(100vw-2rem))] overflow-hidden"
    >
      <div className="flex flex-col">
        {/* Header */}
        <div className="flex items-start justify-between border-b border-[var(--vs-border)] px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)]">
              <ShieldCheck className="h-4 w-4 text-[var(--vs-ink)]" />
            </div>
            <div>
              <h2 id={titleId} className="text-[15px] font-semibold text-[var(--vs-ink)]">
                {tab === 'signin' ? 'Sign in to VeriSpec' : 'Create your account'}
              </h2>
              <p className="text-[12px] text-[var(--vs-muted)]">
                {tab === 'signin'
                  ? 'Access your isolated workspace and GitHub vault.'
                  : 'Isolated tenant ledger with encrypted GitHub tokens.'}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => dialogRef.current?.close()}
            aria-label="Close authentication modal"
            className="flex h-8 w-8 items-center justify-center rounded-md text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Mode Tabs */}
        <div
          role="tablist"
          aria-label="Authentication mode"
          className="vs-tablist gap-5 border-b border-[var(--vs-border)] bg-[var(--vs-canvas)] px-5"
        >
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'signin'}
            onClick={() => {
              setTab('signin');
              setError(null);
            }}
            className="vs-tab py-2.5 text-[12.5px]"
          >
            Sign In
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'signup'}
            onClick={() => {
              setTab('signup');
              setError(null);
            }}
            className="vs-tab py-2.5 text-[12.5px]"
          >
            Create Account
          </button>
        </div>

        {/* Accessible live error container */}
        <div
          id={errorId}
          aria-live="polite"
          aria-atomic="true"
          className={error ? 'px-5 pt-4' : 'sr-only'}
        >
          {error && (
            <div className="flex items-start gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[12px] text-rose-700 dark:text-rose-300">
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>{error}</span>
            </div>
          )}
        </div>

        {/* Separate Sign-In Form */}
        {tab === 'signin' && (
          <form onSubmit={(e) => void handleSignIn(e)} noValidate className="space-y-3.5 px-5 py-4">
            <div>
              <label
                htmlFor="vs-login-email"
                className="mb-1 block text-[12px] font-medium text-[var(--vs-muted)]"
              >
                Email
              </label>
              <input
                id="vs-login-email"
                name="username"
                type="email"
                autoComplete="username"
                spellCheck={false}
                required
                aria-invalid={loginEmailInvalid ? 'true' : 'false'}
                aria-describedby={error ? errorId : undefined}
                value={loginEmail}
                onChange={(e) => setLoginEmail(e.target.value)}
                placeholder="you@company.com"
                className="w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 text-[13px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none aria-[invalid=true]:border-rose-500"
              />
            </div>

            <div>
              <label
                htmlFor="vs-login-password"
                className="mb-1 block text-[12px] font-medium text-[var(--vs-muted)]"
              >
                Password
              </label>
              <input
                id="vs-login-password"
                name="password"
                type="password"
                autoComplete="current-password"
                required
                aria-invalid={loginPasswordInvalid ? 'true' : 'false'}
                aria-describedby={error ? errorId : undefined}
                value={loginPassword}
                onChange={(e) => setLoginPassword(e.target.value)}
                placeholder="Enter your password"
                className="w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 text-[13px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none aria-[invalid=true]:border-rose-500"
              />
            </div>

            <div className="pt-1">
              <button
                type="submit"
                disabled={busy}
                className="inline-flex w-full items-center justify-center gap-2 rounded-md bg-[var(--vs-accent)] px-4 py-2 text-[13px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90 disabled:opacity-50"
              >
                {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                <span>Sign In</span>
              </button>
            </div>
          </form>
        )}

        {/* Separate Create Account Form */}
        {tab === 'signup' && (
          <form onSubmit={(e) => void handleSignUp(e)} noValidate className="space-y-3.5 px-5 py-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="vs-reg-name"
                  className="mb-1 block text-[12px] font-medium text-[var(--vs-muted)]"
                >
                  Display name
                </label>
                <input
                  id="vs-reg-name"
                  name="name"
                  type="text"
                  autoComplete="name"
                  value={regName}
                  onChange={(e) => setRegName(e.target.value)}
                  placeholder="Alex Rivera"
                  className="w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 text-[13px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
                />
              </div>
              <div>
                <label
                  htmlFor="vs-reg-org"
                  className="mb-1 block text-[12px] font-medium text-[var(--vs-muted)]"
                >
                  Workspace / Org
                </label>
                <input
                  id="vs-reg-org"
                  name="organization"
                  type="text"
                  autoComplete="organization"
                  value={regOrg}
                  onChange={(e) => setRegOrg(e.target.value)}
                  placeholder="Acme Engineering"
                  className="w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 text-[13px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
                />
              </div>
            </div>

            <div>
              <label
                htmlFor="vs-reg-email"
                className="mb-1 block text-[12px] font-medium text-[var(--vs-muted)]"
              >
                Email
              </label>
              <input
                id="vs-reg-email"
                name="username"
                type="email"
                autoComplete="username"
                spellCheck={false}
                required
                aria-invalid={regEmailInvalid ? 'true' : 'false'}
                aria-describedby={error ? errorId : undefined}
                value={regEmail}
                onChange={(e) => setRegEmail(e.target.value)}
                placeholder="you@company.com"
                className="w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 text-[13px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none aria-[invalid=true]:border-rose-500"
              />
            </div>

            <div>
              <label
                htmlFor="vs-reg-password"
                className="mb-1 block text-[12px] font-medium text-[var(--vs-muted)]"
              >
                Password
              </label>
              <input
                id="vs-reg-password"
                name="new-password"
                type="password"
                autoComplete="new-password"
                required
                aria-invalid={regPasswordInvalid ? 'true' : 'false'}
                aria-describedby={error ? errorId : undefined}
                value={regPassword}
                onChange={(e) => setRegPassword(e.target.value)}
                placeholder="At least 10 characters"
                className="w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 text-[13px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none aria-[invalid=true]:border-rose-500"
              />
              <p className="mt-1.5 text-[11px] text-[var(--vs-subtle)]">
                Requires 10+ characters with at least one letter and one digit. First local account
                becomes Admin when bootstrap is enabled.
              </p>
            </div>

            <div className="pt-1">
              <button
                type="submit"
                disabled={busy}
                className="inline-flex w-full items-center justify-center gap-2 rounded-md bg-[var(--vs-accent)] px-4 py-2 text-[13px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90 disabled:opacity-50"
              >
                {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                <span>Create Account</span>
              </button>
            </div>
          </form>
        )}
      </div>
    </dialog>
  );
}
