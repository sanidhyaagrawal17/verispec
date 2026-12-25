import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  ArrowUpRight,
  Check,
  CheckCircle2,
  Copy,
  ExternalLink,
  GitBranch,
  KeyRound,
  Loader2,
  Lock,
  MonitorSmartphone,
  Plus,
  RefreshCw,
  Search,
  Shield,
  ShieldCheck,
  Trash2,
  Unlink,
  User,
} from 'lucide-react';
import {
  deleteAccountApiKey,
  deleteAccountSession,
  deleteGithubDisconnect,
  getAccountApiKeys,
  getAccountSessions,
  getGithubOAuthStart,
  getGithubRepos,
  getGithubStatus,
  patchAccountProfile,
  postAccountApiKey,
  postGithubConnectPat,
} from '../api';
import type {
  AccountApiKeyItem,
  AccountSessionItem,
  AuthUser,
  GitHubRepoItem,
  GitHubStatusResponse,
} from '../types';

export interface AccountViewProps {
  user: AuthUser | null;
  githubFlashMessage?: string | null;
  onDismissGithubFlash?: () => void;
  onOpenAuth: (mode?: 'signin' | 'signup') => void;
  onUserUpdated: (user: AuthUser) => void;
  onOpenCheckPrWithRepo: (fullName: string) => void;
}

function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function AccountView({
  user,
  githubFlashMessage,
  onDismissGithubFlash,
  onOpenAuth,
  onUserUpdated,
  onOpenCheckPrWithRepo,
}: AccountViewProps) {
  // Profile
  const [displayName, setDisplayName] = useState(user?.display_name ?? '');
  const [savingProfile, setSavingProfile] = useState(false);
  const [profileMsg, setProfileMsg] = useState<string | null>(null);
  const [profileErr, setProfileErr] = useState<string | null>(null);

  // GitHub Vault
  const [ghStatus, setGhStatus] = useState<GitHubStatusResponse | null>(null);
  const [ghLoading, setGhLoading] = useState(false);
  const [patInput, setPatInput] = useState('');
  const [connectingPat, setConnectingPat] = useState(false);
  const [disconnectingGh, setDisconnectingGh] = useState(false);
  const [ghError, setGhError] = useState<string | null>(null);
  const [ghNotice, setGhNotice] = useState<string | null>(null);

  // GitHub Repos
  const [repos, setRepos] = useState<GitHubRepoItem[]>([]);
  const [reposLoading, setReposLoading] = useState(false);
  const [repoSearch, setRepoSearch] = useState('');

  // API Keys
  const [apiKeys, setApiKeys] = useState<AccountApiKeyItem[]>([]);
  const [keysLoading, setKeysLoading] = useState(false);
  const [newKeyName, setNewKeyName] = useState('');
  const [creatingKey, setCreatingKey] = useState(false);
  const [freshRawKey, setFreshRawKey] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState(false);
  const [keyError, setKeyError] = useState<string | null>(null);

  // Sessions
  const [sessions, setSessions] = useState<AccountSessionItem[]>([]);
  const [sessionsLoading, setSessionsLoading] = useState(false);
  const [sessionError, setSessionError] = useState<string | null>(null);

  useEffect(() => {
    setDisplayName(user?.display_name ?? '');
  }, [user?.display_name]);

  const loadGithubAndRepos = useCallback(async () => {
    if (!user) return;
    setGhLoading(true);
    setGhError(null);
    try {
      const status = await getGithubStatus();
      setGhStatus(status);
      if (status.connected) {
        setReposLoading(true);
        try {
          const r = await getGithubRepos('', 100);
          setRepos(r.repos);
        } catch (err) {
          setGhError(err instanceof Error ? err.message : 'Unable to load GitHub repositories.');
        } finally {
          setReposLoading(false);
        }
      } else {
        setRepos([]);
      }
    } catch (err) {
      setGhError(err instanceof Error ? err.message : 'Unable to load GitHub status.');
    } finally {
      setGhLoading(false);
    }
  }, [user]);

  const loadApiKeys = useCallback(async () => {
    if (!user) return;
    setKeysLoading(true);
    setKeyError(null);
    try {
      const res = await getAccountApiKeys();
      setApiKeys(res.api_keys);
    } catch (err) {
      setKeyError(err instanceof Error ? err.message : 'Unable to load API keys.');
    } finally {
      setKeysLoading(false);
    }
  }, [user]);

  const loadSessions = useCallback(async () => {
    if (!user) return;
    setSessionsLoading(true);
    setSessionError(null);
    try {
      const res = await getAccountSessions();
      setSessions(res.sessions);
    } catch (err) {
      setSessionError(err instanceof Error ? err.message : 'Unable to load active sessions.');
    } finally {
      setSessionsLoading(false);
    }
  }, [user]);

  useEffect(() => {
    if (!user) return;
    void loadGithubAndRepos();
    void loadApiKeys();
    void loadSessions();
  }, [user, loadGithubAndRepos, loadApiKeys, loadSessions]);

  const filteredRepos = useMemo(() => {
    const q = repoSearch.trim().toLowerCase();
    if (!q) return repos;
    return repos.filter(
      (r) =>
        r.full_name.toLowerCase().includes(q) ||
        r.language.toLowerCase().includes(q) ||
        r.description.toLowerCase().includes(q),
    );
  }, [repos, repoSearch]);

  if (!user) {
    return (
      <div className="mx-auto flex w-full max-w-2xl flex-col items-center justify-center px-6 py-24 text-center">
        <div className="mb-4 flex h-11 w-11 items-center justify-center rounded-lg border border-[var(--vs-border)] bg-[var(--vs-surface)]">
          <User className="h-5 w-5 text-[var(--vs-ink)]" />
        </div>
        <h1 className="text-[18px] font-semibold text-[var(--vs-ink)]">
          Account &amp; GitHub Vault
        </h1>
        <p className="mt-2 max-w-md text-[13px] text-[var(--vs-muted)]">
          Sign in to isolate your verification ledger, store an encrypted GitHub token for private
          repositories, and manage API keys.
        </p>
        <div className="mt-6 flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => onOpenAuth('signin')}
            className="rounded-md bg-[var(--vs-accent)] px-4 py-2 text-[13px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90"
          >
            Sign In
          </button>
          <button
            type="button"
            onClick={() => onOpenAuth('signup')}
            className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-4 py-2 text-[13px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
          >
            Create Account
          </button>
        </div>
      </div>
    );
  }

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!displayName.trim()) return;
    setSavingProfile(true);
    setProfileMsg(null);
    setProfileErr(null);
    try {
      const res = await patchAccountProfile({ display_name: displayName.trim() });
      onUserUpdated(res.user);
      setProfileMsg('Profile updated.');
    } catch (err) {
      setProfileErr(err instanceof Error ? err.message : 'Unable to update profile.');
    } finally {
      setSavingProfile(false);
    }
  };

  const handleConnectPat = async (e: React.FormEvent) => {
    e.preventDefault();
    const token = patInput.trim();
    if (!token) return;
    setConnectingPat(true);
    setGhError(null);
    setGhNotice(null);
    try {
      const saved = await postGithubConnectPat(token);
      setPatInput('');
      setGhStatus((prev) => ({
        ...saved,
        oauth_configured: prev?.oauth_configured ?? false,
      }));
      setGhNotice(`Connected @${saved.github_login ?? 'github'} and encrypted token with AES-256-GCM.`);
      await loadGithubAndRepos();
    } catch (err) {
      setGhError(err instanceof Error ? err.message : 'Failed to verify GitHub token.');
    } finally {
      setConnectingPat(false);
    }
  };

  const handleDisconnectGh = async () => {
    setDisconnectingGh(true);
    setGhError(null);
    setGhNotice(null);
    try {
      await deleteGithubDisconnect();
      setRepos([]);
      setGhStatus((prev) => ({
        connected: false,
        oauth_configured: prev?.oauth_configured ?? false,
        github_login: null,
        auth_method: null,
        token_masked: null,
        scopes: [],
      }));
      setGhNotice('GitHub token removed from the encrypted vault.');
    } catch (err) {
      setGhError(err instanceof Error ? err.message : 'Failed to disconnect GitHub.');
    } finally {
      setDisconnectingGh(false);
    }
  };

  const handleCreateApiKey = async (e: React.FormEvent) => {
    e.preventDefault();
    const name = newKeyName.trim();
    if (!name) return;
    setCreatingKey(true);
    setKeyError(null);
    setFreshRawKey(null);
    try {
      const created = await postAccountApiKey({ name });
      setNewKeyName('');
      setFreshRawKey(created.api_key);
      await loadApiKeys();
    } catch (err) {
      setKeyError(err instanceof Error ? err.message : 'Unable to create API key.');
    } finally {
      setCreatingKey(false);
    }
  };

  const handleCopyFreshKey = async () => {
    if (!freshRawKey) return;
    try {
      await navigator.clipboard.writeText(freshRawKey);
      setCopiedKey(true);
      window.setTimeout(() => setCopiedKey(false), 1800);
    } catch {
      // Clipboard may be blocked in non-HTTPS contexts
    }
  };

  const handleRevokeKey = async (keyId: string) => {
    setKeyError(null);
    try {
      await deleteAccountApiKey(keyId);
      await loadApiKeys();
    } catch (err) {
      setKeyError(err instanceof Error ? err.message : 'Unable to revoke API key.');
    }
  };

  const handleRevokeSession = async (sessionId: string) => {
    setSessionError(null);
    try {
      await deleteAccountSession(sessionId);
      await loadSessions();
    } catch (err) {
      setSessionError(err instanceof Error ? err.message : 'Unable to revoke session.');
    }
  };

  return (
    <div className="mx-auto w-full max-w-5xl space-y-6 px-4 py-6 sm:px-6">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-3 border-b border-[var(--vs-border)] pb-4">
        <div>
          <h1 className="text-[18px] font-semibold tracking-tight text-[var(--vs-ink)]">
            Account &amp; GitHub Vault
          </h1>
          <p className="mt-0.5 text-[12.5px] text-[var(--vs-muted)]">
            Manage your isolated tenant identity, encrypted GitHub credentials, API keys, and active
            sessions.
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2.5 py-1 font-mono text-[11px] font-medium text-[var(--vs-muted)]">
          <ShieldCheck className="h-3.5 w-3.5 text-emerald-500" />
          <span>Tenant isolated · {user.org_slug ?? user.org_id ?? 'workspace'}</span>
        </span>
      </div>

      {githubFlashMessage && (
        <div className="flex items-center justify-between gap-3 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2.5 text-[12.5px] text-emerald-800 dark:text-emerald-300">
          <span className="inline-flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>{githubFlashMessage}</span>
          </span>
          {onDismissGithubFlash && (
            <button
              type="button"
              onClick={onDismissGithubFlash}
              className="text-[11.5px] font-medium underline underline-offset-2 opacity-80 hover:opacity-100"
            >
              Dismiss
            </button>
          )}
        </div>
      )}

      {/* 1. Profile & Tenant Isolation */}
      <section className="rounded-lg border border-[var(--vs-border)] bg-[var(--vs-surface)]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--vs-border)] px-5 py-3.5">
          <div className="flex items-center gap-2">
            <User className="h-4 w-4 text-[var(--vs-subtle)]" />
            <h2 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
              Profile &amp; Tenant Isolation
            </h2>
          </div>
          <span
            className={`inline-flex items-center rounded-full px-2 py-0.5 font-mono text-[10.5px] font-medium uppercase tracking-wide ${
              user.role === 'admin'
                ? 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                : 'bg-[var(--vs-hover)] text-[var(--vs-muted)]'
            }`}
          >
            {user.role}
          </span>
        </div>

        <div className="grid grid-cols-1 gap-5 p-5 md:grid-cols-2">
          <dl className="space-y-3 text-[12.5px]">
            <div className="flex items-baseline justify-between gap-4 border-b border-[var(--vs-border)] pb-2">
              <dt className="text-[var(--vs-muted)]">Email</dt>
              <dd className="font-mono text-[12px] text-[var(--vs-ink)]">{user.email}</dd>
            </div>
            <div className="flex items-baseline justify-between gap-4 border-b border-[var(--vs-border)] pb-2">
              <dt className="text-[var(--vs-muted)]">Organization</dt>
              <dd className="font-medium text-[var(--vs-ink)]">{user.org_name ?? '—'}</dd>
            </div>
            <div className="flex items-baseline justify-between gap-4 border-b border-[var(--vs-border)] pb-2">
              <dt className="text-[var(--vs-muted)]">Org Slug</dt>
              <dd className="font-mono text-[12px] text-[var(--vs-ink)]">{user.org_slug ?? '—'}</dd>
            </div>
            <div className="flex items-baseline justify-between gap-4">
              <dt className="text-[var(--vs-muted)]">Tenant ID</dt>
              <dd className="font-mono text-[11.5px] text-[var(--vs-subtle)]">
                {user.org_id ?? '—'}
              </dd>
            </div>
          </dl>

          <form onSubmit={(e) => void handleSaveProfile(e)} className="space-y-3">
            <div>
              <label
                htmlFor="vs-profile-name"
                className="mb-1 block text-[12px] font-medium text-[var(--vs-muted)]"
              >
                Display Name
              </label>
              <div className="flex gap-2">
                <input
                  id="vs-profile-name"
                  type="text"
                  value={displayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                  className="min-w-0 flex-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-1.5 text-[13px] text-[var(--vs-ink)] focus:border-[var(--vs-border-strong)] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={savingProfile || !displayName.trim()}
                  className="inline-flex shrink-0 items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-3 py-1.5 text-[12.5px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90 disabled:opacity-50"
                >
                  {savingProfile && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  <span>Save</span>
                </button>
              </div>
            </div>
            {profileMsg && (
              <p className="text-[12px] text-emerald-700 dark:text-emerald-300">{profileMsg}</p>
            )}
            {profileErr && (
              <p className="text-[12px] text-rose-700 dark:text-rose-300">{profileErr}</p>
            )}
            <p className="text-[11.5px] text-[var(--vs-subtle)]">
              Credentials are protected with scrypt (n=16384, r=8, p=1) and HttpOnly SameSite=Lax
              sessions with CSRF double-submit verification.
            </p>
          </form>
        </div>
      </section>

      {/* 2. GitHub Vault & Private Repos */}
      <section className="rounded-lg border border-[var(--vs-border)] bg-[var(--vs-surface)]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--vs-border)] px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Lock className="h-4 w-4 text-[var(--vs-subtle)]" />
            <h2 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
              GitHub Vault &amp; Private Repositories
            </h2>
          </div>
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1 rounded border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2 py-0.5 font-mono text-[10.5px] font-medium text-[var(--vs-muted)]">
              <Shield className="h-3 w-3 text-emerald-500" />
              AES-256-GCM
            </span>
            <button
              type="button"
              onClick={() => void loadGithubAndRepos()}
              disabled={ghLoading || reposLoading}
              className="inline-flex items-center gap-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-2 py-1 text-[11.5px] text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)] disabled:opacity-50"
            >
              <RefreshCw className={`h-3 w-3 ${ghLoading || reposLoading ? 'animate-spin' : ''}`} />
              Refresh
            </button>
          </div>
        </div>

        <div className="space-y-4 p-5">
          {ghError && (
            <div className="flex items-start gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[12px] text-rose-700 dark:text-rose-300">
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>{ghError}</span>
            </div>
          )}

          {ghNotice && (
            <div className="flex items-start gap-2 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-[12px] text-emerald-800 dark:text-emerald-300">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>{ghNotice}</span>
            </div>
          )}

          {ghStatus?.connected ? (
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-4 py-3">
              <div className="flex min-w-0 items-center gap-3">
                {ghStatus.avatar_url ? (
                  <img
                    src={ghStatus.avatar_url}
                    alt={ghStatus.github_login ?? 'GitHub'}
                    className="h-9 w-9 rounded-full border border-[var(--vs-border)]"
                  />
                ) : (
                  <div className="flex h-9 w-9 items-center justify-center rounded-full border border-[var(--vs-border)] bg-[var(--vs-surface)] font-mono text-[12px] font-semibold">
                    {(ghStatus.github_login ?? 'GH').slice(0, 2).toUpperCase()}
                  </div>
                )}
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[13px] font-semibold text-[var(--vs-ink)]">
                      @{ghStatus.github_login}
                    </span>
                    <span className="rounded bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase text-emerald-700 dark:text-emerald-300">
                      Connected via {ghStatus.auth_method ?? 'pat'}
                    </span>
                  </div>
                  <div className="mt-0.5 flex flex-wrap items-center gap-2 font-mono text-[11px] text-[var(--vs-muted)]">
                    <span>Token: {ghStatus.token_masked ?? '••••'}</span>
                    {ghStatus.scopes.length > 0 && (
                      <span>· scopes: {ghStatus.scopes.join(', ')}</span>
                    )}
                  </div>
                </div>
              </div>
              <button
                type="button"
                onClick={() => void handleDisconnectGh()}
                disabled={disconnectingGh}
                className="inline-flex items-center gap-1.5 rounded-md border border-rose-500/30 bg-[var(--vs-surface)] px-3 py-1.5 text-[12px] font-medium text-rose-700 transition-colors hover:bg-rose-500/10 disabled:opacity-50 dark:text-rose-300"
              >
                {disconnectingGh ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Unlink className="h-3.5 w-3.5" />
                )}
                Disconnect
              </button>
            </div>
          ) : (
            <div className="space-y-3 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h3 className="text-[12.5px] font-semibold text-[var(--vs-ink)]">
                    Connect a Personal Access Token (PAT)
                  </h3>
                  <p className="mt-0.5 text-[12px] text-[var(--vs-muted)]">
                    Grant <code className="font-mono text-[11px]">repo</code> scope (or fine-grained
                    Contents + Pull Requests read) to browse private repositories in the PR checker
                    dropdown.
                  </p>
                </div>
                {ghStatus?.oauth_configured && (
                  <a
                    href={getGithubOAuthStart()}
                    className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-[var(--vs-border-strong)] bg-[var(--vs-surface)] px-3 py-1.5 text-[12px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    Connect with GitHub OAuth
                  </a>
                )}
              </div>

              <form onSubmit={(e) => void handleConnectPat(e)} className="flex flex-wrap gap-2">
                <input
                  type="password"
                  autoComplete="off"
                  spellCheck={false}
                  value={patInput}
                  onChange={(e) => setPatInput(e.target.value)}
                  placeholder="ghp_… or github_pat_…"
                  className="min-w-[220px] flex-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3 py-2 font-mono text-[12px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={connectingPat || patInput.trim().length < 8}
                  className="inline-flex shrink-0 items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-3.5 py-2 text-[12.5px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90 disabled:opacity-50"
                >
                  {connectingPat ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Lock className="h-3.5 w-3.5" />
                  )}
                  Encrypt &amp; Connect
                </button>
              </form>
            </div>
          )}

          {/* Connected Repositories Preview */}
          {ghStatus?.connected && (
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-[12px] font-semibold text-[var(--vs-ink)]">
                  Accessible Repositories ({repos.length})
                </div>
                <div className="relative w-full sm:w-64">
                  <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--vs-subtle)]" />
                  <input
                    type="text"
                    value={repoSearch}
                    onChange={(e) => setRepoSearch(e.target.value)}
                    placeholder="Filter repos…"
                    className="w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] py-1.5 pl-8 pr-2.5 text-[12px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
                  />
                </div>
              </div>

              {reposLoading ? (
                <div className="flex items-center gap-2 py-6 text-[12.5px] text-[var(--vs-muted)]">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Loading repositories from GitHub…
                </div>
              ) : filteredRepos.length === 0 ? (
                <div className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-4 py-6 text-center text-[12.5px] text-[var(--vs-muted)]">
                  {repos.length === 0
                    ? 'No repositories returned for this token.'
                    : `No repositories match "${repoSearch}".`}
                </div>
              ) : (
                <div className="table-wrapper rounded-md border border-[var(--vs-border)]">
                  <table className="vs-table md:table-fixed">
                    <thead>
                      <tr>
                        <th className="w-[46%]">Repository</th>
                        <th className="w-[14%]">Visibility</th>
                        <th className="w-[16%]">Branch</th>
                        <th className="w-[24%] text-right">Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredRepos.map((repo) => (
                        <tr key={repo.full_name}>
                          <th>
                            <div className="truncate font-mono text-[12px] text-[var(--vs-ink)]">
                              {repo.full_name}
                            </div>
                            {repo.description && (
                              <div className="truncate text-[11px] font-normal text-[var(--vs-subtle)]">
                                {repo.description}
                              </div>
                            )}
                          </th>
                          <td>
                            <span
                              className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                                repo.private
                                  ? 'bg-amber-500/10 text-amber-700 dark:text-amber-300'
                                  : 'bg-[var(--vs-hover)] text-[var(--vs-muted)]'
                              }`}
                            >
                              {repo.private && <Lock className="h-2.5 w-2.5" />}
                              {repo.private ? 'Private' : 'Public'}
                            </span>
                          </td>
                          <td>
                            <span className="inline-flex items-center gap-1 font-mono text-[11px] text-[var(--vs-muted)]">
                              <GitBranch className="h-3 w-3 shrink-0" />
                              <span className="truncate">{repo.default_branch}</span>
                            </span>
                          </td>
                          <td className="text-right">
                            <button
                              type="button"
                              onClick={() => onOpenCheckPrWithRepo(repo.full_name)}
                              className="inline-flex items-center gap-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)]"
                            >
                              <span>Open in Check PR</span>
                              <ArrowUpRight className="h-3 w-3" />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      {/* 3. Personal API Keys */}
      <section className="rounded-lg border border-[var(--vs-border)] bg-[var(--vs-surface)]">
        <div className="flex items-center gap-2 border-b border-[var(--vs-border)] px-5 py-3.5">
          <KeyRound className="h-4 w-4 text-[var(--vs-subtle)]" />
          <h2 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">Personal API Keys</h2>
        </div>

        <div className="space-y-4 p-5">
          <form onSubmit={(e) => void handleCreateApiKey(e)} className="flex flex-wrap gap-2">
            <input
              type="text"
              value={newKeyName}
              onChange={(e) => setNewKeyName(e.target.value)}
              placeholder="Key name (e.g. GitHub Actions CI)"
              className="min-w-[200px] flex-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-1.5 text-[12.5px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
            />
            <button
              type="submit"
              disabled={creatingKey || !newKeyName.trim()}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-3 py-1.5 text-[12.5px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90 disabled:opacity-50"
            >
              {creatingKey ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Plus className="h-3.5 w-3.5" />
              )}
              Create Key
            </button>
          </form>

          {keyError && (
            <div className="flex items-start gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[12px] text-rose-700 dark:text-rose-300">
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>{keyError}</span>
            </div>
          )}

          {freshRawKey && (
            <div className="space-y-1.5 rounded-md border border-emerald-500/30 bg-emerald-500/10 p-3">
              <div className="text-[12px] font-semibold text-emerald-800 dark:text-emerald-300">
                Copy your API key now — it will not be shown again.
              </div>
              <div className="flex items-center gap-2">
                <code className="min-w-0 flex-1 overflow-x-auto rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2.5 py-1.5 font-mono text-[11.5px] text-[var(--vs-ink)]">
                  {freshRawKey}
                </code>
                <button
                  type="button"
                  onClick={() => void handleCopyFreshKey()}
                  className="inline-flex shrink-0 items-center gap-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2.5 py-1.5 text-[12px] font-medium text-[var(--vs-ink)] hover:bg-[var(--vs-hover)]"
                >
                  {copiedKey ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : <Copy className="h-3.5 w-3.5" />}
                  {copiedKey ? 'Copied' : 'Copy'}
                </button>
              </div>
            </div>
          )}

          {keysLoading ? (
            <div className="text-[12.5px] text-[var(--vs-muted)]">Loading API keys…</div>
          ) : apiKeys.length === 0 ? (
            <div className="text-[12.5px] text-[var(--vs-muted)]">No API keys created yet.</div>
          ) : (
            <div className="table-wrapper rounded-md border border-[var(--vs-border)]">
              <table className="vs-table md:table-fixed">
                <thead>
                  <tr>
                    <th className="w-[28%]">Name</th>
                    <th className="w-[22%]">Prefix</th>
                    <th className="w-[22%]">Created</th>
                    <th className="w-[14%]">Status</th>
                    <th className="w-[14%] text-right">Action</th>
                  </tr>
                </thead>
                <tbody>
                  {apiKeys.map((k) => (
                    <tr key={k.key_id}>
                      <th className="truncate text-[12.5px] text-[var(--vs-ink)]">{k.name}</th>
                      <td className="font-mono text-[11.5px]">{k.key_prefix}…</td>
                      <td className="font-mono text-[11px]">{formatDateTime(k.created_at)}</td>
                      <td>
                        <span
                          className={`font-mono text-[10.5px] font-medium ${
                            k.revoked_at
                              ? 'text-[var(--vs-subtle)]'
                              : 'text-emerald-700 dark:text-emerald-300'
                          }`}
                        >
                          {k.revoked_at ? 'Revoked' : 'Active'}
                        </span>
                      </td>
                      <td className="text-right">
                        {!k.revoked_at && (
                          <button
                            type="button"
                            onClick={() => void handleRevokeKey(k.key_id)}
                            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11.5px] font-medium text-rose-700 transition-colors hover:bg-rose-500/10 dark:text-rose-300"
                          >
                            <Trash2 className="h-3 w-3" />
                            Revoke
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>

      {/* 4. Active Sessions */}
      <section className="rounded-lg border border-[var(--vs-border)] bg-[var(--vs-surface)]">
        <div className="flex items-center gap-2 border-b border-[var(--vs-border)] px-5 py-3.5">
          <MonitorSmartphone className="h-4 w-4 text-[var(--vs-subtle)]" />
          <h2 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">Active Sessions</h2>
        </div>

        <div className="space-y-3 p-5">
          {sessionError && (
            <div className="flex items-start gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[12px] text-rose-700 dark:text-rose-300">
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>{sessionError}</span>
            </div>
          )}

          {sessionsLoading ? (
            <div className="text-[12.5px] text-[var(--vs-muted)]">Loading sessions…</div>
          ) : sessions.length === 0 ? (
            <div className="text-[12.5px] text-[var(--vs-muted)]">No active sessions found.</div>
          ) : (
            <div className="table-wrapper rounded-md border border-[var(--vs-border)]">
              <table className="vs-table md:table-fixed">
                <thead>
                  <tr>
                    <th className="w-[42%]">Client / User Agent</th>
                    <th className="w-[18%]">IP</th>
                    <th className="w-[24%]">Created</th>
                    <th className="w-[16%] text-right">Action</th>
                  </tr>
                </thead>
                <tbody>
                  {sessions.map((s) => (
                    <tr key={s.session_id}>
                      <th>
                        <div className="flex items-center gap-2">
                          <span className="truncate font-mono text-[11.5px] text-[var(--vs-ink)]">
                            {s.user_agent || 'Browser session'}
                          </span>
                          {s.is_current && (
                            <span className="shrink-0 rounded bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                              Current
                            </span>
                          )}
                        </div>
                      </th>
                      <td className="font-mono text-[11.5px]">{s.ip_address || '—'}</td>
                      <td className="font-mono text-[11px]">{formatDateTime(s.created_at)}</td>
                      <td className="text-right">
                        <button
                          type="button"
                          onClick={() => void handleRevokeSession(s.session_id)}
                          className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11.5px] font-medium text-rose-700 transition-colors hover:bg-rose-500/10 dark:text-rose-300"
                        >
                          <Trash2 className="h-3 w-3" />
                          Revoke
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
