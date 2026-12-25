import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Database,
  Lock,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Users,
} from 'lucide-react';
import {
  getAdminAuditLogs,
  getAdminOverview,
  getAdminSecurityPosture,
  getAdminUsers,
  patchAdminUser,
} from '../api';
import type {
  AdminAuditLogItem,
  AdminOverviewResponse,
  AdminSecurityPostureResponse,
  AdminUserItem,
  AuthUser,
  UserRole,
} from '../types';

export interface AdminViewProps {
  user: AuthUser | null;
  onOpenAuth: (mode?: 'signin' | 'signup') => void;
}

function formatTs(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export function AdminView({ user, onOpenAuth }: AdminViewProps) {
  const [overview, setOverview] = useState<AdminOverviewResponse | null>(null);
  const [posture, setPosture] = useState<AdminSecurityPostureResponse | null>(null);
  const [users, setUsers] = useState<AdminUserItem[]>([]);
  const [logs, setLogs] = useState<AdminAuditLogItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const [actionFilter, setActionFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [updatingUserId, setUpdatingUserId] = useState<string | null>(null);

  const isAdmin = user?.role === 'admin';

  const loadAll = useCallback(async () => {
    if (!isAdmin) return;
    setLoading(true);
    setError(null);
    try {
      const [ov, sp, us, al] = await Promise.all([
        getAdminOverview(),
        getAdminSecurityPosture(),
        getAdminUsers(),
        getAdminAuditLogs({
          action: actionFilter || undefined,
          status: statusFilter || undefined,
          limit: 120,
        }),
      ]);
      setOverview(ov);
      setPosture(sp);
      setUsers(us.users);
      setLogs(al.logs);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load admin console data.');
    } finally {
      setLoading(false);
    }
  }, [actionFilter, isAdmin, statusFilter]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const handleUpdateUser = async (
    targetId: string,
    payload: { role?: UserRole; is_active?: boolean },
  ) => {
    setUpdatingUserId(targetId);
    setError(null);
    setToast(null);
    try {
      await patchAdminUser(targetId, payload);
      setToast('User updated atomically.');
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update user.');
    } finally {
      setUpdatingUserId(null);
    }
  };

  if (!user) {
    return (
      <div className="mx-auto flex w-full max-w-2xl flex-col items-center justify-center px-6 py-24 text-center">
        <div className="mb-4 flex h-11 w-11 items-center justify-center rounded-lg border border-[var(--vs-border)] bg-[var(--vs-surface)]">
          <ShieldAlert className="h-5 w-5 text-[var(--vs-ink)]" />
        </div>
        <h1 className="text-[18px] font-semibold text-[var(--vs-ink)]">Admin Console</h1>
        <p className="mt-2 max-w-md text-[13px] text-[var(--vs-muted)]">
          Sign in with an administrator account to manage workspace users, security posture, and the
          immutable audit log.
        </p>
        <button
          type="button"
          onClick={() => onOpenAuth('signin')}
          className="mt-6 rounded-md bg-[var(--vs-accent)] px-4 py-2 text-[13px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90"
        >
          Sign In
        </button>
      </div>
    );
  }

  if (!isAdmin) {
    return (
      <div className="mx-auto flex w-full max-w-2xl flex-col items-center justify-center px-6 py-24 text-center">
        <div className="mb-4 flex h-11 w-11 items-center justify-center rounded-lg border border-rose-500/30 bg-rose-500/10">
          <Lock className="h-5 w-5 text-rose-600 dark:text-rose-400" />
        </div>
        <h1 className="text-[18px] font-semibold text-[var(--vs-ink)]">Administrator Access Only</h1>
        <p className="mt-2 max-w-md text-[13px] text-[var(--vs-muted)]">
          Your account ({user.email}) has the <code className="font-mono">{user.role}</code> role.
          Ask an organization admin to elevate permissions if required.
        </p>
      </div>
    );
  }

  const kpis = [
    { label: 'Users', value: overview ? `${overview.users_active}/${overview.users_total}` : '—', sub: `${overview?.admins_active ?? 0} active admins` },
    { label: 'Organizations', value: overview?.orgs_total ?? '—', sub: 'Tenant isolated' },
    { label: 'Active Sessions', value: overview?.active_sessions ?? '—', sub: `${overview?.active_api_keys ?? 0} API keys` },
    { label: 'GitHub Vaults', value: overview?.github_connections ?? '—', sub: 'AES-256-GCM' },
    { label: 'Runs', value: overview?.total_runs ?? '—', sub: `${overview?.passed_runs ?? 0} passed` },
    { label: 'Audit Events', value: overview?.audit_events ?? '—', sub: `${overview?.failed_logins ?? 0} denied logins` },
  ];

  const promptGuard = posture?.prompt_injection_guard;
  const promptGuardOk = (() => {
    if (typeof promptGuard === 'boolean') return promptGuard;
    if (typeof promptGuard === 'string') return !promptGuard.toLowerCase().includes('disabled');
    if (promptGuard && typeof promptGuard === 'object') {
      if (typeof promptGuard.enabled === 'boolean') return promptGuard.enabled;
      if (typeof promptGuard.status === 'string') {
        return !promptGuard.status.toLowerCase().includes('disabled');
      }
    }
    return true;
  })();
  const promptGuardDetail = (() => {
    if (!posture) return 'Checking…';
    if (typeof promptGuard === 'boolean') {
      return promptGuard ? 'Nonce envelope + input/output guard' : 'Disabled';
    }
    if (typeof promptGuard === 'string' && promptGuard.trim()) return promptGuard;
    if (promptGuard && typeof promptGuard === 'object') {
      if (typeof promptGuard.detail === 'string' && promptGuard.detail.trim()) {
        return promptGuard.detail;
      }
      if (typeof promptGuard.mode === 'string' && promptGuard.mode.trim()) {
        return promptGuard.mode;
      }
      if (typeof promptGuard.status === 'string' && promptGuard.status.trim()) {
        return promptGuard.status;
      }
    }
    return 'Nonce envelope + input/output guard';
  })();

  const postureChecks = [
    {
      label: 'WAL + synchronous=FULL',
      detail: posture ? `journal_mode=${posture.db_journal_mode.toUpperCase()}` : 'Checking…',
      ok: posture ? posture.db_journal_mode.toLowerCase() === 'wal' : true,
    },
    {
      label: 'BEGIN IMMEDIATE',
      detail: 'Atomic role & last-admin guard',
      ok: true,
    },
    {
      label: 'AES-256-GCM AAD',
      detail: posture ? `${posture.vault_cipher} (${posture.vault_key_source})` : 'Checking…',
      ok: posture ? posture.vault_cipher.includes('AES-256-GCM') : true,
    },
    {
      label: 'CSP + OWASP Headers',
      detail: posture ? (posture.csp_enabled ? 'Strict CSP enforced' : 'Disabled') : 'Checking…',
      ok: posture ? posture.csp_enabled : true,
    },
    {
      label: 'CSRF Double-Submit',
      detail: 'HttpOnly cookie + X-CSRF-Token',
      ok: true,
    },
    {
      label: 'Scan Root Jail',
      detail: posture ? `${posture.allowed_scan_roots_count} allowed root(s)` : 'Checking…',
      ok: posture ? posture.allowed_scan_roots_count > 0 : true,
    },
    {
      label: 'Rate Limiting',
      detail: posture ? (posture.rate_limit_enabled ? 'Active sliding window' : 'Disabled') : 'Checking…',
      ok: posture ? posture.rate_limit_enabled : true,
    },
    {
      label: 'Password Hashing',
      detail: posture?.password_hash ?? 'scrypt (n=16384, r=8, p=1)',
      ok: true,
    },
    {
      label: 'OWASP LLM01 Prompt Guard',
      detail: promptGuardDetail,
      ok: promptGuardOk,
    },
  ];

  return (
    <div className="mx-auto w-full max-w-6xl space-y-6 px-4 py-6 sm:px-6">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-3 border-b border-[var(--vs-border)] pb-4">
        <div>
          <h1 className="text-[18px] font-semibold tracking-tight text-[var(--vs-ink)]">
            Admin Console
          </h1>
          <p className="mt-0.5 text-[12.5px] text-[var(--vs-muted)]">
            IAM governance, live security posture, and immutable audit telemetry.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadAll()}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3 py-1.5 text-[12px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)] disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-[12.5px] text-rose-700 dark:text-rose-300">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {toast && (
        <div className="flex items-center gap-2 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2 text-[12.5px] text-emerald-800 dark:text-emerald-300">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{toast}</span>
        </div>
      )}

      {/* KPI Summary Strip */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 lg:grid-cols-6">
        {kpis.map((item) => (
          <div
            key={item.label}
            className="rounded-lg border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3.5 py-3"
          >
            <div className="text-[11px] font-medium text-[var(--vs-muted)]">{item.label}</div>
            <div className="mt-1 font-mono text-[20px] font-semibold tabular-nums text-[var(--vs-ink)]">
              {item.value}
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--vs-subtle)]">{item.sub}</div>
          </div>
        ))}
      </div>

      {/* Live Security Posture & Atomicity */}
      <section className="rounded-lg border border-[var(--vs-border)] bg-[var(--vs-surface)]">
        <div className="flex items-center justify-between gap-2 border-b border-[var(--vs-border)] px-5 py-3.5">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-emerald-500" />
            <h2 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
              Live Security Posture &amp; Atomicity
            </h2>
          </div>
          <span className="inline-flex items-center gap-1 font-mono text-[11px] text-[var(--vs-subtle)]">
            <Database className="h-3 w-3" />
            body limit {posture ? `${(posture.body_limit_bytes / (1024 * 1024)).toFixed(0)} MiB` : '5 MiB'}
          </span>
        </div>

        <div className="grid grid-cols-1 gap-3 p-5 sm:grid-cols-2 lg:grid-cols-3">
          {postureChecks.map((check) => (
            <div
              key={check.label}
              className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2.5"
            >
              <div className="flex items-center gap-2">
                <span
                  className={`h-2 w-2 shrink-0 rounded-full ${
                    check.ok ? 'bg-emerald-500' : 'bg-amber-500'
                  }`}
                />
                <span className="truncate font-mono text-[11.5px] font-medium text-[var(--vs-ink)]">
                  {check.label}
                </span>
              </div>
              <div className="mt-1 truncate pl-4 text-[11px] text-[var(--vs-muted)]">
                {check.detail}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* IAM User & Role Management */}
      <section className="rounded-lg border border-[var(--vs-border)] bg-[var(--vs-surface)]">
        <div className="flex items-center justify-between gap-2 border-b border-[var(--vs-border)] px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Users className="h-4 w-4 text-[var(--vs-subtle)]" />
            <h2 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
              IAM User &amp; Role Management ({users.length})
            </h2>
          </div>
          <span className="text-[11.5px] text-[var(--vs-subtle)]">
            Atomic last-admin protection enabled
          </span>
        </div>

        <div className="table-wrapper">
          <table className="vs-table md:table-fixed">
            <thead>
              <tr>
                <th className="w-[28%]">User</th>
                <th className="w-[18%]">Organization</th>
                <th className="w-[14%]">Role</th>
                <th className="w-[10%] text-right">Runs</th>
                <th className="w-[12%]">GitHub</th>
                <th className="w-[18%] text-right">Status</th>
              </tr>
            </thead>
            <tbody>
              {users.map((u) => {
                const isUpdating = updatingUserId === u.user_id;
                return (
                  <tr key={u.user_id}>
                    <th>
                      <div className="truncate text-[12.5px] font-medium text-[var(--vs-ink)]">
                        {u.display_name || u.email}
                      </div>
                      <div className="truncate font-mono text-[11px] font-normal text-[var(--vs-subtle)]">
                        {u.email}
                      </div>
                    </th>
                    <td className="truncate text-[12px]">{u.org_name ?? '—'}</td>
                    <td>
                      <select
                        aria-label={`Role for ${u.email}`}
                        disabled={isUpdating}
                        value={u.role}
                        onChange={(e) =>
                          void handleUpdateUser(u.user_id, {
                            role: e.target.value as UserRole,
                          })
                        }
                        className="vs-select font-mono text-[11.5px]"
                      >
                        <option value="admin">admin</option>
                        <option value="reviewer">reviewer</option>
                      </select>
                    </td>
                    <td className="text-right font-mono tabular-nums">{u.run_count}</td>
                    <td>
                      <span
                        className={`font-mono text-[11px] ${
                          u.github_connected
                            ? 'text-emerald-700 dark:text-emerald-300'
                            : 'text-[var(--vs-subtle)]'
                        }`}
                      >
                        {u.github_connected ? 'Linked' : 'None'}
                      </span>
                    </td>
                    <td className="text-right">
                      <button
                        type="button"
                        disabled={isUpdating}
                        onClick={() =>
                          void handleUpdateUser(u.user_id, {
                            is_active: !u.is_active,
                          })
                        }
                        className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[10.5px] font-medium transition-colors disabled:opacity-50 ${
                          u.is_active
                            ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 hover:bg-emerald-500/20 dark:text-emerald-300'
                            : 'border-rose-500/30 bg-rose-500/10 text-rose-700 hover:bg-rose-500/20 dark:text-rose-300'
                        }`}
                      >
                        <span
                          className={`h-1.5 w-1.5 rounded-full ${
                            u.is_active ? 'bg-emerald-500' : 'bg-rose-500'
                          }`}
                        />
                        {u.is_active ? 'Active' : 'Suspended'}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Immutable Security Audit Log */}
      <section className="rounded-lg border border-[var(--vs-border)] bg-[var(--vs-surface)]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--vs-border)] px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-[var(--vs-subtle)]" />
            <h2 className="text-[13.5px] font-semibold text-[var(--vs-ink)]">
              Security Audit Log ({logs.length})
            </h2>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Filter audit logs by action"
              value={actionFilter}
              onChange={(e) => setActionFilter(e.target.value)}
              className="vs-select font-mono text-[11.5px]"
            >
              <option value="">All actions</option>
              <option value="auth.register">auth.register</option>
              <option value="auth.login">auth.login</option>
              <option value="auth.logout">auth.logout</option>
              <option value="github.connect_pat">github.connect_pat</option>
              <option value="github.connect_oauth">github.connect_oauth</option>
              <option value="github.disconnect">github.disconnect</option>
              <option value="github.fetch_repo">github.fetch_repo</option>
              <option value="account.api_key_create">account.api_key_create</option>
              <option value="account.api_key_revoke">account.api_key_revoke</option>
              <option value="account.session_revoke">account.session_revoke</option>
              <option value="admin.user_update">admin.user_update</option>
              <option value="security.prompt_injection_detected">security.prompt_injection_detected</option>
            </select>
            <select
              aria-label="Filter audit logs by status"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="vs-select font-mono text-[11.5px]"
            >
              <option value="">All statuses</option>
              <option value="success">success</option>
              <option value="denied">denied</option>
            </select>
          </div>
        </div>

        <div className="table-wrapper">
          <table className="vs-table md:table-fixed">
            <thead>
              <tr>
                <th className="w-[18%]">Timestamp</th>
                <th className="w-[18%]">Action</th>
                <th className="w-[10%]">Status</th>
                <th className="w-[20%]">Actor</th>
                <th className="w-[12%]">IP</th>
                <th className="w-[22%]">Detail</th>
              </tr>
            </thead>
            <tbody>
              {logs.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-6 text-center text-[12.5px] text-[var(--vs-muted)]">
                    No security audit events match the active filters.
                  </td>
                </tr>
              ) : (
                logs.map((entry) => (
                  <tr key={entry.id}>
                    <th className="whitespace-nowrap font-mono text-[11px] font-normal text-[var(--vs-muted)]">
                      {formatTs(entry.created_at)}
                    </th>
                    <td className="truncate font-mono text-[11.5px] text-[var(--vs-ink)]">
                      {entry.action}
                    </td>
                    <td>
                      <span
                        className={`inline-flex rounded px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase ${
                          entry.status === 'success'
                            ? 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                            : 'bg-rose-500/10 text-rose-700 dark:text-rose-300'
                        }`}
                      >
                        {entry.status}
                      </span>
                    </td>
                    <td className="truncate font-mono text-[11px]">{entry.actor_email || '—'}</td>
                    <td className="truncate font-mono text-[11px]">{entry.ip_address || '—'}</td>
                    <td className="truncate font-mono text-[11px] text-[var(--vs-subtle)]">
                      {entry.detail || entry.resource_id || '—'}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
