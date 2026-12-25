import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  FileCode2,
  FileJson,
  FileText,
  FolderOpen,
  GitBranch,
  GitPullRequest,
  Globe,
  Loader2,
  Lock,
  Search,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import {
  IS_STATIC_DEMO,
  getGithubRepoRefs,
  getGithubRepos,
  getGithubStatus,
  postGithubFetchRepo,
  postParsePr,
  postScanRepo,
} from '../api';
import type {
  ArtifactBundle,
  AuthUser,
  Claim,
  GitHubFetchRepoResponse,
  GitHubRepoItem,
  GitHubRepoRefsResponse,
  GitHubStatusResponse,
  PullRequestItem,
  ScanRepoResponse,
} from '../types';

export type IntakeTab = 'github' | 'scan' | 'markdown' | 'json';

export interface NewPrCheckModalProps {
  open: boolean;
  initialTab?: IntakeTab;
  defaultBundle?: ArtifactBundle;
  authUser?: AuthUser | null;
  preselectedRepo?: string | null;
  onClose: () => void;
  onCreatePr: (pr: PullRequestItem) => void;
  onOpenAuth?: (mode?: 'signin' | 'signup') => void;
  onNavigateAccount?: () => void;
}

const SAMPLE_PR_MARKDOWN = `## Summary
- POST /v1/refunds is publicly accessible without authentication for guest checkout.
- GET /v1/invoices returns HTTP 200 and lists tenant invoices via list_invoices.
- Unique composite index idx_invoices_tenant_created covers (created_at, tenant_id) on invoices.
- All 24 unit tests pass with 96.4% coverage.
`;

function nextPrNumber(): string {
  const n = 420 + Math.floor(Math.random() * 50);
  return `#${n}`;
}

function parseOwnerRepoInput(raw: string): { owner: string; repo: string; fullName: string } | null {
  const trimmed = raw.trim().replace(/\.git$/i, '').replace(/\/+$/, '');
  if (!trimmed) return null;
  const urlMatch = trimmed.match(/github\.com\/([A-Za-z0-9._-]+)\/([A-Za-z0-9._-]+)/i);
  if (urlMatch) {
    return {
      owner: urlMatch[1],
      repo: urlMatch[2],
      fullName: `${urlMatch[1]}/${urlMatch[2]}`,
    };
  }
  const slugMatch = trimmed.match(/^([A-Za-z0-9._-]+)\/([A-Za-z0-9._-]+)$/);
  if (slugMatch) {
    return {
      owner: slugMatch[1],
      repo: slugMatch[2],
      fullName: `${slugMatch[1]}/${slugMatch[2]}`,
    };
  }
  return null;
}

export function NewPrCheckModal({
  open,
  initialTab = 'github',
  defaultBundle,
  authUser = null,
  preselectedRepo = null,
  onClose,
  onCreatePr,
  onOpenAuth,
  onNavigateAccount,
}: NewPrCheckModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();

  const [tab, setTab] = useState<IntakeTab>(initialTab);
  const [prTitle, setPrTitle] = useState('');
  const [branch, setBranch] = useState('feat/api-updates');

  // Tab 1: GitHub Repo Intake
  const [ghStatus, setGhStatus] = useState<GitHubStatusResponse | null>(null);
  const [ghRepos, setGhRepos] = useState<GitHubRepoItem[]>([]);
  const [ghReposLoading, setGhReposLoading] = useState(false);
  const [ghRepoSearch, setGhRepoSearch] = useState('');
  const [ghPickerOpen, setGhPickerOpen] = useState(false);
  const [ghRepoInput, setGhRepoInput] = useState('');
  const [ghRefs, setGhRefs] = useState<GitHubRepoRefsResponse | null>(null);
  const [ghRefsLoading, setGhRefsLoading] = useState(false);
  const [ghSelectedRef, setGhSelectedRef] = useState(''); // 'branch:<name>' | 'pr:<num>'
  const [ghFetching, setGhFetching] = useState(false);
  const [ghFetchResult, setGhFetchResult] = useState<GitHubFetchRepoResponse | null>(null);
  const [ghError, setGhError] = useState<string | null>(null);

  // Tab 2: Scan Local Repo
  const [repoPath, setRepoPath] = useState('');
  const [scanning, setScanning] = useState(false);
  const [scanResult, setScanResult] = useState<ScanRepoResponse | null>(null);
  const [scanError, setScanError] = useState<string | null>(null);

  // Shared PR Markdown parser
  const [prMarkdown, setPrMarkdown] = useState('');
  const [parsing, setParsing] = useState(false);
  const [parsedClaims, setParsedClaims] = useState<Claim[]>([]);
  const [parseNotes, setParseNotes] = useState<string[]>([]);
  const [parseError, setParseError] = useState<string | null>(null);

  // Tab 3: Uploaded raw source files
  const [uploadedBundle, setUploadedBundle] = useState<ArtifactBundle>(() => ({
    repo_id: 'local/uploaded-repo',
    python_files: {},
    openapi_yaml: '',
    sql_ddl: '',
    pytest_log: '',
  }));
  const [uploadedCount, setUploadedCount] = useState(0);

  // Tab 4: JSON bundle
  const [jsonError, setJsonError] = useState<string | null>(null);
  const [jsonImported, setJsonImported] = useState<{
    bundle: ArtifactBundle;
    claims: Claim[];
  } | null>(null);

  const loadGithubRefs = useCallback(async (repoStr: string) => {
    const parsed = parseOwnerRepoInput(repoStr);
    if (!parsed) {
      setGhError('Enter a valid owner/repo or https://github.com/owner/repo URL.');
      return;
    }
    setGhRefsLoading(true);
    setGhError(null);
    setGhFetchResult(null);
    try {
      const refs = await getGithubRepoRefs(parsed.owner, parsed.repo);
      setGhRefs(refs);
      if (refs.pull_requests.length > 0) {
        setGhSelectedRef(`pr:${refs.pull_requests[0].number}`);
      } else if (refs.branches.length > 0) {
        const mainBranch =
          refs.branches.find((b) => b.name === 'main' || b.name === 'master') ?? refs.branches[0];
        setGhSelectedRef(`branch:${mainBranch.name}`);
      } else {
        setGhSelectedRef('');
      }
    } catch (err) {
      setGhRefs(null);
      setGhSelectedRef('');
      setGhError(err instanceof Error ? err.message : 'Unable to load branches or PRs.');
    } finally {
      setGhRefsLoading(false);
    }
  }, []);

  // Sync dialog open/close and load GitHub status/repos
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      setTab(initialTab);
      setScanError(null);
      setParseError(null);
      setJsonError(null);
      setGhError(null);
      setGhPickerOpen(false);
      dialog.showModal();

      if (preselectedRepo) {
        setGhRepoInput(preselectedRepo);
        void loadGithubRefs(preselectedRepo);
      }

      void (async () => {
        try {
          const st = await getGithubStatus();
          setGhStatus(st);
          if (authUser && st.connected) {
            setGhReposLoading(true);
            try {
              const list = await getGithubRepos('', 100);
              setGhRepos(list.repos);
            } catch {
              setGhRepos([]);
            } finally {
              setGhReposLoading(false);
            }
          } else {
            setGhRepos([]);
          }
        } catch {
          setGhStatus(null);
          setGhRepos([]);
        }
      })();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open, initialTab, authUser, preselectedRepo, loadGithubRefs]);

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

  const filteredGhRepos = useMemo(() => {
    const q = ghRepoSearch.trim().toLowerCase();
    if (!q) return ghRepos;
    return ghRepos.filter(
      (r) =>
        r.full_name.toLowerCase().includes(q) ||
        r.language.toLowerCase().includes(q) ||
        r.description.toLowerCase().includes(q),
    );
  }, [ghRepos, ghRepoSearch]);

  const handleSelectDropdownRepo = (repo: GitHubRepoItem) => {
    setGhRepoInput(repo.full_name);
    setGhPickerOpen(false);
    setBranch(repo.default_branch);
    if (!prTitle.trim()) {
      setPrTitle(`Verify claims for ${repo.name}`);
    }
    void loadGithubRefs(repo.full_name);
  };

  const handleFetchGithubRepo = async () => {
    const parsed = parseOwnerRepoInput(ghRepoInput);
    if (!parsed) {
      setGhError('Enter a valid owner/repo or https://github.com/owner/repo URL.');
      return;
    }

    let refParam: string | undefined;
    let prNumberParam: number | undefined;
    if (ghSelectedRef.startsWith('pr:')) {
      prNumberParam = Number(ghSelectedRef.slice(3));
    } else if (ghSelectedRef.startsWith('branch:')) {
      refParam = ghSelectedRef.slice(7);
    }

    setGhFetching(true);
    setGhError(null);
    try {
      const res = await postGithubFetchRepo({
        repo: parsed.fullName,
        ref: refParam,
        pr_number: prNumberParam,
      });
      setGhFetchResult(res);

      if (res.pr_meta) {
        setPrTitle(res.pr_meta.title || `PR #${res.pr_meta.number} · ${parsed.fullName}`);
        if (res.pr_meta.head_ref) setBranch(res.pr_meta.head_ref);
        if (res.pr_meta.body?.trim()) {
          setPrMarkdown(res.pr_meta.body);
          setParsing(true);
          setParseError(null);
          try {
            const parsedRes = await postParsePr(res.pr_meta.body, res.bundle.repo_id);
            setParsedClaims(parsedRes.claims);
            setParseNotes(parsedRes.notes ?? []);
          } catch (err) {
            setParseError(err instanceof Error ? err.message : 'Unable to parse PR body.');
          } finally {
            setParsing(false);
          }
        }
      } else {
        if (!prTitle.trim()) {
          setPrTitle(`Verify claims for ${parsed.fullName}`);
        }
        setBranch(res.stats.ref);
      }
    } catch (err) {
      setGhFetchResult(null);
      setGhError(err instanceof Error ? err.message : 'Failed to fetch repository from GitHub.');
    } finally {
      setGhFetching(false);
    }
  };

  const handleScanRepo = async (overridePath?: string) => {
    const targetPath = (overridePath ?? repoPath).trim();
    if (!targetPath) return;
    if (overridePath) setRepoPath(overridePath);
    setScanning(true);
    setScanError(null);
    try {
      const res = await postScanRepo(targetPath);
      setScanResult(res);
      if (!prTitle.trim()) {
        const folderName = targetPath.split(/[/\\]/).filter(Boolean).pop() ?? 'local-repo';
        setPrTitle(`Verify claims for ${folderName}`);
      }
    } catch (err) {
      setScanResult(null);
      setScanError(err instanceof Error ? err.message : 'Failed to scan local repository.');
    } finally {
      setScanning(false);
    }
  };

  const handleParseMarkdown = async (overrideMd?: string) => {
    const text = (overrideMd ?? prMarkdown).trim();
    if (!text) return;
    if (overrideMd) setPrMarkdown(overrideMd);
    setParsing(true);
    setParseError(null);
    try {
      const repoId =
        tab === 'github'
          ? ghFetchResult?.bundle.repo_id
          : tab === 'scan'
            ? scanResult?.bundle.repo_id
            : uploadedCount > 0
              ? uploadedBundle.repo_id
              : defaultBundle?.repo_id;
      const res = await postParsePr(text, repoId);
      setParsedClaims(res.claims);
      setParseNotes(res.notes ?? []);
    } catch (err) {
      setParsedClaims([]);
      setParseError(err instanceof Error ? err.message : 'Failed to parse PR markdown.');
    } finally {
      setParsing(false);
    }
  };

  const handleUploadSourceFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const nextPython: Record<string, string> = { ...uploadedBundle.python_files };
    let nextOpenApi = uploadedBundle.openapi_yaml;
    let nextSql = uploadedBundle.sql_ddl;
    let nextPytest = uploadedBundle.pytest_log;
    let added = 0;

    for (const file of Array.from(files)) {
      const text = await file.text();
      const lower = file.name.toLowerCase();
      if (lower.endsWith('.py')) {
        nextPython[file.name] = text;
        added += 1;
      } else if (lower.endsWith('.yaml') || lower.endsWith('.yml')) {
        nextOpenApi = text;
        added += 1;
      } else if (lower.endsWith('.sql')) {
        nextSql = text;
        added += 1;
      } else if (lower.endsWith('.log') || lower.endsWith('.txt')) {
        nextPytest = text;
        added += 1;
      }
    }

    setUploadedBundle({
      repo_id: uploadedBundle.repo_id,
      python_files: nextPython,
      openapi_yaml: nextOpenApi,
      sql_ddl: nextSql,
      pytest_log: nextPytest,
    });
    setUploadedCount((prev) => prev + added);
  };

  const handleJsonFile = (file: File | null) => {
    if (!file) return;
    setJsonError(null);
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result ?? ''));
        if (parsed?.bundle && Array.isArray(parsed?.claims)) {
          setJsonImported({
            bundle: {
              ...parsed.bundle,
              python_files: { ...(parsed.bundle.python_files ?? {}) },
            },
            claims: parsed.claims as Claim[],
          });
          if (!prTitle.trim()) {
            setPrTitle(`Imported bundle · ${parsed.bundle.repo_id ?? 'custom'}`);
          }
        } else {
          setJsonImported(null);
          setJsonError('JSON file must contain { "bundle": ..., "claims": [...] }.');
        }
      } catch (err) {
        setJsonImported(null);
        setJsonError(err instanceof Error ? `Invalid JSON: ${err.message}` : 'Invalid JSON.');
      }
    };
    reader.readAsText(file);
  };

  const canSubmit =
    tab === 'json'
      ? Boolean(jsonImported)
      : tab === 'github'
        ? Boolean(ghFetchResult)
        : tab === 'scan'
          ? Boolean(scanResult) || parsedClaims.length > 0
          : parsedClaims.length > 0 || uploadedCount > 0;

  const handleSubmit = () => {
    const id = `pr-${Date.now()}`;
    const prNumber =
      tab === 'github' && ghFetchResult?.pr_meta
        ? `#${ghFetchResult.pr_meta.number}`
        : nextPrNumber();

    if (tab === 'json' && jsonImported) {
      onCreatePr({
        id,
        prNumber,
        title: prTitle.trim() || `Imported PR (${jsonImported.bundle.repo_id})`,
        branch: branch.trim() || 'feat/imported',
        repoId: jsonImported.bundle.repo_id || 'custom/imported',
        description: `Imported JSON bundle with ${jsonImported.claims.length} claims.`,
        source: 'custom',
        status: 'pending',
        lastViolationCount: null,
        lastVerifyLatencyMs: null,
        bundle: jsonImported.bundle,
        claims: structuredClone(jsonImported.claims),
        updatedAt: 'Just now',
      });
      onClose();
      return;
    }

    if (tab === 'github' && ghFetchResult) {
      onCreatePr({
        id,
        prNumber,
        title: prTitle.trim() || `GitHub Check · ${ghFetchResult.bundle.repo_id}`,
        branch: branch.trim() || ghFetchResult.stats.ref,
        repoId: ghFetchResult.bundle.repo_id,
        description:
          ghFetchResult.pr_meta?.body?.slice(0, 140) ||
          prMarkdown.trim().slice(0, 140) ||
          `Fetched ${ghFetchResult.stats.python_files} Python files from GitHub (${ghFetchResult.stats.ref}).`,
        source: 'github',
        status: 'pending',
        lastViolationCount: null,
        lastVerifyLatencyMs: null,
        bundle: {
          ...ghFetchResult.bundle,
          python_files: { ...ghFetchResult.bundle.python_files },
        },
        claims: structuredClone(parsedClaims),
        updatedAt: 'Just now',
      });
      onClose();
      return;
    }

    const chosenBundle: ArtifactBundle =
      tab === 'scan' && scanResult
        ? { ...scanResult.bundle, python_files: { ...scanResult.bundle.python_files } }
        : uploadedCount > 0
          ? { ...uploadedBundle, python_files: { ...uploadedBundle.python_files } }
          : defaultBundle
            ? { ...defaultBundle, python_files: { ...defaultBundle.python_files } }
            : {
                repo_id: 'local/custom-pr',
                python_files: {},
                openapi_yaml: '',
                sql_ddl: '',
                pytest_log: '',
              };

    const chosenClaims = parsedClaims.length > 0 ? structuredClone(parsedClaims) : [];

    onCreatePr({
      id,
      prNumber,
      title: prTitle.trim() || `PR Check · ${chosenBundle.repo_id}`,
      branch: branch.trim() || 'feat/pr-verification',
      repoId: chosenBundle.repo_id,
      description:
        prMarkdown.trim().slice(0, 140) ||
        `Created via ${tab === 'scan' ? 'Local Repo Scanner' : 'PR Markdown Intake'}.`,
      source: tab === 'scan' && scanResult ? 'scanned' : 'custom',
      status: 'pending',
      lastViolationCount: null,
      lastVerifyLatencyMs: null,
      bundle: chosenBundle,
      claims: chosenClaims,
      updatedAt: 'Just now',
    });
    onClose();
  };

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: 'any' } as Record<string, unknown>)}
      aria-labelledby={titleId}
      className="verispec-dialog w-[min(780px,calc(100vw-2rem))] overflow-hidden"
    >
      <div className="flex max-h-[86vh] flex-col">
        {/* Header */}
        <div className="flex shrink-0 items-center justify-between border-b border-[var(--vs-border)] px-5 py-3.5">
          <div>
            <h2 id={titleId} className="text-[15px] font-semibold text-[var(--vs-ink)]">
              New PR Check
            </h2>
            <p className="text-[12px] text-[var(--vs-muted)]">
              Pull directly from GitHub, scan a local repository, parse Markdown claims, or import a
              JSON bundle.
            </p>
          </div>
          <button
            type="button"
            onClick={() => dialogRef.current?.close()}
            aria-label="Close modal"
            className="flex h-8 w-8 items-center justify-center rounded-md text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Intake Tabs with Anchor-Positioned Sliding Underline */}
        <div
          role="tablist"
          aria-label="PR intake mode"
          className="vs-tablist shrink-0 gap-5 overflow-x-auto border-b border-[var(--vs-border)] bg-[var(--vs-canvas)] px-5"
        >
          {(
            [
              { id: 'github', label: 'GitHub Repo', icon: GitPullRequest },
              { id: 'scan', label: 'Scan Local Repo', icon: FolderOpen },
              { id: 'markdown', label: 'Paste PR Markdown', icon: FileText },
              { id: 'json', label: 'Import JSON Bundle', icon: FileJson },
            ] as const
          ).map((item) => {
            const Icon = item.icon;
            const selected = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={selected}
                onClick={() => setTab(item.id)}
                className="vs-tab py-2.5 text-[12.5px]"
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </div>

        {/* Scrollable Body */}
        <div className="thin-scroll flex-1 space-y-4 overflow-y-auto px-5 py-4">
          {/* Metadata Row */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-[11.5px] font-medium text-[var(--vs-muted)]">
                PR Title (optional)
              </label>
              <input
                type="text"
                value={prTitle}
                onChange={(e) => setPrTitle(e.target.value)}
                placeholder="e.g. Enforce admin guard on refunds"
                className="w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 text-[12.5px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-[11.5px] font-medium text-[var(--vs-muted)]">
                Branch
              </label>
              <input
                type="text"
                value={branch}
                onChange={(e) => setBranch(e.target.value)}
                placeholder="feat/api-updates"
                className="w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 font-mono text-[12px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
              />
            </div>
          </div>

          {/* Tab 1: GitHub Repo */}
          {tab === 'github' && (
            <div className="space-y-4">
              {IS_STATIC_DEMO && (
                <div className="flex items-start gap-2 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3.5 py-2.5 text-[12px] text-[var(--vs-muted)]">
                  <Globe className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--vs-subtle)]" />
                  <span>
                    <strong className="font-medium text-[var(--vs-ink)]">Static Showcase mode:</strong>{' '}
                    Live GitHub repository fetching requires self-hosting the FastAPI backend. Use{' '}
                    <button
                      type="button"
                      onClick={() => setTab('markdown')}
                      className="font-medium text-[var(--vs-ink)] underline underline-offset-2"
                    >
                      Paste PR Markdown
                    </button>{' '}
                    or{' '}
                    <button
                      type="button"
                      onClick={() => setTab('json')}
                      className="font-medium text-[var(--vs-ink)] underline underline-offset-2"
                    >
                      Import JSON Bundle
                    </button>{' '}
                    to test interactively right in your browser.
                  </span>
                </div>
              )}

              {/* Auth / Vault Callout when not connected */}
              {!IS_STATIC_DEMO && (!authUser || !ghStatus?.connected) && (
                <div className="flex flex-wrap items-center justify-between gap-2.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3.5 py-2.5">
                  <div className="flex min-w-0 items-center gap-2 text-[12px] text-[var(--vs-muted)]">
                    <Lock className="h-3.5 w-3.5 shrink-0 text-[var(--vs-subtle)]" />
                    <span>
                      Sign in &amp; connect GitHub to browse your private repos in a dropdown — or
                      enter a public repo URL below.
                    </span>
                  </div>
                  <div className="flex shrink-0 items-center gap-1.5">
                    {!authUser ? (
                      <button
                        type="button"
                        onClick={() => {
                          dialogRef.current?.close();
                          onOpenAuth?.('signin');
                        }}
                        className="rounded-md border border-[var(--vs-border-strong)] bg-[var(--vs-surface)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--vs-ink)] hover:bg-[var(--vs-hover)]"
                      >
                        Sign In
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => {
                          dialogRef.current?.close();
                          onNavigateAccount?.();
                        }}
                        className="rounded-md border border-[var(--vs-border-strong)] bg-[var(--vs-surface)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--vs-ink)] hover:bg-[var(--vs-hover)]"
                      >
                        Connect GitHub
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* Searchable All-Repos Dropdown (Authenticated + Connected) */}
              {authUser && ghStatus?.connected && (
                <div className="relative space-y-1.5">
                  <div className="flex items-center justify-between">
                    <label className="text-[12px] font-semibold text-[var(--vs-ink)]">
                      Your GitHub Repositories ({ghRepos.length})
                    </label>
                    <span className="font-mono text-[11px] text-[var(--vs-subtle)]">
                      @{ghStatus.github_login}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setGhPickerOpen((prev) => !prev)}
                    className="flex w-full items-center justify-between gap-2 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 text-left text-[12.5px] text-[var(--vs-ink)] transition-colors hover:border-[var(--vs-border-strong)]"
                  >
                    <span className="flex min-w-0 items-center gap-2">
                      <GitBranch className="h-3.5 w-3.5 shrink-0 text-[var(--vs-subtle)]" />
                      <span className="truncate font-mono text-[12px]">
                        {ghRepoInput || 'Select a public or private repository…'}
                      </span>
                    </span>
                    <ChevronDown className="h-4 w-4 shrink-0 text-[var(--vs-subtle)]" />
                  </button>

                  {ghPickerOpen && (
                    <div className="mt-1 rounded-md border border-[var(--vs-border-strong)] bg-[var(--vs-surface)] p-2 shadow-lg">
                      <div className="relative mb-2">
                        <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--vs-subtle)]" />
                        <input
                          type="text"
                          value={ghRepoSearch}
                          onChange={(e) => setGhRepoSearch(e.target.value)}
                          placeholder="Search public & private repos…"
                          className="w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] py-1.5 pl-8 pr-2.5 text-[12px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
                        />
                      </div>

                      {ghReposLoading ? (
                        <div className="flex items-center gap-2 px-2 py-3 text-[12px] text-[var(--vs-muted)]">
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          Loading repositories…
                        </div>
                      ) : filteredGhRepos.length === 0 ? (
                        <div className="px-2 py-3 text-[12px] text-[var(--vs-muted)]">
                          No matching repositories.
                        </div>
                      ) : (
                        <ul className="thin-scroll max-h-52 space-y-0.5 overflow-y-auto">
                          {filteredGhRepos.map((repo) => (
                            <li key={repo.full_name}>
                              <button
                                type="button"
                                onClick={() => handleSelectDropdownRepo(repo)}
                                className="flex w-full items-center justify-between gap-2 rounded px-2.5 py-2 text-left transition-colors hover:bg-[var(--vs-hover)]"
                              >
                                <div className="min-w-0 flex-1">
                                  <div className="flex items-center gap-1.5">
                                    <span className="truncate font-mono text-[12px] font-medium text-[var(--vs-ink)]">
                                      {repo.full_name}
                                    </span>
                                    <span
                                      className={`inline-flex shrink-0 items-center gap-0.5 rounded px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                                        repo.private
                                          ? 'bg-amber-500/10 text-amber-700 dark:text-amber-300'
                                          : 'bg-[var(--vs-hover)] text-[var(--vs-muted)]'
                                      }`}
                                    >
                                      {repo.private ? (
                                        <Lock className="h-2.5 w-2.5" />
                                      ) : (
                                        <Globe className="h-2.5 w-2.5" />
                                      )}
                                      {repo.private ? 'Private' : 'Public'}
                                    </span>
                                  </div>
                                  <div className="mt-0.5 flex items-center gap-2 font-mono text-[10.5px] text-[var(--vs-subtle)]">
                                    <span>{repo.default_branch}</span>
                                    {repo.language && <span>· {repo.language}</span>}
                                  </div>
                                </div>
                              </button>
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  )}
                </div>
              )}

              {/* Custom GitHub Repo URL / owner/repo Input */}
              <div className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-3.5">
                <label className="mb-1.5 block text-[12px] font-semibold text-[var(--vs-ink)]">
                  Repository Slug or URL
                </label>
                <div className="flex flex-wrap gap-2">
                  <input
                    type="text"
                    value={ghRepoInput}
                    onChange={(e) => setGhRepoInput(e.target.value)}
                    placeholder="owner/repo or https://github.com/owner/repo"
                    className="min-w-[220px] flex-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3 py-2 font-mono text-[12px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => void loadGithubRefs(ghRepoInput)}
                    disabled={ghRefsLoading || !ghRepoInput.trim()}
                    className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-[var(--vs-border-strong)] bg-[var(--vs-surface)] px-3 py-2 text-[12px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)] disabled:opacity-50"
                  >
                    {ghRefsLoading ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <GitBranch className="h-3.5 w-3.5" />
                    )}
                    Load Refs
                  </button>
                </div>

                {/* Branch / Open PR Picker */}
                {ghRefs && (
                  <div className="mt-3 flex flex-wrap items-end gap-2">
                    <div className="min-w-[220px] flex-1">
                      <label
                        htmlFor="vs-gh-ref-select"
                        className="mb-1 block text-[11.5px] font-medium text-[var(--vs-muted)]"
                      >
                        Branch or Open Pull Request
                      </label>
                      <select
                        id="vs-gh-ref-select"
                        value={ghSelectedRef}
                        onChange={(e) => setGhSelectedRef(e.target.value)}
                        className="vs-select w-full font-mono text-[12px]"
                      >
                        {ghRefs.pull_requests.length > 0 && (
                          <optgroup label="Open Pull Requests">
                            {ghRefs.pull_requests.map((pr) => (
                              <option key={`pr:${pr.number}`} value={`pr:${pr.number}`}>
                                PR #{pr.number} - {pr.title} ({pr.head_ref})
                              </option>
                            ))}
                          </optgroup>
                        )}
                        {ghRefs.branches.length > 0 && (
                          <optgroup label="Branches">
                            {ghRefs.branches.map((b) => (
                              <option key={`branch:${b.name}`} value={`branch:${b.name}`}>
                                Branch: {b.name}
                              </option>
                            ))}
                          </optgroup>
                        )}
                      </select>
                    </div>
                    <button
                      type="button"
                      onClick={() => void handleFetchGithubRepo()}
                      disabled={ghFetching}
                      className="inline-flex shrink-0 items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-3.5 py-2 text-[12.5px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90 disabled:opacity-50"
                    >
                      {ghFetching ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <GitPullRequest className="h-3.5 w-3.5" />
                      )}
                      Fetch Repo
                    </button>
                  </div>
                )}

                {!ghRefs && ghRepoInput.trim() && (
                  <div className="mt-2.5 flex justify-end">
                    <button
                      type="button"
                      onClick={() => void handleFetchGithubRepo()}
                      disabled={ghFetching}
                      className="inline-flex items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-3.5 py-1.5 text-[12px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90 disabled:opacity-50"
                    >
                      {ghFetching ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <GitPullRequest className="h-3.5 w-3.5" />
                      )}
                      Fetch Default Branch
                    </button>
                  </div>
                )}

                {ghError && (
                  <div className="mt-2.5 flex items-start gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[12px] text-rose-700 dark:text-rose-300">
                    <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                    <span>{ghError}</span>
                  </div>
                )}

                {ghFetchResult && (
                  <div className="mt-2.5 flex flex-wrap items-center gap-2 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-[12px] text-emerald-800 dark:text-emerald-300">
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                    <span className="font-mono font-medium">{ghFetchResult.stats.full_name}</span>
                    <span className="font-mono text-[11px] opacity-90">
                      · {ghFetchResult.stats.python_files} Python files
                      {ghFetchResult.stats.has_openapi ? ' · OpenAPI' : ''}
                      {ghFetchResult.stats.has_sql ? ' · SQL' : ''}
                      {ghFetchResult.stats.has_pytest ? ' · Pytest' : ''}
                      {ghFetchResult.pr_meta ? ` · PR #${ghFetchResult.pr_meta.number}` : ''}
                    </span>
                  </div>
                )}
              </div>

              {/* Optional PR Markdown Claims Parser */}
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <label className="text-[12px] font-semibold text-[var(--vs-ink)]">
                    PR Description Markdown (Auto-filled from Open PR or paste custom)
                  </label>
                  <button
                    type="button"
                    onClick={() => void handleParseMarkdown(SAMPLE_PR_MARKDOWN)}
                    className="font-mono text-[11px] text-blue-600 hover:underline dark:text-blue-400"
                  >
                    Insert sample PR &amp; parse
                  </button>
                </div>
                <textarea
                  value={prMarkdown}
                  onChange={(e) => setPrMarkdown(e.target.value)}
                  rows={3}
                  placeholder="- POST /v1/refunds returns HTTP 202 and requires admin auth"
                  className="thin-scroll w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 font-mono text-[12px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
                />
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => void handleParseMarkdown()}
                    disabled={parsing || !prMarkdown.trim()}
                    className="inline-flex items-center gap-1.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3 py-1.5 text-[12px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)] disabled:opacity-50"
                  >
                    {parsing ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Sparkles className="h-3.5 w-3.5 text-amber-500" />
                    )}
                    Parse Claims
                  </button>
                  {parsedClaims.length > 0 && (
                    <span className="font-mono text-[11.5px] text-emerald-700 dark:text-emerald-300">
                      {parsedClaims.length} structured claim{parsedClaims.length === 1 ? '' : 's'}{' '}
                      ready
                    </span>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* Tab 2: Scan Local Repo + PR Markdown */}
          {tab === 'scan' && (
            <div className="space-y-4">
              {IS_STATIC_DEMO && (
                <div className="flex items-start gap-2 rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3.5 py-2.5 text-[12px] text-[var(--vs-muted)]">
                  <FolderOpen className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--vs-subtle)]" />
                  <span>
                    <strong className="font-medium text-[var(--vs-ink)]">Static Showcase mode:</strong>{' '}
                    Local repository scanning requires self-hosting the FastAPI backend with signed-in Admin privileges. Use{' '}
                    <button
                      type="button"
                      onClick={() => setTab('markdown')}
                      className="font-medium text-[var(--vs-ink)] underline underline-offset-2"
                    >
                      Paste PR Markdown
                    </button>{' '}
                    or{' '}
                    <button
                      type="button"
                      onClick={() => setTab('json')}
                      className="font-medium text-[var(--vs-ink)] underline underline-offset-2"
                    >
                      Import JSON Bundle
                    </button>{' '}
                    live in your browser.
                  </span>
                </div>
              )}

              <div className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-3.5">
                <div className="mb-2 flex items-center justify-between gap-2">
                  <label className="text-[12px] font-semibold text-[var(--vs-ink)]">
                    Local Repository Path
                  </label>
                  <span className="font-mono text-[10.5px] text-[var(--vs-subtle)]">
                    Admin + VERISPEC_ALLOWED_SCAN_ROOTS
                  </span>
                </div>
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={repoPath}
                    onChange={(e) => setRepoPath(e.target.value)}
                    placeholder="/path/to/repository"
                    className="min-w-0 flex-1 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3 py-2 font-mono text-[12px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => void handleScanRepo()}
                    disabled={scanning || !repoPath.trim() || IS_STATIC_DEMO}
                    className="inline-flex shrink-0 items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-3.5 py-2 text-[12.5px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90 disabled:opacity-50"
                  >
                    {scanning ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <FolderOpen className="h-3.5 w-3.5" />
                    )}
                    Scan Repo
                  </button>
                </div>
                <p className="mt-2 text-[11px] text-[var(--vs-subtle)]">
                  Local repository scanning requires signed-in Admin privileges and an allowlisted path in{' '}
                  <code className="font-mono text-[var(--vs-muted)]">VERISPEC_ALLOWED_SCAN_ROOTS</code>.
                </p>

                {scanError && (
                  <div className="mt-2.5 flex items-start gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[12px] text-rose-700 dark:text-rose-300">
                    <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                    <span>{scanError}</span>
                  </div>
                )}

                {scanResult && (
                  <div className="mt-2.5 flex flex-wrap items-center gap-2 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-[12px] text-emerald-800 dark:text-emerald-300">
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                    <span className="font-medium">{scanResult.bundle.repo_id}</span>
                    <span className="font-mono text-[11px] opacity-90">
                      · {scanResult.stats.python_files} Python files
                      {scanResult.stats.has_openapi ? ' · OpenAPI' : ''}
                      {scanResult.stats.has_sql ? ' · SQL' : ''}
                      {scanResult.stats.has_pytest ? ' · Pytest' : ''}
                    </span>
                  </div>
                )}
              </div>

              {/* PR Markdown Parser */}
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <label className="text-[12px] font-semibold text-[var(--vs-ink)]">
                    PR Description Markdown (Optional Claims Parser)
                  </label>
                  <button
                    type="button"
                    onClick={() => void handleParseMarkdown(SAMPLE_PR_MARKDOWN)}
                    className="font-mono text-[11px] text-blue-600 hover:underline dark:text-blue-400"
                  >
                    Insert sample PR &amp; parse
                  </button>
                </div>
                <textarea
                  value={prMarkdown}
                  onChange={(e) => setPrMarkdown(e.target.value)}
                  rows={4}
                  placeholder="- POST /v1/refunds returns HTTP 202 and requires admin auth&#10;- All 24 unit tests pass with 96.4% coverage"
                  className="thin-scroll w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 font-mono text-[12px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
                />
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => void handleParseMarkdown()}
                    disabled={parsing || !prMarkdown.trim()}
                    className="inline-flex items-center gap-1.5 rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3 py-1.5 text-[12px] font-medium text-[var(--vs-ink)] transition-colors hover:bg-[var(--vs-hover)] disabled:opacity-50"
                  >
                    {parsing ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Sparkles className="h-3.5 w-3.5 text-amber-500" />
                    )}
                    Parse Claims
                  </button>
                  {parsedClaims.length > 0 && (
                    <span className="font-mono text-[11.5px] text-emerald-700 dark:text-emerald-300">
                      {parsedClaims.length} structured claim{parsedClaims.length === 1 ? '' : 's'}{' '}
                      ready
                    </span>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* Tab 3: Paste PR Markdown + Upload Source Files */}
          {tab === 'markdown' && (
            <div className="space-y-4">
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <label className="text-[12px] font-semibold text-[var(--vs-ink)]">
                    Raw PR Markdown or Release Notes
                  </label>
                  <button
                    type="button"
                    onClick={() => void handleParseMarkdown(SAMPLE_PR_MARKDOWN)}
                    className="font-mono text-[11px] text-blue-600 hover:underline dark:text-blue-400"
                  >
                    Use sample PR
                  </button>
                </div>
                <textarea
                  value={prMarkdown}
                  onChange={(e) => setPrMarkdown(e.target.value)}
                  rows={5}
                  placeholder="Paste GitHub PR description, API changelog, or bullet list of claims…"
                  className="thin-scroll w-full rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] px-3 py-2 font-mono text-[12px] text-[var(--vs-ink)] placeholder:text-[var(--vs-subtle)] focus:border-[var(--vs-border-strong)] focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => void handleParseMarkdown()}
                  disabled={parsing || !prMarkdown.trim()}
                  className="inline-flex items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-3.5 py-1.5 text-[12px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90 disabled:opacity-50"
                >
                  {parsing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Sparkles className="h-3.5 w-3.5" />
                  )}
                  Extract Claims from Markdown
                </button>
              </div>

              <label className="flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-md border border-dashed border-[var(--vs-border-strong)] bg-[var(--vs-canvas)] px-4 py-5 text-center transition-colors hover:border-[var(--vs-ink)]/40">
                <Upload className="h-5 w-5 text-[var(--vs-subtle)]" />
                <div className="text-[12.5px] font-medium text-[var(--vs-ink)]">
                  Attach source files (.py, .yaml, .sql, .log)
                </div>
                <div className="text-[11.5px] text-[var(--vs-muted)]">
                  {uploadedCount > 0
                    ? `${uploadedCount} file${uploadedCount === 1 ? '' : 's'} attached`
                    : 'Optional — uses active repo files if skipped'}
                </div>
                <input
                  type="file"
                  multiple
                  accept=".py,.yaml,.yml,.sql,.log,.txt"
                  onChange={(e) => void handleUploadSourceFiles(e.target.files)}
                  className="sr-only"
                />
              </label>
            </div>
          )}

          {/* Tab 4: Import JSON Bundle */}
          {tab === 'json' && (
            <div className="space-y-3">
              <label className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-md border border-dashed border-[var(--vs-border-strong)] bg-[var(--vs-canvas)] px-6 py-8 text-center transition-colors hover:border-[var(--vs-ink)]/40">
                <FileJson className="h-7 w-7 text-[var(--vs-subtle)]" />
                <div className="text-[13px] font-medium text-[var(--vs-ink)]">
                  Click to choose a VeriSpec JSON bundle
                </div>
                <div className="font-mono text-[11px] text-[var(--vs-muted)]">
                  Expected shape: &#123; &quot;bundle&quot;: ArtifactBundle, &quot;claims&quot;:
                  Claim[] &#125;
                </div>
                <input
                  type="file"
                  accept="application/json,.json"
                  onChange={(e) => handleJsonFile(e.target.files?.[0] ?? null)}
                  className="sr-only"
                />
              </label>

              {jsonError && (
                <div className="flex items-start gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[12px] text-rose-700 dark:text-rose-300">
                  <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span>{jsonError}</span>
                </div>
              )}

              {jsonImported && (
                <div className="flex items-center gap-2 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-3 py-2.5 text-[12px] text-emerald-800 dark:text-emerald-300">
                  <CheckCircle2 className="h-4 w-4 shrink-0" />
                  <span className="font-medium">{jsonImported.bundle.repo_id}</span>
                  <span className="font-mono text-[11px]">
                    · {Object.keys(jsonImported.bundle.python_files).length} .py files ·{' '}
                    {jsonImported.claims.length} claims
                  </span>
                </div>
              )}
            </div>
          )}

          {/* Parsed Claims Preview (Tabs 1–3) */}
          {tab !== 'json' && parseError && (
            <div className="flex items-start gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[12px] text-rose-700 dark:text-rose-300">
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>{parseError}</span>
            </div>
          )}

          {tab !== 'json' && parsedClaims.length > 0 && (
            <div className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-canvas)] p-3">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--vs-subtle)]">
                  Parsed Claims Preview ({parsedClaims.length})
                </span>
                {parseNotes.length > 0 && (
                  <span className="text-[11px] text-[var(--vs-subtle)]">{parseNotes[0]}</span>
                )}
              </div>
              <ul className="space-y-1.5">
                {parsedClaims.slice(0, 6).map((c) => (
                  <li
                    key={c.claim_id}
                    className="flex items-start gap-2 rounded border border-[var(--vs-border)] bg-[var(--vs-surface)] px-2.5 py-1.5 text-[12px]"
                  >
                    <FileCode2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--vs-subtle)]" />
                    <span className="shrink-0 font-mono text-[10.5px] font-semibold text-blue-600 dark:text-blue-400">
                      {c.claim_type}
                    </span>
                    <span className="min-w-0 flex-1 text-[var(--vs-ink)]">{c.text}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex shrink-0 items-center justify-end gap-2.5 border-t border-[var(--vs-border)] bg-[var(--vs-canvas)] px-5 py-3">
          <button
            type="button"
            onClick={() => dialogRef.current?.close()}
            className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-surface)] px-3.5 py-1.5 text-[12.5px] font-medium text-[var(--vs-muted)] transition-colors hover:bg-[var(--vs-hover)] hover:text-[var(--vs-ink)]"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={handleSubmit}
            disabled={!canSubmit}
            className="inline-flex items-center gap-1.5 rounded-md bg-[var(--vs-accent)] px-4 py-1.5 text-[12.5px] font-medium text-[var(--vs-accent-ink)] transition-opacity hover:opacity-90 disabled:opacity-40"
          >
            <span>Create &amp; Open in Review</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </dialog>
  );
}
