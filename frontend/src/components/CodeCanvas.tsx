import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Copy,
  FileCode2,
  FilePlus2,
  Pencil,
  Sparkles,
  Upload,
} from 'lucide-react';
import type { ArtifactBundle, Counterexample, JumpTarget } from '../types';
import { highlightCodeLine } from '../utils/syntaxHighlight';

export interface CodeCanvasProps {
  bundle: ArtifactBundle;
  counterexamples: Counterexample[];
  jumpTarget: JumpTarget | null;
  onBundleChange: (next: ArtifactBundle) => void;
  onQuickFix?: () => void;
  isFixing?: boolean;
}

type ArtifactLang = 'python' | 'yaml' | 'sql' | 'pytest';

function isArtifactMatch(filePath: string, tabKey: string): boolean {
  if (filePath === tabKey) return true;
  if (tabKey === 'openapi.yaml' && /openapi|swagger/i.test(filePath)) return true;
  if (tabKey === 'schema.sql' && filePath.toLowerCase().endsWith('.sql')) return true;
  if (tabKey === 'pytest.log' && /pytest|test.*\.log|coverage/i.test(filePath)) return true;
  return false;
}

function langForTab(tabKey: string): ArtifactLang {
  if (tabKey === 'openapi.yaml') return 'yaml';
  if (tabKey === 'schema.sql') return 'sql';
  if (tabKey === 'pytest.log') return 'pytest';
  return 'python';
}

export function CodeCanvas({
  bundle,
  counterexamples,
  jumpTarget,
  onBundleChange,
  onQuickFix,
  isFixing = false,
}: CodeCanvasProps) {
  const pyKeys = useMemo(() => Object.keys(bundle.python_files), [bundle.python_files]);
  const tabs = useMemo(
    () => [...pyKeys, 'openapi.yaml', 'schema.sql', 'pytest.log'],
    [pyKeys],
  );

  const [activeTab, setActiveTab] = useState<string>(() => pyKeys[0] ?? 'openapi.yaml');
  const [editing, setEditing] = useState(false);
  const [copied, setCopied] = useState(false);
  const [flashLine, setFlashLine] = useState<number | null>(null);
  const [addingFile, setAddingFile] = useState(false);
  const [newFileName, setNewFileName] = useState('');

  const codeContainerRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const hasAutoFocusedOnMountRef = useRef(false);

  // Keep active tab valid when switching PRs
  useEffect(() => {
    if (!tabs.includes(activeTab)) {
      setActiveTab(pyKeys[0] ?? 'openapi.yaml');
      setEditing(false);
    }
  }, [activeTab, pyKeys, tabs]);

  // Auto-focus first offending line on initial mount (e.g. when returning to /review)
  useEffect(() => {
    if (hasAutoFocusedOnMountRef.current) return;
    if (jumpTarget || editing || counterexamples.length === 0) return;

    const first = counterexamples.find(
      (ce) => ce.file_path && Number.isSafeInteger(ce.line_start) && ce.line_start > 0,
    );
    if (!first) return;
    const targetLine = first.line_start;
    if (!Number.isSafeInteger(targetLine) || targetLine <= 0) return;
    const matched = tabs.find((t) => isArtifactMatch(first.file_path, t));
    if (!matched) return;

    hasAutoFocusedOnMountRef.current = true;
    setActiveTab(matched);
    setFlashLine(targetLine);

    const scrollTimer = window.setTimeout(() => {
      const container = codeContainerRef.current;
      if (!container) return;
      const el = container.querySelector<HTMLElement>(`[data-line="${targetLine}"]`);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    }, 60);

    const clearFlashTimer = window.setTimeout(() => {
      setFlashLine(null);
    }, 1650);

    return () => {
      window.clearTimeout(scrollTimer);
      window.clearTimeout(clearFlashTimer);
    };
  }, [counterexamples, editing, jumpTarget, tabs]);

  // Handle jump-to-line navigation
  useEffect(() => {
    if (!jumpTarget) return;
    const targetLine = jumpTarget.line;
    if (!Number.isSafeInteger(targetLine) || targetLine <= 0) return;
    const matched = tabs.find((t) => isArtifactMatch(jumpTarget.filePath, t));
    if (!matched) return;

    setEditing(false);
    setActiveTab(matched);
    setFlashLine(targetLine);

    const scrollTimer = window.setTimeout(() => {
      const container = codeContainerRef.current;
      if (!container) return;
      const el = container.querySelector<HTMLElement>(`[data-line="${targetLine}"]`);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    }, 60);

    const clearFlashTimer = window.setTimeout(() => {
      setFlashLine(null);
    }, 1650);

    return () => {
      window.clearTimeout(scrollTimer);
      window.clearTimeout(clearFlashTimer);
    };
  }, [jumpTarget, tabs]);

  const activeContent = useMemo(() => {
    if (activeTab === 'openapi.yaml') return bundle.openapi_yaml;
    if (activeTab === 'schema.sql') return bundle.sql_ddl;
    if (activeTab === 'pytest.log') return bundle.pytest_log;
    return bundle.python_files[activeTab] ?? '';
  }, [activeTab, bundle]);

  const lines = useMemo(() => activeContent.split(/\r?\n/), [activeContent]);
  const lang = langForTab(activeTab);

  // Group counterexamples per tab & per line
  const violationCountByTab = useMemo(() => {
    const counts = new Map<string, number>();
    for (const t of tabs) counts.set(t, 0);
    for (const ce of counterexamples) {
      const matched = tabs.find((t) => isArtifactMatch(ce.file_path, t));
      if (matched) counts.set(matched, (counts.get(matched) ?? 0) + 1);
    }
    return counts;
  }, [counterexamples, tabs]);

  const cesByLine = useMemo(() => {
    const map = new Map<number, Counterexample[]>();
    for (const ce of counterexamples) {
      if (!isArtifactMatch(ce.file_path, activeTab)) continue;
      const ln = Number.isSafeInteger(ce.line_start) && ce.line_start > 0 ? ce.line_start : 1;
      const existing = map.get(ln) ?? [];
      existing.push(ce);
      map.set(ln, existing);
    }
    return map;
  }, [activeTab, counterexamples]);

  const updateActiveContent = (value: string) => {
    if (activeTab === 'openapi.yaml') {
      onBundleChange({ ...bundle, openapi_yaml: value });
    } else if (activeTab === 'schema.sql') {
      onBundleChange({ ...bundle, sql_ddl: value });
    } else if (activeTab === 'pytest.log') {
      onBundleChange({ ...bundle, pytest_log: value });
    } else {
      onBundleChange({
        ...bundle,
        python_files: { ...bundle.python_files, [activeTab]: value },
      });
    }
  };

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeContent);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    } catch {
      // Ignore clipboard failure
    }
  };

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const lower = file.name.toLowerCase();
    if (lower.endsWith('.yaml') || lower.endsWith('.yml')) {
      onBundleChange({ ...bundle, openapi_yaml: text });
      setActiveTab('openapi.yaml');
    } else if (lower.endsWith('.sql')) {
      onBundleChange({ ...bundle, sql_ddl: text });
      setActiveTab('schema.sql');
    } else if (lower.endsWith('.log') || lower.endsWith('.txt')) {
      onBundleChange({ ...bundle, pytest_log: text });
      setActiveTab('pytest.log');
    } else {
      const targetName = file.name.endsWith('.py') ? file.name : `${file.name}.py`;
      onBundleChange({
        ...bundle,
        python_files: { ...bundle.python_files, [targetName]: text },
      });
      setActiveTab(targetName);
    }
    e.target.value = '';
  };

  const handleAddPyFile = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = newFileName.trim();
    if (!trimmed) return;
    const path = trimmed.endsWith('.py') ? trimmed : `${trimmed}.py`;
    if (!(path in bundle.python_files)) {
      onBundleChange({
        ...bundle,
        python_files: {
          ...bundle.python_files,
          [path]: `# ${path}\n`,
        },
      });
    }
    setActiveTab(path);
    setNewFileName('');
    setAddingFile(false);
    setEditing(true);
  };

  return (
    <div className="vs-code-surface flex h-full min-h-0 min-w-0 flex-1 flex-col">
      {/* Unified Single 38px File-Tab Header */}
      <div className="vs-code-header flex h-[38px] shrink-0 items-center justify-between gap-2 border-b px-2">
        <div
          className="thin-scroll-dark flex h-full min-w-0 flex-1 items-center gap-0.5 overflow-x-auto"
          role="tablist"
          aria-label="Repository artifacts"
        >
          {tabs.map((tab) => {
            const isActive = tab === activeTab;
            const vCount = violationCountByTab.get(tab) ?? 0;
            return (
              <button
                key={tab}
                type="button"
                role="tab"
                aria-selected={isActive}
                onClick={() => {
                  setActiveTab(tab);
                  setEditing(false);
                }}
                className={`relative inline-flex h-full shrink-0 items-center gap-1.5 whitespace-nowrap px-2.5 font-mono text-[11.5px] transition-colors ${
                  isActive
                    ? 'bg-[#13171E] text-[#E6EDF3]'
                    : 'text-[#8B949E] hover:bg-white/[0.04] hover:text-[#C9D1D9]'
                }`}
              >
                <FileCode2 className="h-3 w-3 shrink-0 opacity-60" />
                <span>{tab}</span>
                {vCount > 0 && (
                  <span className="rounded bg-rose-500/20 px-1 py-px font-mono text-[10px] font-semibold tabular-nums text-rose-300">
                    {vCount}
                  </span>
                )}
                {isActive && (
                  <span className="pointer-events-none absolute inset-x-0 bottom-0 h-[2px] bg-[#E6EDF3]" />
                )}
              </button>
            );
          })}
        </div>

        {/* Right subtle toolbar actions */}
        <div className="flex shrink-0 items-center gap-1">
          {addingFile ? (
            <form onSubmit={handleAddPyFile} className="flex items-center gap-1">
              <input
                type="text"
                value={newFileName}
                onChange={(e) => setNewFileName(e.target.value)}
                placeholder="app/new.py"
                autoFocus
                onKeyDown={(e) => {
                  if (e.key === 'Escape') setAddingFile(false);
                }}
                className="h-6 w-28 rounded border border-[#303746] bg-[#0C0E12] px-1.5 font-mono text-[11px] text-[#E6EDF3] placeholder-[#6E7681] focus:border-[#58A6FF] focus:outline-none"
              />
              <button
                type="submit"
                className="rounded px-1.5 py-0.5 text-[11px] font-medium text-emerald-300 hover:bg-white/10"
              >
                Add
              </button>
            </form>
          ) : (
            <button
              type="button"
              onClick={() => setAddingFile(true)}
              className="inline-flex h-6 items-center gap-1 rounded px-1.5 text-[11px] text-[#8B949E] transition-colors hover:bg-white/[0.06] hover:text-[#E6EDF3]"
              title="Add Python file"
            >
              <FilePlus2 className="h-3 w-3" />
              <span className="hidden lg:inline">.py</span>
            </button>
          )}

          <input
            ref={fileInputRef}
            type="file"
            accept=".py,.yaml,.yml,.sql,.log,.txt"
            onChange={(e) => void handleUploadFile(e)}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex h-6 items-center gap-1 rounded px-1.5 text-[11px] text-[#8B949E] transition-colors hover:bg-white/[0.06] hover:text-[#E6EDF3]"
            title="Upload file into bundle"
          >
            <Upload className="h-3 w-3" />
            <span className="hidden xl:inline">Upload</span>
          </button>

          <button
            type="button"
            onClick={() => void handleCopy()}
            className="inline-flex h-6 items-center gap-1 rounded px-1.5 text-[11px] text-[#8B949E] transition-colors hover:bg-white/[0.06] hover:text-[#E6EDF3]"
            title="Copy file contents"
          >
            {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
            <span className="hidden xl:inline">{copied ? 'Copied' : 'Copy'}</span>
          </button>

          <button
            type="button"
            onClick={() => setEditing((prev) => !prev)}
            className={`inline-flex h-6 items-center gap-1 rounded px-1.5 text-[11px] transition-colors ${
              editing
                ? 'bg-white/10 text-[#E6EDF3]'
                : 'text-[#8B949E] hover:bg-white/[0.06] hover:text-[#E6EDF3]'
            }`}
            title={editing ? 'Done editing' : 'Edit file'}
          >
            <Pencil className="h-3 w-3" />
            <span className="hidden sm:inline">{editing ? 'Done' : 'Edit'}</span>
          </button>
        </div>
      </div>

      {/* Code Body */}
      <div
        ref={codeContainerRef}
        className="thin-scroll-dark min-h-0 flex-1 overflow-auto bg-[#13171E]"
      >
        {editing ? (
          <textarea
            value={activeContent}
            onChange={(e) => updateActiveContent(e.target.value)}
            spellCheck={false}
            aria-label={`Edit ${activeTab}`}
            className="h-full min-h-[360px] w-full resize-none border-0 bg-[#13171E] px-5 py-4 font-mono text-[13.5px] leading-[1.68] text-[#E6EDF3] focus:outline-none"
          />
        ) : (
          <div className="min-w-0 py-3 font-mono text-[13.5px] leading-[1.68]">
            {lines.map((lineText, idx) => {
              const lineNum = idx + 1;
              const lineCes = cesByLine.get(lineNum) ?? [];
              const hasViolation = lineCes.length > 0;
              const isFlashed = flashLine === lineNum;
              const tokens = highlightCodeLine(lineText, lang);

              return (
                <div key={lineNum} data-line={lineNum}>
                  <div
                    className={`flex min-w-0 items-baseline border-l-[3px] pr-4 ${
                      isFlashed
                        ? 'line-flash border-l-rose-400'
                        : hasViolation
                          ? 'border-l-rose-500 bg-rose-500/[0.09]'
                          : 'border-l-transparent hover:bg-white/[0.025]'
                    }`}
                  >
                    <span className="w-12 shrink-0 select-none pr-4 text-right text-[12px] tabular-nums text-[#6E7681]">
                      {lineNum}
                    </span>
                    <span className="min-w-0 flex-1 whitespace-pre-wrap break-words">
                      {tokens.map((tok, tIdx) => (
                        <span key={tIdx} className={tok.cls}>
                          {tok.text}
                        </span>
                      ))}
                    </span>
                  </div>

                  {/* Inline Diagnostic Strip directly beneath offending line */}
                  {lineCes.map((ce) => (
                    <div
                      key={`${ce.claim_id}-${ce.violation_type}`}
                      className="vs-diagnostic-row group mx-3 my-1.5 ml-12 rounded-md border border-rose-500/30 bg-[#1C141A] px-3 py-2 text-[12px] leading-[1.5]"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex min-w-0 items-center gap-2">
                          <span className="shrink-0 rounded bg-rose-500/20 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide text-rose-300">
                            {ce.violation_type}
                          </span>
                          <span className="font-mono text-[11px] font-medium text-[#E6EDF3]">
                            {ce.claim_id}
                          </span>
                        </div>
                        {onQuickFix && (
                          <button
                            type="button"
                            onClick={onQuickFix}
                            disabled={isFixing}
                            className="inline-flex shrink-0 items-center gap-1 rounded bg-amber-500/15 px-2 py-0.5 font-sans text-[11px] font-medium text-amber-300 transition-colors hover:bg-amber-500/25 disabled:opacity-40"
                          >
                            <Sparkles className="h-3 w-3" />
                            <span>Fix</span>
                          </button>
                        )}
                      </div>

                      <div className="mt-1.5 space-y-0.5 font-mono text-[11.5px]">
                        <div className="min-w-0 break-words text-rose-300/95">
                          <span className="mr-1.5 select-none text-rose-400">−</span>
                          <span className="text-rose-200/70">Claimed: </span>
                          {ce.claimed_value}
                        </div>
                        <div className="min-w-0 break-words text-emerald-300/95">
                          <span className="mr-1.5 select-none text-emerald-400">+</span>
                          <span className="text-emerald-200/70">Actual: </span>
                          {ce.ground_truth_value}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
