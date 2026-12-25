import type { AutoFixRecord, Claim } from '../types';

export interface DiffSegment {
  type: 'equal' | 'remove' | 'add';
  value: string;
}

export interface AttrDiffEntry {
  key: string;
  kind: 'added' | 'removed' | 'changed';
  before?: string;
  after?: string;
}

export interface ClaimDiffResult {
  claimId: string;
  before: Claim | null;
  after: Claim | null;
  changed: boolean;
  textChanged: boolean;
  targetChanged: boolean;
  typeChanged: boolean;
  attrsChanged: boolean;
  textSegments: DiffSegment[];
  targetBefore: string;
  targetAfter: string;
  typeBefore: string;
  typeAfter: string;
  attrDiffs: AttrDiffEntry[];
}

function tokenize(text: string): string[] {
  if (!text) return [];
  return text.match(/\s+|[A-Za-z0-9_./:-]+|[^\sA-Za-z0-9_./:-]/g) ?? [text];
}

function pushSegment(out: DiffSegment[], type: DiffSegment['type'], value: string): void {
  if (!value) return;
  const last = out[out.length - 1];
  if (last && last.type === type) {
    last.value += value;
  } else {
    out.push({ type, value });
  }
}

export function computeWordDiff(before: string, after: string): DiffSegment[] {
  if (before === after) {
    return before ? [{ type: 'equal', value: before }] : [];
  }
  if (!before) {
    return [{ type: 'add', value: after }];
  }
  if (!after) {
    return [{ type: 'remove', value: before }];
  }

  const a = tokenize(before);
  const b = tokenize(after);

  // Common prefix & suffix trimming keeps DP matrix small even on long strings
  let prefixLen = 0;
  while (prefixLen < a.length && prefixLen < b.length && a[prefixLen] === b[prefixLen]) {
    prefixLen += 1;
  }

  let aEnd = a.length;
  let bEnd = b.length;
  while (aEnd > prefixLen && bEnd > prefixLen && a[aEnd - 1] === b[bEnd - 1]) {
    aEnd -= 1;
    bEnd -= 1;
  }

  const aMid = a.slice(prefixLen, aEnd);
  const bMid = b.slice(prefixLen, bEnd);
  const out: DiffSegment[] = [];

  if (prefixLen > 0) {
    pushSegment(out, 'equal', a.slice(0, prefixLen).join(''));
  }

  if (aMid.length === 0) {
    if (bMid.length > 0) pushSegment(out, 'add', bMid.join(''));
  } else if (bMid.length === 0) {
    pushSegment(out, 'remove', aMid.join(''));
  } else if (aMid.length * bMid.length > 200000) {
    // Safety fallback for unusually large claim strings
    pushSegment(out, 'remove', aMid.join(''));
    pushSegment(out, 'add', bMid.join(''));
  } else {
    const m = aMid.length;
    const n = bMid.length;
    const dp: Int32Array[] = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));

    for (let i = m - 1; i >= 0; i -= 1) {
      for (let j = n - 1; j >= 0; j -= 1) {
        if (aMid[i] === bMid[j]) {
          dp[i][j] = dp[i + 1][j + 1] + 1;
        } else {
          dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
        }
      }
    }

    let i = 0;
    let j = 0;
    while (i < m && j < n) {
      if (aMid[i] === bMid[j]) {
        pushSegment(out, 'equal', aMid[i]);
        i += 1;
        j += 1;
      } else if (dp[i + 1][j] >= dp[i][j + 1]) {
        pushSegment(out, 'remove', aMid[i]);
        i += 1;
      } else {
        pushSegment(out, 'add', bMid[j]);
        j += 1;
      }
    }
    while (i < m) {
      pushSegment(out, 'remove', aMid[i]);
      i += 1;
    }
    while (j < n) {
      pushSegment(out, 'add', bMid[j]);
      j += 1;
    }
  }

  if (aEnd < a.length) {
    pushSegment(out, 'equal', a.slice(aEnd).join(''));
  }

  return out;
}

function stableFormatValue(val: unknown): string {
  if (val === undefined) return 'undefined';
  if (val === null) return 'null';
  if (typeof val === 'string') return JSON.stringify(val);
  try {
    return JSON.stringify(val);
  } catch {
    return String(val);
  }
}

export function computeAttrDiff(before: Claim | null, after: Claim | null): {
  targetChanged: boolean;
  targetBefore: string;
  targetAfter: string;
  typeChanged: boolean;
  typeBefore: string;
  typeAfter: string;
  attrDiffs: AttrDiffEntry[];
} {
  const targetBefore = before?.target ?? '';
  const targetAfter = after?.target ?? '';
  const typeBefore = before?.claim_type ?? '';
  const typeAfter = after?.claim_type ?? '';

  const beforeAttrs = before?.attributes ?? {};
  const afterAttrs = after?.attributes ?? {};
  const allKeys = Array.from(
    new Set([...Object.keys(beforeAttrs), ...Object.keys(afterAttrs)]),
  ).sort();

  const attrDiffs: AttrDiffEntry[] = [];
  for (const key of allKeys) {
    const inBefore = Object.prototype.hasOwnProperty.call(beforeAttrs, key);
    const inAfter = Object.prototype.hasOwnProperty.call(afterAttrs, key);
    if (inBefore && !inAfter) {
      attrDiffs.push({
        key,
        kind: 'removed',
        before: stableFormatValue(beforeAttrs[key]),
      });
    } else if (!inBefore && inAfter) {
      attrDiffs.push({
        key,
        kind: 'added',
        after: stableFormatValue(afterAttrs[key]),
      });
    } else {
      const bStr = stableFormatValue(beforeAttrs[key]);
      const aStr = stableFormatValue(afterAttrs[key]);
      if (bStr !== aStr) {
        attrDiffs.push({
          key,
          kind: 'changed',
          before: bStr,
          after: aStr,
        });
      }
    }
  }

  return {
    targetChanged: targetBefore !== targetAfter,
    targetBefore,
    targetAfter,
    typeChanged: typeBefore !== typeAfter,
    typeBefore,
    typeAfter,
    attrDiffs,
  };
}

export function computeClaimDiff(before: Claim | null, after: Claim | null): ClaimDiffResult {
  const claimId = after?.claim_id ?? before?.claim_id ?? 'UNKNOWN';
  const beforeText = before?.text ?? '';
  const afterText = after?.text ?? '';
  const textChanged = beforeText !== afterText;
  const textSegments = computeWordDiff(beforeText, afterText);
  const attrMeta = computeAttrDiff(before, after);
  const attrsChanged = attrMeta.attrDiffs.length > 0;
  const changed =
    !before ||
    !after ||
    textChanged ||
    attrMeta.targetChanged ||
    attrMeta.typeChanged ||
    attrsChanged;

  return {
    claimId,
    before,
    after,
    changed,
    textChanged,
    ...attrMeta,
    attrsChanged,
    textSegments,
  };
}

export function computeAllClaimDiffs(
  originalClaims: Claim[],
  repairedClaims: Claim[],
): ClaimDiffResult[] {
  const beforeMap = new Map<string, Claim>();
  for (const c of originalClaims) beforeMap.set(c.claim_id, c);
  const afterMap = new Map<string, Claim>();
  for (const c of repairedClaims) afterMap.set(c.claim_id, c);

  const orderedIds: string[] = [];
  for (const c of originalClaims) {
    if (!orderedIds.includes(c.claim_id)) orderedIds.push(c.claim_id);
  }
  for (const c of repairedClaims) {
    if (!orderedIds.includes(c.claim_id)) orderedIds.push(c.claim_id);
  }

  return orderedIds.map((id) =>
    computeClaimDiff(beforeMap.get(id) ?? null, afterMap.get(id) ?? null),
  );
}

export function findFixedRound(claimId: string, record: AutoFixRecord): number | null {
  for (const entry of record.streamLog) {
    if (entry.event === 'repair_round') {
      const data = entry.raw as { repaired_claim_ids?: string[]; round_idx?: number } | null;
      if (data?.repaired_claim_ids?.includes(claimId)) {
        return typeof data.round_idx === 'number' ? data.round_idx : entry.roundIdx;
      }
    }
  }
  const history = record.cegisResult.history;
  for (let i = 1; i < history.length; i += 1) {
    const prev = history[i - 1].claims.find((c) => c.claim_id === claimId);
    const curr = history[i].claims.find((c) => c.claim_id === claimId);
    if (JSON.stringify(prev) !== JSON.stringify(curr)) {
      return history[i].round_idx;
    }
  }
  if (record.repairedClaimIds.includes(claimId)) {
    return record.cegisResult.rounds_used;
  }
  return null;
}

export function formatRepairedPrMarkdown(
  prNumber: string,
  prTitle: string,
  record: AutoFixRecord,
): string {
  const { cegisResult } = record;
  const diffs = computeAllClaimDiffs(record.originalClaims, record.repairedClaims);
  const changed = diffs.filter((d) => d.changed);
  const lines: string[] = [
    `## ${prNumber} ${prTitle} (VeriSpec CEGIS Repaired)`,
    '',
    `- **Status**: ${cegisResult.converged ? 'VERIFIED (Converged)' : 'FAIL-CLOSED'}`,
    `- **Violations**: ${cegisResult.initial_violations} -> ${cegisResult.final_violations}`,
    `- **Rounds Used**: ${cegisResult.rounds_used}`,
    `- **Collateral Regressions**: ${cegisResult.collateral_regressions}`,
    `- **Model**: \`${record.modelName}\``,
    '',
  ];

  if (changed.length > 0) {
    lines.push('### Repaired Claims', '');
    for (const diff of changed) {
      const round = findFixedRound(diff.claimId, record);
      lines.push(
        `#### ${diff.claimId} (${diff.typeAfter || diff.typeBefore})${round !== null ? ` - Fixed in R${round}` : ''}`,
      );
      if (diff.before) {
        lines.push(`- **Before**: ${diff.before.text}`);
      }
      if (diff.after) {
        lines.push(`- **After**: ${diff.after.text}`);
      }
      if (diff.targetChanged) {
        lines.push(`- **Target**: \`${diff.targetBefore}\` -> \`${diff.targetAfter}\``);
      }
      for (const attr of diff.attrDiffs) {
        if (attr.kind === 'changed') {
          lines.push(`- **Attribute \`${attr.key}\`**: \`${attr.before}\` -> \`${attr.after}\``);
        } else if (attr.kind === 'added') {
          lines.push(`- **Attribute \`${attr.key}\` (added)**: \`${attr.after}\``);
        } else {
          lines.push(`- **Attribute \`${attr.key}\` (removed)**: \`${attr.before}\``);
        }
      }
      lines.push('');
    }
  }

  lines.push('### Verified Claims Snapshot', '');
  for (const c of record.repairedClaims) {
    lines.push(`- **${c.claim_id}** (\`${c.claim_type}\`): ${c.text}`);
  }

  return lines.join('\n');
}
