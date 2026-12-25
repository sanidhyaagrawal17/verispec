export interface HighlightToken {
  text: string;
  cls: string;
}

const PY_KEYWORDS = new Set([
  'from',
  'import',
  'as',
  'def',
  'async',
  'await',
  'class',
  'return',
  'if',
  'elif',
  'else',
  'for',
  'in',
  'while',
  'try',
  'except',
  'finally',
  'raise',
  'with',
  'pass',
  'True',
  'False',
  'None',
  'and',
  'or',
  'not',
  'is',
  'lambda',
]);

const PY_BUILTINS = new Set([
  'dict',
  'list',
  'str',
  'int',
  'float',
  'bool',
  'set',
  'tuple',
  'max',
  'min',
  'len',
  'Depends',
  'Query',
  'HTTPException',
  'APIRouter',
  'BaseModel',
  'Decimal',
  'status',
]);

const SQL_KEYWORDS = new Set([
  'CREATE',
  'TABLE',
  'UNIQUE',
  'INDEX',
  'ON',
  'PRIMARY',
  'KEY',
  'NOT',
  'NULL',
  'DEFAULT',
  'REFERENCES',
  'CHECK',
  'CONSTRAINT',
  'FOREIGN',
  'VARCHAR',
  'INTEGER',
  'BIGINT',
  'TEXT',
  'UUID',
  'BOOLEAN',
  'TIMESTAMPTZ',
  'TIMESTAMP',
  'NUMERIC',
  'SERIAL',
  'ALTER',
  'ADD',
  'DROP',
  'NOW',
]);

function highlightPython(line: string): HighlightToken[] {
  const tokens: HighlightToken[] = [];
  const regex =
    /(#.*$)|(@[A-Za-z_][\w.]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_]\w*\b)/g;

  let lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(line)) !== null) {
    if (match.index > lastIndex) {
      tokens.push({ text: line.slice(lastIndex, match.index), cls: 'text-slate-300' });
    }
    const [full, comment, decorator, str, num, ident] = match;
    if (comment) {
      tokens.push({ text: full, cls: 'text-slate-500 italic' });
    } else if (decorator) {
      tokens.push({ text: full, cls: 'text-amber-300' });
    } else if (str) {
      tokens.push({ text: full, cls: 'text-emerald-300' });
    } else if (num) {
      tokens.push({ text: full, cls: 'text-sky-300' });
    } else if (ident) {
      if (PY_KEYWORDS.has(ident)) {
        tokens.push({ text: full, cls: 'text-violet-300 font-medium' });
      } else if (PY_BUILTINS.has(ident)) {
        tokens.push({ text: full, cls: 'text-cyan-300' });
      } else {
        tokens.push({ text: full, cls: 'text-slate-100' });
      }
    }
    lastIndex = match.index + full.length;
  }

  if (lastIndex < line.length) {
    tokens.push({ text: line.slice(lastIndex), cls: 'text-slate-300' });
  }
  return tokens.length > 0 ? tokens : [{ text: line, cls: 'text-slate-200' }];
}

function highlightYaml(line: string): HighlightToken[] {
  const commentMatch = line.match(/^(\s*)(#.*)$/);
  if (commentMatch) {
    return [
      { text: commentMatch[1], cls: '' },
      { text: commentMatch[2], cls: 'text-slate-500 italic' },
    ];
  }

  const keyVal = line.match(/^(\s*(?:-\s+)?)([A-Za-z0-9_/'".-]+)(:)(.*)$/);
  if (keyVal) {
    const [, indent, key, colon, rest] = keyVal;
    const tokens: HighlightToken[] = [];
    if (indent) tokens.push({ text: indent, cls: 'text-slate-400' });
    tokens.push({ text: key, cls: 'text-sky-300' });
    tokens.push({ text: colon, cls: 'text-slate-400' });
    if (rest) {
      const trimmed = rest.trim();
      if (trimmed === 'true' || trimmed === 'false' || trimmed === 'null') {
        tokens.push({ text: rest, cls: 'text-amber-300' });
      } else if (/^['"].*['"]$/.test(trimmed)) {
        tokens.push({ text: rest, cls: 'text-emerald-300' });
      } else if (/^\d+(?:\.\d+)?$/.test(trimmed)) {
        tokens.push({ text: rest, cls: 'text-cyan-300' });
      } else {
        tokens.push({ text: rest, cls: 'text-slate-200' });
      }
    }
    return tokens;
  }

  const listStr = line.match(/^(\s*-\s+)(.+)$/);
  if (listStr) {
    return [
      { text: listStr[1], cls: 'text-slate-400' },
      { text: listStr[2], cls: 'text-emerald-300' },
    ];
  }

  return [{ text: line, cls: 'text-slate-200' }];
}

function highlightSql(line: string): HighlightToken[] {
  const tokens: HighlightToken[] = [];
  const regex =
    /(--.*$)|('(?:\\.|[^'\\])*')|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_]\w*\b)/g;

  let lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(line)) !== null) {
    if (match.index > lastIndex) {
      tokens.push({ text: line.slice(lastIndex, match.index), cls: 'text-slate-300' });
    }
    const [full, comment, str, num, ident] = match;
    if (comment) {
      tokens.push({ text: full, cls: 'text-slate-500 italic' });
    } else if (str) {
      tokens.push({ text: full, cls: 'text-emerald-300' });
    } else if (num) {
      tokens.push({ text: full, cls: 'text-sky-300' });
    } else if (ident) {
      if (SQL_KEYWORDS.has(ident.toUpperCase())) {
        tokens.push({ text: full, cls: 'text-violet-300 font-medium' });
      } else {
        tokens.push({ text: full, cls: 'text-slate-100' });
      }
    }
    lastIndex = match.index + full.length;
  }

  if (lastIndex < line.length) {
    tokens.push({ text: line.slice(lastIndex), cls: 'text-slate-300' });
  }
  return tokens.length > 0 ? tokens : [{ text: line, cls: 'text-slate-200' }];
}

function highlightJson(line: string): HighlightToken[] {
  const tokens: HighlightToken[] = [];
  const regex =
    /("(?:\\.|[^"\\])*")(\s*:)?|\b(true|false|null)\b|(-?\b\d+(?:\.\d+)?\b)/g;

  let lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(line)) !== null) {
    if (match.index > lastIndex) {
      tokens.push({ text: line.slice(lastIndex, match.index), cls: 'text-slate-400' });
    }
    const [full, str, colon, boolNull, num] = match;
    if (str && colon) {
      tokens.push({ text: str, cls: 'text-sky-300' });
      tokens.push({ text: colon, cls: 'text-slate-400' });
    } else if (str) {
      tokens.push({ text: str, cls: 'text-emerald-300' });
    } else if (boolNull) {
      tokens.push({ text: full, cls: 'text-amber-300' });
    } else if (num) {
      tokens.push({ text: full, cls: 'text-cyan-300' });
    }
    lastIndex = match.index + full.length;
  }

  if (lastIndex < line.length) {
    tokens.push({ text: line.slice(lastIndex), cls: 'text-slate-400' });
  }
  return tokens.length > 0 ? tokens : [{ text: line, cls: 'text-slate-200' }];
}

function highlightPytest(line: string): HighlightToken[] {
  if (/^=+.*=+$/.test(line.trim())) {
    if (/failed|error/i.test(line)) {
      return [{ text: line, cls: 'text-rose-300 font-medium' }];
    }
    if (/passed/i.test(line)) {
      return [{ text: line, cls: 'text-emerald-300 font-medium' }];
    }
    return [{ text: line, cls: 'text-slate-400 font-medium' }];
  }

  const tokens: HighlightToken[] = [];
  const regex = /(PASSED|FAILED|ERROR|SKIPPED)|(\b\d+(?:\.\d+)?%)|(\[\s*\d+%\])/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(line)) !== null) {
    if (match.index > lastIndex) {
      tokens.push({ text: line.slice(lastIndex, match.index), cls: 'text-slate-300' });
    }
    const [full, status, pct, progress] = match;
    if (status === 'PASSED') {
      tokens.push({ text: full, cls: 'text-emerald-300 font-semibold' });
    } else if (status === 'FAILED' || status === 'ERROR') {
      tokens.push({ text: full, cls: 'text-rose-300 font-semibold' });
    } else if (status === 'SKIPPED') {
      tokens.push({ text: full, cls: 'text-amber-300 font-semibold' });
    } else if (pct) {
      tokens.push({ text: full, cls: 'text-cyan-300 font-medium' });
    } else if (progress) {
      tokens.push({ text: full, cls: 'text-slate-400' });
    }
    lastIndex = match.index + full.length;
  }

  if (lastIndex < line.length) {
    tokens.push({ text: line.slice(lastIndex), cls: 'text-slate-300' });
  }
  return tokens.length > 0 ? tokens : [{ text: line, cls: 'text-slate-300' }];
}

export function highlightCodeLine(
  line: string,
  lang: 'python' | 'yaml' | 'sql' | 'json' | 'pytest',
): HighlightToken[] {
  if (!line) return [{ text: ' ', cls: '' }];
  switch (lang) {
    case 'python':
      return highlightPython(line);
    case 'yaml':
      return highlightYaml(line);
    case 'sql':
      return highlightSql(line);
    case 'json':
      return highlightJson(line);
    case 'pytest':
      return highlightPytest(line);
    default:
      return [{ text: line, cls: 'text-slate-200' }];
  }
}
