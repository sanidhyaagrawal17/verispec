"""Atomic multi-tenant SQLite WAL ledger for VeriSpec IAM, GitHub vault, and verification runs."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from verispec.schemas import CEGISResult, SlicedContext, VerificationResult

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS verification_runs (
    run_id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    passed INTEGER NOT NULL,
    total_claims INTEGER NOT NULL,
    initial_violations INTEGER NOT NULL,
    final_violations INTEGER NOT NULL,
    rounds_used INTEGER NOT NULL,
    token_reduction_pct REAL NOT NULL,
    verify_latency_ms REAL NOT NULL,
    collateral_regressions INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    user_id TEXT,
    org_id TEXT
);

CREATE TABLE IF NOT EXISTS cegis_rounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    round_idx INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    failed_claims INTEGER NOT NULL,
    violation_count INTEGER NOT NULL,
    verify_latency_ms REAL NOT NULL,
    repaired_text TEXT NOT NULL,
    round_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES verification_runs(run_id) ON DELETE CASCADE,
    UNIQUE (run_id, round_idx)
);

CREATE TABLE IF NOT EXISTS organizations (
    org_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    slug TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'reviewer')),
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS org_memberships (
    org_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('owner', 'admin', 'reviewer')),
    created_at TEXT NOT NULL,
    PRIMARY KEY (org_id, user_id),
    FOREIGN KEY (org_id) REFERENCES organizations(org_id) ON DELETE CASCADE,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    org_id TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    csrf_token TEXT NOT NULL,
    ip_address TEXT,
    user_agent TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    revoked_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE,
    FOREIGN KEY (org_id) REFERENCES organizations(org_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS api_keys (
    key_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    org_id TEXT NOT NULL,
    name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    scopes_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_used_at TEXT,
    revoked_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE,
    FOREIGN KEY (org_id) REFERENCES organizations(org_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS github_connections (
    user_id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    github_login TEXT NOT NULL,
    github_name TEXT NOT NULL,
    avatar_url TEXT NOT NULL,
    auth_method TEXT NOT NULL CHECK (auth_method IN ('pat', 'oauth')),
    token_ciphertext TEXT NOT NULL,
    token_nonce TEXT NOT NULL,
    token_masked TEXT NOT NULL,
    scopes_json TEXT NOT NULL,
    connected_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE,
    FOREIGN KEY (org_id) REFERENCES organizations(org_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS security_audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    org_id TEXT,
    user_id TEXT,
    actor_email TEXT,
    action TEXT NOT NULL,
    resource_type TEXT,
    resource_id TEXT,
    status TEXT NOT NULL,
    ip_address TEXT,
    detail TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    idem_key TEXT PRIMARY KEY,
    user_id TEXT,
    org_id TEXT,
    endpoint TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_verification_runs_repo_id
    ON verification_runs (repo_id);

CREATE INDEX IF NOT EXISTS idx_verification_runs_created_at
    ON verification_runs (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_verification_runs_mode
    ON verification_runs (mode);

CREATE INDEX IF NOT EXISTS idx_cegis_rounds_run_round
    ON cegis_rounds (run_id, round_idx);

CREATE INDEX IF NOT EXISTS idx_sessions_user_id
    ON sessions (user_id);

CREATE INDEX IF NOT EXISTS idx_api_keys_user_id
    ON api_keys (user_id);

CREATE INDEX IF NOT EXISTS idx_audit_logs_created_at
    ON security_audit_logs (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_audit_logs_action
    ON security_audit_logs (action);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_future_iso(days: int = 7) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()


def _slugify(text: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in text).strip("-")
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned[:48] or "workspace"


class LastAdminError(ValueError):
    """Raised when an operation would demote or deactivate the last active admin."""


class DuplicateEmailError(ValueError):
    """Raised when registering an email that already exists."""


class AuditStore:
    """Thread-safe, atomic SQLite WAL persistence layer with multi-tenant isolation."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=30000;")
        return conn

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = self._open_conn()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        """Explicit atomic transaction using BEGIN IMMEDIATE by default."""
        conn = self._open_conn()
        try:
            conn.execute("BEGIN IMMEDIATE;" if immediate else "BEGIN;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            # Safe additive migration for pre-v5 SQLite databases (zero data loss).
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(verification_runs);").fetchall()
            }
            if "user_id" not in cols:
                conn.execute("ALTER TABLE verification_runs ADD COLUMN user_id TEXT;")
            if "org_id" not in cols:
                conn.execute("ALTER TABLE verification_runs ADD COLUMN org_id TEXT;")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_verification_runs_org_created "
                "ON verification_runs (org_id, created_at DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_verification_runs_user_id "
                "ON verification_runs (user_id);"
            )

    def journal_mode(self) -> str:
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row else ""

    def record_security_event(
        self,
        *,
        action: str,
        status: str,
        org_id: str | None = None,
        user_id: str | None = None,
        actor_email: str | None = None,
        resource_type: str | None = None,
        resource_id: str | None = None,
        ip_address: str | None = None,
        detail: str | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        sql = """
            INSERT INTO security_audit_logs (
                org_id, user_id, actor_email, action, resource_type,
                resource_id, status, ip_address, detail, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            org_id,
            user_id,
            actor_email,
            action,
            resource_type,
            resource_id,
            status,
            ip_address,
            (detail or "")[:500] or None,
            _utc_now_iso(),
        )
        if conn is not None:
            conn.execute(sql, params)
            return
        with self.transaction(immediate=True) as tx:
            tx.execute(sql, params)

    # ------------------------------------------------------------------
    # IAM: Users, Organizations, Sessions, API Keys
    # ------------------------------------------------------------------

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        norm = email.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.user_id, u.email, u.display_name, u.password_hash,
                       u.role, u.is_active, u.created_at, u.updated_at, u.last_login_at,
                       m.org_id, o.name AS org_name, o.slug AS org_slug
                FROM users u
                LEFT JOIN org_memberships m ON m.user_id = u.user_id
                LEFT JOIN organizations o ON o.org_id = m.org_id
                WHERE u.email = ?
                LIMIT 1
                """,
                (norm,),
            ).fetchone()
            return dict(row) if row is not None else None

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.user_id, u.email, u.display_name, u.password_hash,
                       u.role, u.is_active, u.created_at, u.updated_at, u.last_login_at,
                       m.org_id, o.name AS org_name, o.slug AS org_slug
                FROM users u
                LEFT JOIN org_memberships m ON m.user_id = u.user_id
                LEFT JOIN organizations o ON o.org_id = m.org_id
                WHERE u.user_id = ?
                LIMIT 1
                """,
                (user_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def register_user_atomic(
        self,
        *,
        email: str,
        display_name: str,
        password_hash: str,
        org_name: str | None = None,
        force_role: str | None = None,
        token_hash: str | None = None,
        csrf_token: str | None = None,
        ip_address: str | None = None,
        user_agent: str | None = None,
        session_ttl_days: int = 7,
    ) -> dict[str, Any]:
        """Atomically register a user, org, membership, optional session, and audit log."""
        norm_email = email.strip().lower()
        clean_name = display_name.strip()[:80] or norm_email.split("@", 1)[0]
        now = _utc_now_iso()
        user_id = f"usr_{uuid4().hex[:16]}"
        org_id = f"org_{uuid4().hex[:16]}"
        resolved_org_name = (org_name or f"{clean_name}'s Workspace").strip()[:80]
        slug = f"{_slugify(resolved_org_name)}-{uuid4().hex[:6]}"
        session_id = f"ses_{uuid4().hex[:16]}" if token_hash else None
        expires_at = _utc_future_iso(session_ttl_days)

        with self.transaction(immediate=True) as conn:
            existing = conn.execute(
                "SELECT 1 FROM users WHERE email = ? LIMIT 1",
                (norm_email,),
            ).fetchone()
            if existing is not None:
                raise DuplicateEmailError("An account with this email already exists.")

            count_row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            is_first = int(count_row["cnt"]) == 0 if count_row is not None else True
            if force_role in {"admin", "reviewer"}:
                role = force_role
            else:
                role = "admin" if is_first else "reviewer"
            membership_role = "owner" if role == "admin" else "reviewer"

            conn.execute(
                """
                INSERT INTO organizations (org_id, name, slug, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (org_id, resolved_org_name, slug, now),
            )
            conn.execute(
                """
                INSERT INTO users (
                    user_id, email, display_name, password_hash, role,
                    is_active, created_at, updated_at, last_login_at
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (user_id, norm_email, clean_name, password_hash, role, now, now, now if token_hash else None),
            )
            conn.execute(
                """
                INSERT INTO org_memberships (org_id, user_id, role, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (org_id, user_id, membership_role, now),
            )
            if session_id and token_hash and csrf_token:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, user_id, org_id, token_hash, csrf_token,
                        ip_address, user_agent, created_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        user_id,
                        org_id,
                        token_hash,
                        csrf_token,
                        ip_address,
                        (user_agent or "")[:240] or None,
                        now,
                        expires_at,
                    ),
                )
            self.record_security_event(
                conn=conn,
                org_id=org_id,
                user_id=user_id,
                actor_email=norm_email,
                action="auth.register",
                resource_type="user",
                resource_id=user_id,
                status="success",
                ip_address=ip_address,
                detail=f"Registered role={role} first_user={is_first}",
            )

        return {
            "user_id": user_id,
            "email": norm_email,
            "display_name": clean_name,
            "role": role,
            "is_active": True,
            "org_id": org_id,
            "org_name": resolved_org_name,
            "org_slug": slug,
            "session_id": session_id,
            "csrf_token": csrf_token,
            "expires_at": expires_at if session_id else None,
            "created_at": now,
        }

    def create_session(
        self,
        *,
        user_id: str,
        org_id: str,
        token_hash: str,
        csrf_token: str,
        ip_address: str | None = None,
        user_agent: str | None = None,
        ttl_days: int = 7,
    ) -> dict[str, Any]:
        session_id = f"ses_{uuid4().hex[:16]}"
        now = _utc_now_iso()
        expires_at = _utc_future_iso(ttl_days)
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, user_id, org_id, token_hash, csrf_token,
                    ip_address, user_agent, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    user_id,
                    org_id,
                    token_hash,
                    csrf_token,
                    ip_address,
                    (user_agent or "")[:240] or None,
                    now,
                    expires_at,
                ),
            )
            conn.execute(
                "UPDATE users SET last_login_at = ?, updated_at = ? WHERE user_id = ?",
                (now, now, user_id),
            )
        return {
            "session_id": session_id,
            "user_id": user_id,
            "org_id": org_id,
            "csrf_token": csrf_token,
            "created_at": now,
            "expires_at": expires_at,
        }

    def get_session_by_token_hash(self, token_hash: str) -> dict[str, Any] | None:
        now = _utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.session_id, s.user_id, s.org_id, s.csrf_token,
                       s.ip_address, s.user_agent, s.created_at, s.expires_at,
                       s.revoked_at,
                       u.email, u.display_name, u.role, u.is_active,
                       o.name AS org_name, o.slug AS org_slug
                FROM sessions s
                JOIN users u ON u.user_id = s.user_id
                JOIN organizations o ON o.org_id = s.org_id
                WHERE s.token_hash = ?
                  AND s.revoked_at IS NULL
                  AND s.expires_at > ?
                  AND u.is_active = 1
                LIMIT 1
                """,
                (token_hash, now),
            ).fetchone()
            return dict(row) if row is not None else None

    def revoke_session(self, session_id: str, *, user_id: str | None = None) -> bool:
        now = _utc_now_iso()
        with self.transaction(immediate=True) as conn:
            if user_id:
                cur = conn.execute(
                    "UPDATE sessions SET revoked_at = ? WHERE session_id = ? AND user_id = ? AND revoked_at IS NULL",
                    (now, session_id, user_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE sessions SET revoked_at = ? WHERE session_id = ? AND revoked_at IS NULL",
                    (now, session_id),
                )
            return cur.rowcount > 0

    def revoke_all_user_sessions(
        self,
        user_id: str,
        *,
        except_session_id: str | None = None,
    ) -> int:
        now = _utc_now_iso()
        with self.transaction(immediate=True) as conn:
            if except_session_id:
                cur = conn.execute(
                    """
                    UPDATE sessions
                    SET revoked_at = ?
                    WHERE user_id = ? AND session_id != ? AND revoked_at IS NULL
                    """,
                    (now, user_id, except_session_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                    (now, user_id),
                )
            return int(cur.rowcount)

    def list_user_sessions(self, user_id: str) -> list[dict[str, Any]]:
        now = _utc_now_iso()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, ip_address, user_agent, created_at, expires_at
                FROM sessions
                WHERE user_id = ? AND revoked_at IS NULL AND expires_at > ?
                ORDER BY created_at DESC
                """,
                (user_id, now),
            ).fetchall()
            return [dict(r) for r in rows]

    def create_api_key(
        self,
        *,
        user_id: str,
        org_id: str,
        name: str,
        key_prefix: str,
        key_hash: str,
        scopes: list[str] | None = None,
    ) -> dict[str, Any]:
        key_id = f"key_{uuid4().hex[:16]}"
        now = _utc_now_iso()
        scope_list = scopes or ["verify", "cegis", "runs:read", "github:read"]
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, user_id, org_id, name, key_prefix, key_hash,
                    scopes_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key_id,
                    user_id,
                    org_id,
                    name.strip()[:64] or "API Key",
                    key_prefix,
                    key_hash,
                    json.dumps(scope_list),
                    now,
                ),
            )
        return {
            "key_id": key_id,
            "name": name.strip()[:64] or "API Key",
            "key_prefix": key_prefix,
            "scopes": scope_list,
            "created_at": now,
        }

    def get_principal_by_api_key_hash(self, key_hash: str) -> dict[str, Any] | None:
        now = _utc_now_iso()
        with self.transaction(immediate=True) as conn:
            row = conn.execute(
                """
                SELECT k.key_id, k.user_id, k.org_id, k.name AS key_name,
                       k.scopes_json,
                       u.email, u.display_name, u.role, u.is_active,
                       o.name AS org_name, o.slug AS org_slug
                FROM api_keys k
                JOIN users u ON u.user_id = k.user_id
                JOIN organizations o ON o.org_id = k.org_id
                WHERE k.key_hash = ? AND k.revoked_at IS NULL AND u.is_active = 1
                LIMIT 1
                """,
                (key_hash,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE api_keys SET last_used_at = ? WHERE key_id = ?",
                (now, row["key_id"]),
            )
            data = dict(row)
            data["scopes"] = json.loads(data.pop("scopes_json"))
            return data

    def list_api_keys(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT key_id, name, key_prefix, scopes_json, created_at, last_used_at, revoked_at
                FROM api_keys
                WHERE user_id = ?
                ORDER BY created_at DESC
                """,
                (user_id,),
            ).fetchall()
            result: list[dict[str, Any]] = []
            for r in rows:
                result.append(
                    {
                        "key_id": r["key_id"],
                        "name": r["name"],
                        "key_prefix": r["key_prefix"],
                        "scopes": json.loads(r["scopes_json"]),
                        "created_at": r["created_at"],
                        "last_used_at": r["last_used_at"],
                        "revoked_at": r["revoked_at"],
                    }
                )
            return result

    def revoke_api_key(self, key_id: str, user_id: str) -> bool:
        now = _utc_now_iso()
        with self.transaction(immediate=True) as conn:
            cur = conn.execute(
                """
                UPDATE api_keys
                SET revoked_at = ?
                WHERE key_id = ? AND user_id = ? AND revoked_at IS NULL
                """,
                (now, key_id, user_id),
            )
            return cur.rowcount > 0

    def update_user_profile(self, user_id: str, display_name: str) -> dict[str, Any] | None:
        clean_name = display_name.strip()[:80]
        now = _utc_now_iso()
        with self.transaction(immediate=True) as conn:
            cur = conn.execute(
                "UPDATE users SET display_name = ?, updated_at = ? WHERE user_id = ?",
                (clean_name, now, user_id),
            )
            if cur.rowcount == 0:
                return None
        return self.get_user_by_id(user_id)

    def change_user_password_atomic(
        self,
        *,
        user_id: str,
        new_password_hash: str,
        keep_session_id: str | None = None,
    ) -> bool:
        now = _utc_now_iso()
        with self.transaction(immediate=True) as conn:
            cur = conn.execute(
                "UPDATE users SET password_hash = ?, updated_at = ? WHERE user_id = ?",
                (new_password_hash, now, user_id),
            )
            if cur.rowcount == 0:
                return False
            if keep_session_id:
                conn.execute(
                    """
                    UPDATE sessions
                    SET revoked_at = ?
                    WHERE user_id = ? AND session_id != ? AND revoked_at IS NULL
                    """,
                    (now, user_id, keep_session_id),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                    (now, user_id),
                )
            return True

    # ------------------------------------------------------------------
    # GitHub Connections (Encrypted Vault Metadata)
    # ------------------------------------------------------------------

    def upsert_github_connection(
        self,
        *,
        user_id: str,
        org_id: str,
        github_login: str,
        github_name: str,
        avatar_url: str,
        auth_method: str,
        token_ciphertext: str,
        token_nonce: str,
        token_masked: str,
        scopes: list[str],
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        with self.transaction(immediate=True) as conn:
            existing = conn.execute(
                "SELECT connected_at FROM github_connections WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            connected_at = existing["connected_at"] if existing else now
            conn.execute(
                """
                INSERT INTO github_connections (
                    user_id, org_id, github_login, github_name, avatar_url,
                    auth_method, token_ciphertext, token_nonce, token_masked,
                    scopes_json, connected_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    org_id = excluded.org_id,
                    github_login = excluded.github_login,
                    github_name = excluded.github_name,
                    avatar_url = excluded.avatar_url,
                    auth_method = excluded.auth_method,
                    token_ciphertext = excluded.token_ciphertext,
                    token_nonce = excluded.token_nonce,
                    token_masked = excluded.token_masked,
                    scopes_json = excluded.scopes_json,
                    updated_at = excluded.updated_at
                """,
                (
                    user_id,
                    org_id,
                    github_login,
                    github_name,
                    avatar_url,
                    auth_method,
                    token_ciphertext,
                    token_nonce,
                    token_masked,
                    json.dumps(scopes),
                    connected_at,
                    now,
                ),
            )
        return {
            "connected": True,
            "github_login": github_login,
            "github_name": github_name,
            "avatar_url": avatar_url,
            "auth_method": auth_method,
            "token_masked": token_masked,
            "scopes": scopes,
            "connected_at": connected_at,
            "updated_at": now,
        }

    def get_github_connection(self, user_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT user_id, org_id, github_login, github_name, avatar_url,
                       auth_method, token_ciphertext, token_nonce, token_masked,
                       scopes_json, connected_at, updated_at
                FROM github_connections
                WHERE user_id = ?
                LIMIT 1
                """,
                (user_id,),
            ).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["scopes"] = json.loads(data.pop("scopes_json"))
            return data

    def delete_github_connection(self, user_id: str) -> bool:
        with self.transaction(immediate=True) as conn:
            cur = conn.execute(
                "DELETE FROM github_connections WHERE user_id = ?",
                (user_id,),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Admin Console Queries & Atomic Mutations
    # ------------------------------------------------------------------

    def get_admin_overview(self) -> dict[str, Any]:
        now = _utc_now_iso()
        with self._connect() as conn:
            users_total = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            users_active = conn.execute("SELECT COUNT(*) FROM users WHERE is_active = 1").fetchone()[0]
            admins_active = conn.execute(
                "SELECT COUNT(*) FROM users WHERE role = 'admin' AND is_active = 1"
            ).fetchone()[0]
            orgs_total = conn.execute("SELECT COUNT(*) FROM organizations").fetchone()[0]
            active_sessions = conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE revoked_at IS NULL AND expires_at > ?",
                (now,),
            ).fetchone()[0]
            active_api_keys = conn.execute(
                "SELECT COUNT(*) FROM api_keys WHERE revoked_at IS NULL"
            ).fetchone()[0]
            github_links = conn.execute("SELECT COUNT(*) FROM github_connections").fetchone()[0]
            total_runs = conn.execute("SELECT COUNT(*) FROM verification_runs").fetchone()[0]
            passed_runs = conn.execute(
                "SELECT COUNT(*) FROM verification_runs WHERE passed = 1"
            ).fetchone()[0]
            failed_logins = conn.execute(
                "SELECT COUNT(*) FROM security_audit_logs WHERE action = 'auth.login' AND status = 'denied'"
            ).fetchone()[0]
            audit_events = conn.execute("SELECT COUNT(*) FROM security_audit_logs").fetchone()[0]
        return {
            "users_total": int(users_total),
            "users_active": int(users_active),
            "admins_active": int(admins_active),
            "orgs_total": int(orgs_total),
            "active_sessions": int(active_sessions),
            "active_api_keys": int(active_api_keys),
            "github_connections": int(github_links),
            "total_runs": int(total_runs),
            "passed_runs": int(passed_runs),
            "failed_logins": int(failed_logins),
            "audit_events": int(audit_events),
        }

    def list_all_users(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT u.user_id, u.email, u.display_name, u.role, u.is_active,
                       u.created_at, u.updated_at, u.last_login_at,
                       m.org_id, o.name AS org_name,
                       (SELECT COUNT(*) FROM verification_runs r WHERE r.user_id = u.user_id) AS run_count,
                       (SELECT COUNT(*) FROM github_connections g WHERE g.user_id = u.user_id) AS has_github
                FROM users u
                LEFT JOIN org_memberships m ON m.user_id = u.user_id
                LEFT JOIN organizations o ON o.org_id = m.org_id
                ORDER BY u.created_at ASC
                """
            ).fetchall()
            return [
                {
                    "user_id": r["user_id"],
                    "email": r["email"],
                    "display_name": r["display_name"],
                    "role": r["role"],
                    "is_active": bool(r["is_active"]),
                    "org_id": r["org_id"],
                    "org_name": r["org_name"],
                    "run_count": int(r["run_count"]),
                    "github_connected": bool(r["has_github"]),
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                    "last_login_at": r["last_login_at"],
                }
                for r in rows
            ]

    def admin_update_user_atomic(
        self,
        *,
        target_user_id: str,
        actor_user_id: str,
        actor_email: str,
        role: str | None = None,
        is_active: bool | None = None,
        ip_address: str | None = None,
    ) -> dict[str, Any] | None:
        """Atomically update role/active flag while guarding the last active admin."""
        now = _utc_now_iso()
        with self.transaction(immediate=True) as conn:
            target = conn.execute(
                "SELECT user_id, email, role, is_active FROM users WHERE user_id = ?",
                (target_user_id,),
            ).fetchone()
            if target is None:
                return None

            current_role = str(target["role"])
            current_active = bool(target["is_active"])
            new_role = role if role is not None else current_role
            new_active = is_active if is_active is not None else current_active

            if new_role not in {"admin", "reviewer"}:
                raise ValueError("Role must be 'admin' or 'reviewer'.")

            # Prevent demoting or deactivating the last active admin atomically.
            if current_role == "admin" and current_active and (new_role != "admin" or not new_active):
                other_admins = conn.execute(
                    """
                    SELECT COUNT(*) FROM users
                    WHERE role = 'admin' AND is_active = 1 AND user_id != ?
                    """,
                    (target_user_id,),
                ).fetchone()[0]
                if int(other_admins) == 0:
                    raise LastAdminError("Cannot demote or deactivate the last active admin.")

            conn.execute(
                """
                UPDATE users
                SET role = ?, is_active = ?, updated_at = ?
                WHERE user_id = ?
                """,
                (new_role, int(new_active), now, target_user_id),
            )
            should_revoke = (not new_active) or (current_role == "admin" and new_role != "admin")
            if should_revoke:
                conn.execute(
                    "UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                    (now, target_user_id),
                )
                conn.execute(
                    "UPDATE api_keys SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                    (now, target_user_id),
                )

            self.record_security_event(
                conn=conn,
                user_id=actor_user_id,
                actor_email=actor_email,
                action="admin.user_update",
                resource_type="user",
                resource_id=target_user_id,
                status="success",
                ip_address=ip_address,
                detail=f"target={target['email']} role={current_role}->{new_role} active={current_active}->{new_active}",
            )

        return self.get_user_by_id(target_user_id)

    def list_security_audit_logs(
        self,
        *,
        action: str | None = None,
        status: str | None = None,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        clauses: list[str] = []
        params: list[Any] = []
        if action:
            clauses.append("action = ?")
            params.append(action.strip())
        if status:
            clauses.append("status = ?")
            params.append(status.strip())
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(safe_limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, org_id, user_id, actor_email, action, resource_type,
                       resource_id, status, ip_address, detail, created_at
                FROM security_audit_logs
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Verification & CEGIS Audit Ledger (Row-Level Tenant Isolation)
    # ------------------------------------------------------------------

    def record_verification(
        self,
        *,
        repo_id: str,
        verification: VerificationResult,
        sliced_context: SlicedContext,
        bundle: dict[str, Any] | None = None,
        original_claims: list[dict[str, Any]] | None = None,
        run_id: str | None = None,
        user_id: str | None = None,
        org_id: str | None = None,
    ) -> tuple[str, str]:
        rid = run_id or uuid4().hex
        created_at = _utc_now_iso()
        violation_count = len(verification.counterexamples)
        payload: dict[str, Any] = {
            "verification": verification.model_dump(mode="json"),
            "sliced_context": sliced_context.model_dump(mode="json"),
        }
        if bundle is not None:
            payload["bundle"] = bundle
        if original_claims is not None:
            payload["original_claims"] = original_claims
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO verification_runs (
                    run_id, repo_id, mode, passed, total_claims,
                    initial_violations, final_violations, rounds_used,
                    token_reduction_pct, verify_latency_ms,
                    collateral_regressions, payload_json, created_at,
                    user_id, org_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    repo_id,
                    "verify",
                    int(verification.passed),
                    verification.total_claims,
                    violation_count,
                    violation_count,
                    0,
                    sliced_context.token_reduction_pct,
                    verification.verify_latency_ms,
                    0,
                    json.dumps(payload),
                    created_at,
                    user_id,
                    org_id,
                ),
            )
        return rid, created_at

    def record_cegis(
        self,
        *,
        repo_id: str,
        result: CEGISResult,
        sliced_context: SlicedContext,
        llm_mode: str,
        bundle: dict[str, Any] | None = None,
        original_claims: list[dict[str, Any]] | None = None,
        run_id: str | None = None,
        user_id: str | None = None,
        org_id: str | None = None,
    ) -> tuple[str, str]:
        rid = run_id or uuid4().hex
        created_at = _utc_now_iso()
        total_verify_ms = round(
            sum(r.verification.verify_latency_ms for r in result.history), 3
        )
        total_claims = (
            result.history[0].verification.total_claims
            if result.history
            else len(result.final_claims)
        )
        payload: dict[str, Any] = {
            "result": result.model_dump(mode="json"),
            "sliced_context": sliced_context.model_dump(mode="json"),
            "llm_mode": llm_mode,
        }
        if bundle is not None:
            payload["bundle"] = bundle
        if original_claims is not None:
            payload["original_claims"] = original_claims
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO verification_runs (
                    run_id, repo_id, mode, passed, total_claims,
                    initial_violations, final_violations, rounds_used,
                    token_reduction_pct, verify_latency_ms,
                    collateral_regressions, payload_json, created_at,
                    user_id, org_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    repo_id,
                    "cegis",
                    int(result.converged),
                    total_claims,
                    result.initial_violations,
                    result.final_violations,
                    result.rounds_used,
                    sliced_context.token_reduction_pct,
                    total_verify_ms,
                    result.collateral_regressions,
                    json.dumps(payload),
                    created_at,
                    user_id,
                    org_id,
                ),
            )
            for cegis_round in result.history:
                ver = cegis_round.verification
                conn.execute(
                    """
                    INSERT INTO cegis_rounds (
                        run_id, round_idx, passed, failed_claims,
                        violation_count, verify_latency_ms, repaired_text,
                        round_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rid,
                        cegis_round.round_idx,
                        int(ver.passed),
                        ver.failed_claims,
                        len(ver.counterexamples),
                        ver.verify_latency_ms,
                        cegis_round.repaired_text,
                        json.dumps(cegis_round.model_dump(mode="json")),
                        created_at,
                    ),
                )
        return rid, created_at

    def list_runs(
        self,
        *,
        repo_id: str | None = None,
        limit: int = 50,
        org_id: str | None = None,
        user_id: str | None = None,
        demo_only: bool = False,
        include_all: bool = False,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        clauses: list[str] = []
        params: list[Any] = []
        if repo_id:
            clauses.append("repo_id = ?")
            params.append(repo_id)
        if not include_all:
            if demo_only:
                clauses.append("org_id IS NULL AND user_id IS NULL")
            elif org_id is not None:
                clauses.append("org_id = ?")
                params.append(org_id)
            elif user_id is not None:
                clauses.append("user_id = ?")
                params.append(user_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(safe_limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT run_id, repo_id, mode, passed, total_claims,
                       initial_violations, final_violations, rounds_used,
                       token_reduction_pct, verify_latency_ms,
                       collateral_regressions, created_at, user_id, org_id
                FROM verification_runs
                {where_sql}
                ORDER BY created_at DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()

        return [
            {
                "run_id": row["run_id"],
                "repo_id": row["repo_id"],
                "mode": row["mode"],
                "passed": bool(row["passed"]),
                "total_claims": row["total_claims"],
                "initial_violations": row["initial_violations"],
                "final_violations": row["final_violations"],
                "rounds_used": row["rounds_used"],
                "token_reduction_pct": row["token_reduction_pct"],
                "verify_latency_ms": row["verify_latency_ms"],
                "collateral_regressions": row["collateral_regressions"],
                "user_id": row["user_id"],
                "org_id": row["org_id"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def get_run(
        self,
        run_id: str,
        *,
        org_id: str | None = None,
        demo_only: bool = False,
        is_admin: bool = False,
    ) -> dict[str, Any] | None:
        clauses = ["run_id = ?"]
        params: list[Any] = [run_id]
        if not is_admin:
            if demo_only:
                clauses.append("org_id IS NULL AND user_id IS NULL")
            elif org_id is not None:
                clauses.append("org_id = ?")
                params.append(org_id)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT run_id, repo_id, mode, passed, total_claims,
                       initial_violations, final_violations, rounds_used,
                       token_reduction_pct, verify_latency_ms,
                       collateral_regressions, payload_json, created_at,
                       user_id, org_id
                FROM verification_runs
                WHERE {' AND '.join(clauses)}
                """,
                tuple(params),
            ).fetchone()
            if row is None:
                return None

            round_rows = conn.execute(
                """
                SELECT round_idx, passed, failed_claims, violation_count,
                       verify_latency_ms, repaired_text, round_json, created_at
                FROM cegis_rounds
                WHERE run_id = ?
                ORDER BY round_idx ASC
                """,
                (run_id,),
            ).fetchall()

        return {
            "run_id": row["run_id"],
            "repo_id": row["repo_id"],
            "mode": row["mode"],
            "passed": bool(row["passed"]),
            "total_claims": row["total_claims"],
            "initial_violations": row["initial_violations"],
            "final_violations": row["final_violations"],
            "rounds_used": row["rounds_used"],
            "token_reduction_pct": row["token_reduction_pct"],
            "verify_latency_ms": row["verify_latency_ms"],
            "collateral_regressions": row["collateral_regressions"],
            "user_id": row["user_id"],
            "org_id": row["org_id"],
            "payload": json.loads(row["payload_json"]),
            "cegis_rounds": [
                {
                    "round_idx": r["round_idx"],
                    "passed": bool(r["passed"]),
                    "failed_claims": r["failed_claims"],
                    "violation_count": r["violation_count"],
                    "verify_latency_ms": r["verify_latency_ms"],
                    "repaired_text": r["repaired_text"],
                    "detail": json.loads(r["round_json"]),
                    "created_at": r["created_at"],
                }
                for r in round_rows
            ],
            "created_at": row["created_at"],
        }
