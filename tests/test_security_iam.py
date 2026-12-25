"""Comprehensive security, IAM, isolation, atomicity, and hardening tests for VeriSpec v5."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.exceptions import InvalidTag
from fastapi.testclient import TestClient

from verispec.api.app import create_app
from verispec.api.github_client import GitHubAPIError, GitHubClient
from verispec.api.security import (
    SecretVault,
    extract_client_ip,
    validate_github_ref,
    verify_password,
)
from verispec.schemas import ArtifactBundle, Claim, ClaimType

_STRONG_PW = "SecurePass99!"


def _sample_verify_payload(repo_id: str) -> dict[str, Any]:
    bundle = ArtifactBundle(
        repo_id=repo_id,
        python_files={
            "app/main.py": (
                "from fastapi import FastAPI\n"
                "app = FastAPI()\n"
                "@app.get('/health')\n"
                "def health() -> dict:\n"
                "    return {'ok': True}\n"
            )
        },
    )
    claim = Claim(
        claim_id="c1",
        claim_type=ClaimType.ENDPOINT,
        text="GET /health returns ok",
        target="GET /health",
        attributes={"method": "GET", "path": "/health"},
    )
    return {
        "bundle": bundle.model_dump(mode="json"),
        "claims": [claim.model_dump(mode="json")],
        "max_hops": 1,
    }


def _mock_github_transport(expected_pat: str = "ghp_secretTokenValue1234567890") -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization", "")
        if request.url.path == "/user":
            if auth == f"Bearer {expected_pat}":
                return httpx.Response(
                    200,
                    json={
                        "login": "octocat",
                        "name": "The Octocat",
                        "avatar_url": "https://avatars.githubusercontent.com/u/1?v=4",
                    },
                    headers={"X-OAuth-Scopes": "repo, read:user"},
                )
            return httpx.Response(401, json={"message": "Bad credentials"})
        return httpx.Response(404, json={"message": "Not Found"})

    return httpx.MockTransport(handler)


def _register_user(
    client: TestClient,
    email: str,
    password: str = _STRONG_PW,
    display_name: str = "Test User",
    org_name: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "email": email,
        "password": password,
        "display_name": display_name,
    }
    if org_name:
        payload["org_name"] = org_name
    resp = client.post("/api/v1/auth/register", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _make_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    rate_limit_enabled: bool = False,
    github_transport: httpx.BaseTransport | None = None,
    allowed_scan_roots: list[Path] | None = None,
):
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    monkeypatch.delenv("VERISPEC_ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("VERISPEC_ADMIN_PASSWORD", raising=False)
    db_path = tmp_path / "verispec_sec.db"
    scan_root = tmp_path / "allowed_repos"
    scan_root.mkdir(parents=True, exist_ok=True)
    app = create_app(
        db_path=db_path,
        results_dir=tmp_path / "results",
        allowed_scan_roots=allowed_scan_roots if allowed_scan_roots is not None else [scan_root],
        github_transport=github_transport or _mock_github_transport(),
        rate_limit_enabled=rate_limit_enabled,
    )
    return app, db_path, scan_root


def test_first_admin_bootstrap_and_duplicate_email_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, db_path, _ = _make_app(tmp_path, monkeypatch)

    with TestClient(app) as c1, TestClient(app) as c2:
        first = _register_user(c1, "admin@example.com", display_name="Alice", org_name="Org A")
        second = _register_user(c2, "reviewer@example.com", display_name="Bob", org_name="Org B")

        assert first["user"]["role"] == "admin"
        assert second["user"]["role"] == "reviewer"

        # Repeated duplicate email returns 409 cleanly
        dup = c1.post(
            "/api/v1/auth/register",
            json={"email": "ADMIN@example.com", "password": _STRONG_PW, "display_name": "Dup"},
        )
        assert dup.status_code == 409

    # Concurrent duplicate registration race safety
    def _attempt_race(_idx: int) -> int:
        with TestClient(app) as cx:
            r = cx.post(
                "/api/v1/auth/register",
                json={"email": "race@example.com", "password": _STRONG_PW, "display_name": "Race"},
            )
            return r.status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        codes = list(pool.map(_attempt_race, range(4)))

    assert codes.count(200) == 1
    assert codes.count(409) == 3

    conn = sqlite3.connect(str(db_path))
    try:
        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        org_count = conn.execute("SELECT COUNT(*) FROM organizations").fetchone()[0]
        mem_count = conn.execute("SELECT COUNT(*) FROM org_memberships").fetchone()[0]
        race_count = conn.execute("SELECT COUNT(*) FROM users WHERE email = 'race@example.com'").fetchone()[0]
        assert race_count == 1
        assert user_count == org_count == mem_count == 3
    finally:
        conn.close()


def test_password_policy_scrypt_and_bad_login_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, db_path, _ = _make_app(tmp_path, monkeypatch)

    with TestClient(app) as client:
        # Too short
        r_short = client.post(
            "/api/v1/auth/register",
            json={"email": "weak1@example.com", "password": "Ab1", "display_name": "Weak"},
        )
        assert r_short.status_code in {400, 422}

        # No digit
        r_nodigit = client.post(
            "/api/v1/auth/register",
            json={"email": "weak2@example.com", "password": "OnlyLettersHere", "display_name": "Weak"},
        )
        assert r_nodigit.status_code in {400, 422}

        # No letter
        r_noalpha = client.post(
            "/api/v1/auth/register",
            json={"email": "weak3@example.com", "password": "123456789012", "display_name": "Weak"},
        )
        assert r_noalpha.status_code in {400, 422}

        _register_user(client, "valid@example.com", password=_STRONG_PW)

        # Bad password login -> generic 401
        bad_pw = client.post(
            "/api/v1/auth/login",
            json={"email": "valid@example.com", "password": "WrongPassword123!"},
        )
        # Unknown email login -> same generic 401 message (no enumeration)
        bad_email = client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "WrongPassword123!"},
        )
        assert bad_pw.status_code == 401
        assert bad_email.status_code == 401
        assert bad_pw.json()["detail"] == bad_email.json()["detail"]

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE email = 'valid@example.com'"
        ).fetchone()
        assert row is not None
        stored_hash = str(row["password_hash"])
        assert stored_hash.startswith("scrypt$")
        assert _STRONG_PW not in stored_hash
        assert verify_password(_STRONG_PW, stored_hash) is True
        assert verify_password("WrongPassword123!", stored_hash) is False

        denied_logs = conn.execute(
            "SELECT action, status, actor_email FROM security_audit_logs "
            "WHERE action = 'auth.login' AND status = 'denied'"
        ).fetchall()
        assert len(denied_logs) >= 2
    finally:
        conn.close()


def test_csrf_double_submit_and_bearer_api_key_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch)

    with TestClient(app) as client:
        reg = _register_user(client, "csrf@example.com")
        csrf = reg["csrf_token"]

        # POST without CSRF header -> 403
        r_post_no_csrf = client.post("/api/v1/account/api-keys", json={"name": "no-csrf"})
        assert r_post_no_csrf.status_code == 403

        # PATCH without CSRF header -> 403
        r_patch_no_csrf = client.patch("/api/v1/account/profile", json={"display_name": "Evil"})
        assert r_patch_no_csrf.status_code == 403

        # DELETE without CSRF header -> 403
        r_del_no_csrf = client.delete("/api/v1/github/disconnect")
        assert r_del_no_csrf.status_code == 403

        # POST with valid CSRF header -> 200 (default scopes are read/verify/github)
        r_key = client.post(
            "/api/v1/account/api-keys",
            json={"name": "ci-key"},
            headers={"X-CSRF-Token": csrf},
        )
        assert r_key.status_code == 200
        assert set(r_key.json()["scopes"]) == {"read", "verify", "github"}
        default_api_key = r_key.json()["api_key"]
        assert default_api_key.startswith("vs_live_")

        # Explicit account-scoped key for Bearer CSRF-bypass account mutations
        r_acct_key = client.post(
            "/api/v1/account/api-keys",
            json={"name": "acct-key", "scopes": ["account", "read", "verify", "github"]},
            headers={"X-CSRF-Token": csrf},
        )
        assert r_acct_key.status_code == 200
        raw_api_key = r_acct_key.json()["api_key"]

        # PATCH with valid CSRF header -> 200
        r_patch_ok = client.patch(
            "/api/v1/account/profile",
            json={"display_name": "Updated Name"},
            headers={"X-CSRF-Token": csrf},
        )
        assert r_patch_ok.status_code == 200
        assert r_patch_ok.json()["user"]["display_name"] == "Updated Name"

    # Bearer API key request with 'account' scope succeeds on mutating endpoint WITHOUT CSRF header or cookie
    with TestClient(app) as api_client:
        r_bearer_patch = api_client.patch(
            "/api/v1/account/profile",
            json={"display_name": "Bearer Updated"},
            headers={"Authorization": f"Bearer {raw_api_key}"},
        )
        assert r_bearer_patch.status_code == 200
        assert r_bearer_patch.json()["user"]["display_name"] == "Bearer Updated"

        r_bearer_key = api_client.post(
            "/api/v1/account/api-keys",
            json={"name": "second-key"},
            headers={"Authorization": f"Bearer {raw_api_key}"},
        )
        assert r_bearer_key.status_code == 403

        r_bearer_verify = api_client.post(
            "/api/v1/verify",
            json=_sample_verify_payload("bearer/csrf-bypass"),
            headers={"Authorization": f"Bearer {raw_api_key}"},
        )
        assert r_bearer_verify.status_code == 200


def test_bola_idor_multi_tenant_row_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch)

    with TestClient(app) as client_a, TestClient(app) as client_b, TestClient(app) as guest:
        reg_a = _register_user(client_a, "usera@orga.com", display_name="User A", org_name="Org A")
        reg_b = _register_user(client_b, "userb@orgb.com", display_name="User B", org_name="Org B")

        # User A creates run_a
        ra = client_a.post(
            "/api/v1/verify",
            json=_sample_verify_payload("org-a/repo"),
            headers={"X-CSRF-Token": reg_a["csrf_token"]},
        )
        assert ra.status_code == 200
        run_a = ra.json()["run_id"]

        # User B creates run_b
        rb = client_b.post(
            "/api/v1/verify",
            json=_sample_verify_payload("org-b/repo"),
            headers={"X-CSRF-Token": reg_b["csrf_token"]},
        )
        assert rb.status_code == 200
        run_b = rb.json()["run_id"]

        # Guest creates run_demo
        rd = guest.post("/api/v1/verify", json=_sample_verify_payload("demo/sandbox"))
        assert rd.status_code == 200
        run_demo = rd.json()["run_id"]

        # User A's list contains ONLY run_a
        list_a = client_a.get("/api/v1/runs").json()["runs"]
        ids_a = {r["run_id"] for r in list_a}
        assert ids_a == {run_a}

        # User B's list contains ONLY run_b
        list_b = client_b.get("/api/v1/runs").json()["runs"]
        ids_b = {r["run_id"] for r in list_b}
        assert ids_b == {run_b}

        # Guest list contains ONLY run_demo
        list_g = guest.get("/api/v1/runs").json()["runs"]
        ids_g = {r["run_id"] for r in list_g}
        assert ids_g == {run_demo}

        # User B attempting to read User A's run -> 404 (no existence oracle)
        assert client_b.get(f"/api/v1/runs/{run_a}").status_code == 404

        # Guest attempting to read User A's or User B's run -> 404
        assert guest.get(f"/api/v1/runs/{run_a}").status_code == 404
        assert guest.get(f"/api/v1/runs/{run_b}").status_code == 404

        # Cross-user API key revocation fails (404) and leaves User A's key intact
        ka = client_a.post(
            "/api/v1/account/api-keys",
            json={"name": "a-key"},
            headers={"X-CSRF-Token": reg_a["csrf_token"]},
        )
        assert ka.status_code == 200
        key_a_id = ka.json()["key_id"]
        key_a_raw = ka.json()["api_key"]

        cross_del = client_b.delete(
            f"/api/v1/account/api-keys/{key_a_id}",
            headers={"X-CSRF-Token": reg_b["csrf_token"]},
        )
        assert cross_del.status_code in {403, 404}

        # User A's key is still active
        still_ok = guest.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {key_a_raw}"},
        )
        assert still_ok.status_code == 200
        assert still_ok.json()["authenticated"] is True

        # Cross-user session revocation fails (404)
        sess_a_id = reg_a["session_id"]
        cross_sess_del = client_b.delete(
            f"/api/v1/account/sessions/{sess_a_id}",
            headers={"X-CSRF-Token": reg_b["csrf_token"]},
        )
        assert cross_sess_del.status_code == 404


def test_bfla_rbac_admin_protection_and_last_admin_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch)

    with TestClient(app) as anon, TestClient(app) as admin_c, TestClient(app) as rev_c:
        # Unauthenticated -> 401
        for path in (
            "/api/v1/admin/overview",
            "/api/v1/admin/users",
            "/api/v1/admin/audit-logs",
            "/api/v1/admin/security-posture",
        ):
            assert anon.get(path).status_code == 401
        assert anon.patch("/api/v1/admin/users/usr_fake", json={"role": "admin"}).status_code == 401

        admin_reg = _register_user(admin_c, "admin@corp.com", display_name="Admin")
        rev_reg = _register_user(rev_c, "rev@corp.com", display_name="Reviewer")
        admin_id = admin_reg["user"]["user_id"]
        rev_id = rev_reg["user"]["user_id"]

        # Create API key for reviewer to verify deactivation kills API key too
        rk = rev_c.post(
            "/api/v1/account/api-keys",
            json={"name": "rev-key"},
            headers={"X-CSRF-Token": rev_reg["csrf_token"]},
        )
        assert rk.status_code == 200
        rev_api_key = rk.json()["api_key"]

        # Non-admin reviewer -> 403 on all admin routes
        for path in (
            "/api/v1/admin/overview",
            "/api/v1/admin/users",
            "/api/v1/admin/audit-logs",
            "/api/v1/admin/security-posture",
        ):
            assert rev_c.get(path).status_code == 403
        assert (
            rev_c.patch(
                f"/api/v1/admin/users/{rev_id}",
                json={"role": "admin"},
                headers={"X-CSRF-Token": rev_reg["csrf_token"]},
            ).status_code
            == 403
        )

        # Last-admin atomic guard: sole active admin cannot demote or deactivate self
        demote_self = admin_c.patch(
            f"/api/v1/admin/users/{admin_id}",
            json={"role": "reviewer"},
            headers={"X-CSRF-Token": admin_reg["csrf_token"]},
        )
        assert demote_self.status_code in {400, 409}

        deactivate_self = admin_c.patch(
            f"/api/v1/admin/users/{admin_id}",
            json={"is_active": False},
            headers={"X-CSRF-Token": admin_reg["csrf_token"]},
        )
        assert deactivate_self.status_code in {400, 409}

        me_admin = admin_c.get("/api/v1/auth/me").json()
        assert me_admin["authenticated"] is True
        assert me_admin["user"]["role"] == "admin"
        assert me_admin["user"]["is_active"] is True

        # Admin can deactivate reviewer; reviewer's cookie AND API key immediately fail
        deact = admin_c.patch(
            f"/api/v1/admin/users/{rev_id}",
            json={"is_active": False},
            headers={"X-CSRF-Token": admin_reg["csrf_token"]},
        )
        assert deact.status_code == 200
        assert deact.json()["user"]["is_active"] is False

        assert rev_c.get("/api/v1/account/sessions").status_code == 401
        assert (
            anon.get(
                "/api/v1/account/sessions",
                headers={"Authorization": f"Bearer {rev_api_key}"},
            ).status_code
            == 401
        )


def test_secret_vault_aes_gcm_and_aad_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_pat = "ghp_secretTokenValue1234567890"
    app, db_path, _ = _make_app(
        tmp_path, monkeypatch, github_transport=_mock_github_transport(raw_pat)
    )

    with TestClient(app) as client_a, TestClient(app) as client_b:
        reg_a = _register_user(client_a, "vaulta@example.com")
        reg_b = _register_user(client_b, "vaultb@example.com")

        conn_resp = client_a.post(
            "/api/v1/github/connect/pat",
            json={"token": raw_pat},
            headers={"X-CSRF-Token": reg_a["csrf_token"]},
        )
        assert conn_resp.status_code == 200
        assert raw_pat not in json.dumps(conn_resp.json())

        status_resp = client_a.get("/api/v1/github/status")
        assert status_resp.status_code == 200
        assert raw_pat not in json.dumps(status_resp.json())

    # Raw PAT must NEVER appear anywhere in SQLite database bytes
    db_bytes = db_path.read_bytes()
    assert raw_pat.encode("utf-8") not in db_bytes

    # Inspect ciphertext/nonce and verify AAD tenant binding
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT user_id, org_id, token_ciphertext, token_nonce FROM github_connections LIMIT 1"
        ).fetchone()
        assert row is not None
        assert raw_pat not in row["token_ciphertext"]
    finally:
        conn.close()

    vault: SecretVault = app.state.vault
    good_aad = SecretVault.build_aad(reg_a["user"]["user_id"], reg_a["user"]["org_id"], "github_token")
    assert vault.decrypt_secret(row["token_ciphertext"], row["token_nonce"], good_aad) == raw_pat

    wrong_aad = SecretVault.build_aad(reg_b["user"]["user_id"], reg_b["user"]["org_id"], "github_token")
    with pytest.raises(ValueError) as exc_info:
        vault.decrypt_secret(row["token_ciphertext"], row["token_nonce"], wrong_aad)
    assert isinstance(exc_info.value.__cause__, InvalidTag)


def test_sqlite_pragmas_and_transaction_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch)
    store = app.state.store

    with store._connect() as conn:
        journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        sync_val = conn.execute("PRAGMA synchronous;").fetchone()[0]
        fk_val = conn.execute("PRAGMA foreign_keys;").fetchone()[0]

    assert str(journal).lower() == "wal"
    assert int(sync_val) == 2
    assert int(fk_val) == 1

    # Simulated mid-transaction failure rolls back completely
    with pytest.raises(RuntimeError, match="boom"):
        with store.transaction() as tx:
            tx.execute(
                "INSERT INTO organizations (org_id, name, slug, created_at) VALUES (?, ?, ?, ?)",
                ("org_rollback_test", "Rollback Org", "rollback-org", "2026-01-01T00:00:00+00:00"),
            )
            raise RuntimeError("boom")

    with store._connect() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM organizations WHERE org_id = 'org_rollback_test'"
        ).fetchone()[0]
    assert int(count) == 0


def test_path_traversal_jail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, _, scan_root = _make_app(tmp_path, monkeypatch)

    with TestClient(app) as client:
        reg = _register_user(client, "jailadmin@example.com")
        csrf_hdr = {"X-CSRF-Token": reg["csrf_token"]}

        r_win = client.post(
            "/api/v1/scan-repo",
            json={"repo_path": r"C:\Windows\System32"},
            headers=csrf_hdr,
        )
        assert r_win.status_code == 403

        r_rel = client.post(
            "/api/v1/scan-repo",
            json={"repo_path": str(scan_root / ".." / "..")},
            headers=csrf_hdr,
        )
        assert r_rel.status_code == 403


def test_owasp_security_headers_and_body_size_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch)

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        hdrs = resp.headers
        assert "default-src 'self'" in hdrs.get("content-security-policy", "")
        assert hdrs.get("x-content-type-options") == "nosniff"
        assert hdrs.get("x-frame-options") == "DENY"
        assert hdrs.get("referrer-policy") == "strict-origin-when-cross-origin"
        assert "camera=()" in hdrs.get("permissions-policy", "")
        assert hdrs.get("cross-origin-opener-policy") == "same-origin"

        # > 5 MiB request body rejected with 413
        oversized = "x" * (5 * 1024 * 1024 + 1024)
        big_resp = client.post(
            "/api/v1/parse-pr",
            content=json.dumps({"pr_markdown": oversized}),
            headers={"Content-Type": "application/json"},
        )
        assert big_resp.status_code == 413


def test_rate_limiting_auth_login_burst(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch, rate_limit_enabled=True)

    with TestClient(app) as client:
        statuses: list[int] = []
        retry_after: str | None = None
        for _ in range(20):
            r = client.post(
                "/api/v1/auth/login",
                json={"email": "burst@example.com", "password": "BadPassword123"},
            )
            statuses.append(r.status_code)
            if r.status_code == 429:
                retry_after = r.headers.get("retry-after")
                break

        assert 429 in statuses
        assert retry_after is not None and int(retry_after) >= 1


def test_csrf_enforced_on_cookie_optional_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch)
    verify_body = _sample_verify_payload("csrf-opt/repo")
    risk_body = {**verify_body, "use_mock": True}
    cegis_body = {**verify_body, "max_rounds": 1, "use_mock_llm": True}

    with TestClient(app) as client, TestClient(app) as guest:
        reg = _register_user(client, "csrfopt@example.com")
        csrf = reg["csrf_token"]

        # Cookie-authenticated POST without X-CSRF-Token -> 403 on all 4 optional-auth routes
        assert client.post("/api/v1/verify", json=verify_body).status_code == 403
        assert client.post("/api/v1/risk-overview", json=risk_body).status_code == 403
        assert client.post("/api/v1/cegis", json=cegis_body).status_code == 403
        assert client.post("/api/v1/cegis/stream", json=cegis_body).status_code == 403

        # With valid X-CSRF-Token -> 200
        hdr = {"X-CSRF-Token": csrf}
        assert client.post("/api/v1/verify", json=verify_body, headers=hdr).status_code == 200
        assert client.post("/api/v1/risk-overview", json=risk_body, headers=hdr).status_code == 200
        assert client.post("/api/v1/cegis", json=cegis_body, headers=hdr).status_code == 200
        with client.stream("POST", "/api/v1/cegis/stream", json=cegis_body, headers=hdr) as resp:
            assert resp.status_code == 200

        # Unauthenticated Demo Sandbox guest still allowed without CSRF header
        assert guest.post("/api/v1/verify", json=verify_body).status_code == 200


def test_api_key_scopes_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch)
    verify_body = _sample_verify_payload("scope/repo")
    risk_body = {**verify_body, "use_mock": True}

    with TestClient(app) as admin_c, TestClient(app) as api_c:
        reg = _register_user(admin_c, "scopes@example.com")
        csrf = reg["csrf_token"]

        default_key = admin_c.post(
            "/api/v1/account/api-keys",
            json={"name": "default"},
            headers={"X-CSRF-Token": csrf},
        ).json()["api_key"]
        readonly_key = admin_c.post(
            "/api/v1/account/api-keys",
            json={"name": "readonly", "scopes": ["read"]},
            headers={"X-CSRF-Token": csrf},
        ).json()["api_key"]
        admin_key = admin_c.post(
            "/api/v1/account/api-keys",
            json={"name": "admin-key", "scopes": ["admin", "read"]},
            headers={"X-CSRF-Token": csrf},
        ).json()["api_key"]

        def_hdr = {"Authorization": f"Bearer {default_key}"}
        ro_hdr = {"Authorization": f"Bearer {readonly_key}"}
        adm_hdr = {"Authorization": f"Bearer {admin_key}"}

        # Default key can verify & read, but CANNOT mutate account/vault or access admin
        assert api_c.post("/api/v1/verify", json=verify_body, headers=def_hdr).status_code == 200
        assert api_c.get("/api/v1/runs", headers=def_hdr).status_code == 200
        assert api_c.patch("/api/v1/account/profile", json={"display_name": "Nope"}, headers=def_hdr).status_code == 403
        assert api_c.post("/api/v1/account/api-keys", json={"name": "sub"}, headers=def_hdr).status_code == 403
        assert api_c.delete("/api/v1/github/disconnect", headers=def_hdr).status_code == 403
        assert api_c.get("/api/v1/admin/overview", headers=def_hdr).status_code == 403

        # Least-privilege ['read'] key can list runs, blocked from verify/cegis/risk/github
        assert api_c.get("/api/v1/runs", headers=ro_hdr).status_code == 200
        assert api_c.post("/api/v1/verify", json=verify_body, headers=ro_hdr).status_code == 403
        assert api_c.post("/api/v1/risk-overview", json=risk_body, headers=ro_hdr).status_code == 403
        assert api_c.post("/api/v1/cegis", json={**verify_body, "use_mock_llm": True}, headers=ro_hdr).status_code == 403
        assert api_c.get("/api/v1/github/repos", headers=ro_hdr).status_code == 403
        assert api_c.post("/api/v1/github/fetch-repo", json={"repo": "octocat/hello"}, headers=ro_hdr).status_code == 403

        # Explicit ['admin'] scope unlocks admin route for admin user
        assert api_c.get("/api/v1/admin/overview", headers=adm_hdr).status_code == 200


def test_chunked_request_body_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch)

    def _chunk_stream():
        chunk = b"a" * (1024 * 1024)
        for _ in range(6):  # 6 MiB with no Content-Length
            yield chunk

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/parse-pr",
            content=_chunk_stream(),
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 413


def test_github_ref_path_injection_defense() -> None:
    for bad in (
        "",
        "   ",
        "/main",
        "../secret",
        "feature/../admin",
        "branch with space",
        "bad\nref",
        "bad\x00ref",
        "ref?recursive=0",
        "ref#frag",
        "ref%2fmain",
        "a" * 256,
    ):
        with pytest.raises(ValueError):
            validate_github_ref(bad)

    assert validate_github_ref("feature/auth-v2") == "feature/auth-v2"

    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.raw_path.decode("ascii"))
        if request.url.path == "/repos/octocat/hello":
            return httpx.Response(200, json={"default_branch": "main"})
        if request.url.path.startswith("/repos/octocat/hello/git/trees/"):
            return httpx.Response(200, json={"tree": [], "truncated": False})
        return httpx.Response(404)

    client = GitHubClient(transport=httpx.MockTransport(handler))
    with pytest.raises(GitHubAPIError) as exc_info:
        client.fetch_repo_bundle("octocat", "hello", ref="../evil")
    assert exc_info.value.status_code == 400
    assert seen_paths == []

    res = client.fetch_repo_bundle("octocat", "hello", ref="feature/auth-v2")
    assert res["stats"]["ref"] == "feature/auth-v2"
    assert any("feature%2Fauth-v2" in p for p in seen_paths)


def test_invalid_bearer_rejected_on_optional_auth_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch)
    bad_hdr = {"Authorization": "Bearer vs_live_totally_invalid_token"}

    with TestClient(app) as client:
        _register_user(client, "bearer@example.com")
        # Even with a valid session cookie present, invalid Bearer MUST fail closed with 401
        assert client.get("/api/v1/auth/me", headers=bad_hdr).status_code == 401
        assert client.get("/api/v1/runs", headers=bad_hdr).status_code == 401
        assert client.get("/api/v1/github/status", headers=bad_hdr).status_code == 401
        assert client.post("/api/v1/verify", json=_sample_verify_payload("x/y"), headers=bad_hdr).status_code == 401


def test_strict_org_scoping_and_audited_admin_run_inspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, db_path, _ = _make_app(tmp_path, monkeypatch)

    with TestClient(app) as admin_c, TestClient(app) as user_b_c:
        _register_user(admin_c, "admin@orga.com", org_name="Org A")
        reg_b = _register_user(user_b_c, "userb@orgb.com", org_name="Org B")

        rb = user_b_c.post(
            "/api/v1/verify",
            json=_sample_verify_payload("org-b/secret-repo"),
            headers={"X-CSRF-Token": reg_b["csrf_token"]},
        )
        assert rb.status_code == 200
        run_b = rb.json()["run_id"]

        # Admin in Org A CANNOT silently read Org B's run on user-facing endpoint
        assert admin_c.get(f"/api/v1/runs/{run_b}").status_code == 404

        # Non-admin reviewer gets 403 on admin run inspection endpoint
        assert user_b_c.get(f"/api/v1/admin/runs/{run_b}").status_code == 403

        # Admin CAN inspect via dedicated audited endpoint
        inspected = admin_c.get(f"/api/v1/admin/runs/{run_b}")
        assert inspected.status_code == 200
        assert inspected.json()["run_id"] == run_b

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        log = conn.execute(
            "SELECT action, status, resource_id FROM security_audit_logs "
            "WHERE action = 'admin.inspect_run' AND resource_id = ?",
            (run_b,),
        ).fetchone()
        assert log is not None
        assert log["status"] == "success"
    finally:
        conn.close()


def test_rate_limit_headers_on_rules_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch, rate_limit_enabled=True)

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        r_rules = client.get("/api/v1/rules")
        assert r_rules.status_code == 200
        assert r_rules.headers.get("x-ratelimit-limit") == "180"
        assert r_rules.headers.get("x-ratelimit-remaining") == "179"
        reset_1 = int(r_rules.headers["x-ratelimit-reset"])
        assert reset_1 > 0

        r_verify = client.post("/api/v1/verify", json=_sample_verify_payload("rl/repo"))
        assert r_verify.status_code == 200
        assert r_verify.headers.get("x-ratelimit-limit") == "180"
        assert r_verify.headers.get("x-ratelimit-remaining") == "178"
        reset_2 = int(r_verify.headers["x-ratelimit-reset"])
        assert reset_2 >= reset_1


def test_rate_limit_llm_bucket_429_and_audit_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERISPEC_RL_LLM", "2")
    app, db_path, _ = _make_app(tmp_path, monkeypatch, rate_limit_enabled=True)
    risk_body = {**_sample_verify_payload("rl-llm/repo"), "use_mock": True}

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        r1 = client.post("/api/v1/risk-overview", json=risk_body)
        r2 = client.post("/api/v1/risk-overview", json=risk_body)
        r3 = client.post("/api/v1/risk-overview", json=risk_body)

        assert r1.status_code == 200
        assert r1.headers.get("x-ratelimit-limit") == "2"
        assert r1.headers.get("x-ratelimit-remaining") == "1"

        assert r2.status_code == 200
        assert r2.headers.get("x-ratelimit-limit") == "2"
        assert r2.headers.get("x-ratelimit-remaining") == "0"

        assert r3.status_code == 429
        assert r3.json() == {"detail": "Rate limit exceeded. Please retry later."}
        assert r3.headers.get("x-ratelimit-limit") == "2"
        assert r3.headers.get("x-ratelimit-remaining") == "0"
        assert int(r3.headers["x-ratelimit-reset"]) > 0
        assert int(r3.headers["retry-after"]) >= 1
        assert r3.headers.get("x-content-type-options") == "nosniff"

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        log = conn.execute(
            "SELECT action, status, resource_id, ip_address FROM security_audit_logs "
            "WHERE action = 'security.rate_limit_exceeded' AND status = 'blocked' "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert log is not None
        assert log["resource_id"] == "llm:/api/v1/risk-overview"
        assert log["ip_address"] == "127.0.0.1"
    finally:
        conn.close()


def test_proxy_ip_extraction_and_spoof_resistance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Direct unit verification of extract_client_ip rules
    assert (
        extract_client_ip("198.51.100.7", "203.0.113.9", "192.0.2.5", trust_proxy=False)
        == "198.51.100.7"
    )
    assert (
        extract_client_ip("198.51.100.7", "203.0.113.9", "192.0.2.5", trust_proxy=True)
        == "198.51.100.7"
    )
    assert (
        extract_client_ip(
            "127.0.0.1",
            "203.0.113.9",
            "192.0.2.5",
            trust_proxy=True,
            proxy_mode="cloudflare",
        )
        == "203.0.113.9"
    )
    assert (
        extract_client_ip(
            "127.0.0.1",
            "203.0.113.9",
            "192.0.2.5",
            trust_proxy=True,
            proxy_mode="reverse_proxy",
        )
        == "192.0.2.5"
    )
    assert (
        extract_client_ip("::1", "not-an-ip", "bad, 192.0.2.5, 198.51.100.2", trust_proxy=True)
        == "198.51.100.2"
    )
    assert (
        extract_client_ip(
            "10.0.0.12", None, "198.51.100.42", trust_proxy=True
        )
        == "198.51.100.42"
    )
    assert (
        extract_client_ip(
            "203.0.113.200",
            "198.51.100.55",
            None,
            trust_proxy=True,
            trusted_proxies={"203.0.113.200"},
            proxy_mode="cloudflare",
        )
        == "198.51.100.55"
    )

    monkeypatch.setenv("VERISPEC_RL_AUTH", "2")

    # 1. VERISPEC_TRUST_PROXY=false: spoofed headers are ignored, throttled by peer IP
    monkeypatch.setenv("VERISPEC_TRUST_PROXY", "false")
    app_untrusted, _, _ = _make_app(tmp_path / "untrusted", monkeypatch, rate_limit_enabled=True)
    with TestClient(app_untrusted, client=("127.0.0.1", 50000)) as client:
        r1 = client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "BadPassword123"},
            headers={"CF-Connecting-IP": "203.0.113.1", "X-Forwarded-For": "203.0.113.1"},
        )
        r2 = client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "BadPassword123"},
            headers={"CF-Connecting-IP": "203.0.113.2", "X-Forwarded-For": "203.0.113.2"},
        )
        r3 = client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "BadPassword123"},
            headers={"CF-Connecting-IP": "203.0.113.3", "X-Forwarded-For": "203.0.113.3"},
        )
        assert r1.status_code == 401
        assert r2.status_code == 401
        assert r3.status_code == 429

    # 2. VERISPEC_TRUST_PROXY=true + cloudflare mode from loopback peer: honored per forwarded IP
    monkeypatch.setenv("VERISPEC_TRUST_PROXY", "true")
    monkeypatch.setenv("VERISPEC_PROXY_MODE", "cloudflare")
    app_trusted, _, _ = _make_app(tmp_path / "trusted", monkeypatch, rate_limit_enabled=True)
    with TestClient(app_trusted, client=("127.0.0.1", 50000)) as client:
        t1 = client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "BadPassword123"},
            headers={"CF-Connecting-IP": "203.0.113.10"},
        )
        t2 = client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "BadPassword123"},
            headers={"CF-Connecting-IP": "203.0.113.10"},
        )
        # Different forwarded IP still allowed
        t_other = client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "BadPassword123"},
            headers={"X-Forwarded-For": "203.0.113.20, 10.0.0.1"},
        )
        # Same forwarded IP 203.0.113.10 now throttled
        t3 = client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "BadPassword123"},
            headers={"CF-Connecting-IP": "203.0.113.10"},
        )
        assert t1.status_code == 401
        assert t2.status_code == 401
        assert t_other.status_code == 401
        assert t3.status_code == 429


def test_security_posture_exposes_rate_limit_buckets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERISPEC_TRUST_PROXY", "false")
    app, _, _ = _make_app(tmp_path, monkeypatch, rate_limit_enabled=True)

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        _register_user(client, "posture@example.com")
        resp = client.get("/api/v1/admin/security-posture")
        assert resp.status_code == 200
        body = resp.json()
        assert body["trust_proxy"] is False
        assert body["rate_limit_enabled"] is True
        buckets = body["rate_limit_buckets"]
        assert set(buckets.keys()) == {"auth", "llm", "github", "scan", "admin_ops", "api"}
        assert buckets["auth"]["max_requests"] == 15
        assert buckets["llm"]["max_requests"] == 20
        assert buckets["github"]["max_requests"] == 30
        assert buckets["scan"]["max_requests"] == 20
        assert buckets["admin_ops"]["max_requests"] == 10
        assert buckets["api"]["max_requests"] == 180


def test_yaml_alias_bomb_and_size_cap_rejected() -> None:
    from verispec.ground_truth.openapi_extractor import extract_openapi_facts

    alias_bomb = (
        "openapi: 3.0.0\n"
        "info:\n"
        "  title: &a lol\n"
        "  version: *a\n"
    )
    facts = extract_openapi_facts(alias_bomb)
    assert len(facts) == 1
    assert facts[0].kind == "openapi_parse_error"
    assert "aliases" in facts[0].attributes["error"].lower()

    oversized_yaml = "openapi: 3.0.0\n" + ("# " + "a" * 100 + "\n") * 6000
    assert len(oversized_yaml) > 512 * 1024
    size_facts = extract_openapi_facts(oversized_yaml)
    assert len(size_facts) == 1
    assert size_facts[0].kind == "openapi_parse_error"
    assert "size" in size_facts[0].attributes["error"].lower()


def test_api_key_scope_escalation_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch)

    with TestClient(app) as admin_c, TestClient(app) as rev_c:
        admin_reg = _register_user(admin_c, "scopeadmin@example.com")
        rev_reg = _register_user(rev_c, "scoperev@example.com")
        admin_csrf = {"X-CSRF-Token": admin_reg["csrf_token"]}
        rev_csrf = {"X-CSRF-Token": rev_reg["csrf_token"]}

        # Invalid scope rejected
        assert (
            admin_c.post(
                "/api/v1/account/api-keys",
                json={"name": "bad", "scopes": ["read", "*"]},
                headers=admin_csrf,
            ).status_code
            == 400
        )
        # Empty scopes rejected
        assert (
            admin_c.post(
                "/api/v1/account/api-keys",
                json={"name": "empty", "scopes": []},
                headers=admin_csrf,
            ).status_code
            == 400
        )
        # Non-admin reviewer cannot request 'admin' scope
        assert (
            rev_c.post(
                "/api/v1/account/api-keys",
                json={"name": "esc", "scopes": ["read", "admin"]},
                headers=rev_csrf,
            ).status_code
            == 403
        )
        # Admin can create admin-scoped key via interactive session,
        # but that key CANNOT mint another key (session-only enforcement)
        created = admin_c.post(
            "/api/v1/account/api-keys",
            json={"name": "adm", "scopes": ["account", "admin"]},
            headers=admin_csrf,
        )
        assert created.status_code == 200
        raw_adm_key = created.json()["api_key"]

        with TestClient(app) as api_c:
            mint_via_key = api_c.post(
                "/api/v1/account/api-keys",
                json={"name": "child", "scopes": ["read"]},
                headers={"Authorization": f"Bearer {raw_adm_key}"},
            )
            assert mint_via_key.status_code == 403


def test_registration_disabled_and_first_admin_takeover_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. VERISPEC_ALLOW_REGISTRATION=false -> 403
    monkeypatch.setenv("VERISPEC_ALLOW_REGISTRATION", "false")
    app_closed, _, _ = _make_app(tmp_path / "closed", monkeypatch)
    with TestClient(app_closed) as client:
        r = client.post(
            "/api/v1/auth/register",
            json={"email": "new@example.com", "password": _STRONG_PW, "display_name": "New"},
        )
        assert r.status_code == 403

    # 2. VERISPEC_BOOTSTRAP_FIRST_ADMIN=false -> first user registers as 'reviewer'
    monkeypatch.setenv("VERISPEC_ALLOW_REGISTRATION", "true")
    monkeypatch.setenv("VERISPEC_BOOTSTRAP_FIRST_ADMIN", "false")
    app_no_boot, _, _ = _make_app(tmp_path / "noboot", monkeypatch)
    with TestClient(app_no_boot) as client:
        first = _register_user(client, "first@example.com")
        assert first["user"]["role"] == "reviewer"


def test_anonymous_sandbox_does_not_persist_source_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch)

    with TestClient(app) as guest:
        v_resp = guest.post("/api/v1/verify", json=_sample_verify_payload("anon/secret"))
        assert v_resp.status_code == 200
        v_id = v_resp.json()["run_id"]
        v_detail = guest.get(f"/api/v1/runs/{v_id}").json()
        assert "bundle" not in v_detail["payload"]
        assert "original_claims" not in v_detail["payload"]

        c_resp = guest.post(
            "/api/v1/cegis",
            json={**_sample_verify_payload("anon/cegis"), "use_mock_llm": True},
        )
        assert c_resp.status_code == 200
        c_id = c_resp.json()["run_id"]
        c_detail = guest.get(f"/api/v1/runs/{c_id}").json()
        assert "bundle" not in c_detail["payload"]
        assert "original_claims" not in c_detail["payload"]


def test_logout_csrf_and_admin_demotion_revokes_keys_and_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(tmp_path, monkeypatch)

    with TestClient(app) as admin1, TestClient(app) as admin2, TestClient(app) as anon:
        a1 = _register_user(admin1, "admin1@example.com")
        a2 = _register_user(admin2, "admin2@example.com")
        # Promote admin2 to admin so we can test demotion without hitting last-admin guard
        prom = admin1.patch(
            f"/api/v1/admin/users/{a2['user']['user_id']}",
            json={"role": "admin"},
            headers={"X-CSRF-Token": a1["csrf_token"]},
        )
        assert prom.status_code == 200

        # Mint an API key for admin2
        k2 = admin2.post(
            "/api/v1/account/api-keys",
            json={"name": "a2-key", "scopes": ["read", "admin"]},
            headers={"X-CSRF-Token": a2["csrf_token"]},
        )
        assert k2.status_code == 200
        raw_k2 = k2.json()["api_key"]

        # Logout without CSRF -> 403
        assert admin2.post("/api/v1/auth/logout").status_code == 403

        # Demote admin2 -> reviewer: BOTH session AND API key must be revoked immediately!
        demote = admin1.patch(
            f"/api/v1/admin/users/{a2['user']['user_id']}",
            json={"role": "reviewer"},
            headers={"X-CSRF-Token": a1["csrf_token"]},
        )
        assert demote.status_code == 200
        assert admin2.get("/api/v1/account/sessions").status_code == 401
        assert (
            anon.get(
                "/api/v1/account/sessions",
                headers={"Authorization": f"Bearer {raw_k2}"},
            ).status_code
            == 401
        )

        # Logout with valid CSRF -> 200 and session revoked
        lo = admin1.post(
            "/api/v1/auth/logout",
            headers={"X-CSRF-Token": a1["csrf_token"]},
        )
        assert lo.status_code == 200
        assert admin1.get("/api/v1/account/sessions").status_code == 401


def test_rate_limiter_ipv6_bucketing_cap_and_cors_on_429(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from verispec.api.security import RateLimiter

    rl = RateLimiter(limits={"api": (2, 60.0)}, max_buckets=3, prune_interval_s=5.0)
    # IPv6 addresses in same /64 share one bucket
    assert rl.check_decision("api", "ip:2001:db8:abcd:0012::1").allowed is True
    assert rl.check_decision("api", "ip:2001:db8:abcd:0012::2").allowed is True
    assert rl.check_decision("api", "ip:2001:db8:abcd:0012::3").allowed is False

    # Bucket cap evicts oldest without unbounded growth
    for i in range(10):
        rl.check_decision("api", f"ip:198.51.100.{i}")
    assert len(rl._buckets) <= 3

    # Outermost CORS headers present even on 429
    monkeypatch.setenv("VERISPEC_RL_LLM", "1")
    app, _, _ = _make_app(tmp_path, monkeypatch, rate_limit_enabled=True)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        origin = "http://localhost:5173"
        risk_body = {**_sample_verify_payload("cors429/repo"), "use_mock": True}
        assert client.post("/api/v1/risk-overview", json=risk_body, headers={"Origin": origin}).status_code == 200
        r429 = client.post("/api/v1/risk-overview", json=risk_body, headers={"Origin": origin})
        assert r429.status_code == 429
        assert r429.headers.get("access-control-allow-origin") == origin


def test_vault_production_key_strength_and_scrypt_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERISPEC_ENV", "production")
    with pytest.raises(ValueError, match="32 bytes"):
        SecretVault(tmp_path / "prod.db", key_env="weak-short-key")
    with pytest.raises(ValueError, match="VERISPEC_VAULT_KEY"):
        SecretVault(tmp_path / "prod.db", key_env="")

    # Valid 64-char hex key succeeds
    vault = SecretVault(tmp_path / "prod.db", key_env="a" * 64)
    assert vault.key_source == "env"

    # Excessive scrypt parameters rejected safely
    assert verify_password("pw", f"scrypt${2**21}$8$1$YWJjZA==$YWJjZA==") is False
    assert verify_password("pw", "scrypt$16384$32$1$YWJjZA==$YWJjZA==") is False


def test_scan_repo_disabled_in_prod_and_unload_admin_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERISPEC_ALLOWED_SCAN_ROOTS", "")
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    monkeypatch.delenv("VERISPEC_ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("VERISPEC_ADMIN_PASSWORD", raising=False)
    app = create_app(
        db_path=tmp_path / "scan_disabled.db",
        results_dir=tmp_path / "results",
        rate_limit_enabled=False,
    )
    assert app.state.allowed_scan_roots == []

    with TestClient(app) as anon, TestClient(app) as rev_c:
        assert anon.post("/api/v1/runtime/unload").status_code == 401
        assert anon.post("/api/v1/scan-repo", json={"repo_path": str(tmp_path)}).status_code == 401

        admin_reg = _register_user(anon, "opadmin@example.com")
        rev_reg = _register_user(rev_c, "oprev@example.com")
        assert rev_c.post("/api/v1/runtime/unload", headers={"X-CSRF-Token": rev_reg["csrf_token"]}).status_code == 403
        assert rev_c.post("/api/v1/scan-repo", json={"repo_path": str(tmp_path)}, headers={"X-CSRF-Token": rev_reg["csrf_token"]}).status_code == 403
        # Admin with empty scan roots gets 403 disabled
        assert anon.post("/api/v1/scan-repo", json={"repo_path": str(tmp_path)}, headers={"X-CSRF-Token": admin_reg["csrf_token"]}).status_code == 403


def test_sanitize_error_detail_strips_internal_urls() -> None:
    from verispec.api.app import _sanitize_error_detail

    assert _sanitize_error_detail(RuntimeError("connect http://127.0.0.1:11434 failed"), "generic") == "generic"
    assert _sanitize_error_detail(RuntimeError("ollama: connection refused"), "generic") == "generic"
    assert _sanitize_error_detail(RuntimeError("localhost unreachable"), "generic") == "generic"
    assert _sanitize_error_detail(RuntimeError("safe validation message"), "generic") == "safe validation message"
