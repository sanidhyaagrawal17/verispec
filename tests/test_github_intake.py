"""End-to-end GitHub intake, SSRF guard, repo dropdown, and private PR fetch tests."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from verispec.api.app import create_app
from verispec.api.security import parse_github_repo_input

_TEST_PAT = "ghp_mockPrivatePat9876543210abcdef"

_SAMPLE_PY = (
    "from fastapi import FastAPI\n"
    "app = FastAPI()\n"
    "@app.post('/api/v1/payments', status_code=201)\n"
    "def create_payment(amount: float) -> dict:\n"
    "    return {'amount': amount}\n"
)

_SAMPLE_OPENAPI = (
    "openapi: 3.1.0\n"
    "info:\n"
    "  title: Payments API\n"
    "  version: '1.0.0'\n"
    "paths:\n"
    "  /api/v1/payments:\n"
    "    post:\n"
    "      responses:\n"
    "        '201':\n"
    "          description: Created\n"
)

_SAMPLE_SQL = (
    "CREATE TABLE payments (\n"
    "    id UUID PRIMARY KEY,\n"
    "    amount NUMERIC(10, 2) NOT NULL\n"
    ");\n"
)

_SAMPLE_PR_BODY = (
    "## Summary\n"
    "- Adds POST /api/v1/payments returning HTTP 201\n"
    "- Adds table payments\n"
    "- 12 tests passed with 95.0% coverage\n"
)


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _build_mock_github_transport(pat: str = _TEST_PAT) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        auth = request.headers.get("authorization", "")
        is_authed = auth == f"Bearer {pat}"

        if path == "/user":
            if not is_authed:
                return httpx.Response(401, json={"message": "Bad credentials"})
            return httpx.Response(
                200,
                json={
                    "login": "acme-dev",
                    "name": "Acme Developer",
                    "avatar_url": "https://avatars.githubusercontent.com/u/42?v=4",
                },
                headers={"X-OAuth-Scopes": "repo, read:user"},
            )

        if path == "/user/repos":
            if not is_authed:
                return httpx.Response(401, json={"message": "Requires authentication"})
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 1,
                        "full_name": "acme/public-docs",
                        "owner": {"login": "acme"},
                        "name": "public-docs",
                        "private": False,
                        "default_branch": "main",
                        "description": "Public documentation site",
                        "language": "Python",
                        "updated_at": "2026-12-20T00:00:00Z",
                    },
                    {
                        "id": 2,
                        "full_name": "acme/private-api",
                        "owner": {"login": "acme"},
                        "name": "private-api",
                        "private": True,
                        "default_branch": "main",
                        "description": "Internal payments service",
                        "language": "Python",
                        "updated_at": "2026-12-24T00:00:00Z",
                    },
                ],
            )

        # Branches & PRs
        if path == "/repos/acme/private-api/branches":
            if not is_authed:
                return httpx.Response(404, json={"message": "Not Found"})
            return httpx.Response(
                200,
                json=[
                    {"name": "main", "commit": {"sha": "abc123def4567890"}, "protected": True},
                    {"name": "feat/payments", "commit": {"sha": "def456abc1237890"}, "protected": False},
                ],
            )

        if path == "/repos/acme/private-api/pulls":
            if not is_authed:
                return httpx.Response(404, json={"message": "Not Found"})
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 42,
                        "title": "Add payments endpoint",
                        "head": {"ref": "feat/payments", "sha": "headsha424242"},
                        "body": _SAMPLE_PR_BODY,
                        "updated_at": "2026-12-24T12:00:00Z",
                    }
                ],
            )

        # Repo metadata (private vs public)
        if path == "/repos/acme/private-api":
            if not is_authed:
                return httpx.Response(404, json={"message": "Not Found"})
            return httpx.Response(200, json={"full_name": "acme/private-api", "default_branch": "main", "private": True})

        if path == "/repos/acme/payments":
            return httpx.Response(200, json={"full_name": "acme/payments", "default_branch": "main", "private": False})

        # Single PR metadata
        if path == "/repos/acme/private-api/pulls/42":
            if not is_authed:
                return httpx.Response(404, json={"message": "Not Found"})
            return httpx.Response(
                200,
                json={
                    "number": 42,
                    "title": "Add payments endpoint",
                    "body": _SAMPLE_PR_BODY,
                    "head": {"ref": "feat/payments", "sha": "headsha424242"},
                    "base": {"ref": "main"},
                    "state": "open",
                    "html_url": "https://github.com/acme/private-api/pull/42",
                },
            )

        # Git trees
        if path in {
            "/repos/acme/private-api/git/trees/headsha424242",
            "/repos/acme/payments/git/trees/main",
        }:
            return httpx.Response(
                200,
                json={
                    "truncated": False,
                    "tree": [
                        {"path": "app/routes.py", "type": "blob", "size": len(_SAMPLE_PY)},
                        {"path": "openapi.yaml", "type": "blob", "size": len(_SAMPLE_OPENAPI)},
                        {"path": "db/schema.sql", "type": "blob", "size": len(_SAMPLE_SQL)},
                    ],
                },
            )

        # File contents
        contents_map = {
            "app/routes.py": _SAMPLE_PY,
            "openapi.yaml": _SAMPLE_OPENAPI,
            "db/schema.sql": _SAMPLE_SQL,
        }
        for repo_prefix in ("/repos/acme/private-api/contents/", "/repos/acme/payments/contents/"):
            if path.startswith(repo_prefix):
                rel = path[len(repo_prefix) :]
                if repo_prefix.startswith("/repos/acme/private-api/") and not is_authed:
                    return httpx.Response(404, json={"message": "Not Found"})
                if rel in contents_map:
                    text = contents_map[rel]
                    return httpx.Response(
                        200,
                        json={
                            "size": len(text.encode("utf-8")),
                            "encoding": "base64",
                            "content": _b64(text),
                        },
                    )

        return httpx.Response(404, json={"message": f"Unmocked path: {path}"})

    return httpx.MockTransport(handler)


def _make_gh_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    monkeypatch.delenv("VERISPEC_ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("VERISPEC_ADMIN_PASSWORD", raising=False)
    return create_app(
        db_path=tmp_path / "gh_test.db",
        results_dir=tmp_path / "results",
        github_transport=_build_mock_github_transport(),
        rate_limit_enabled=False,
    )


@pytest.mark.parametrize(
    "bad_input",
    [
        "http://127.0.0.1/a/b",
        "https://169.254.169.254/latest/meta-data",
        "https://evil.com/org/repo",
        "https://user:pass@github.com/org/repo",
        "../../etc/passwd",
        "https://github.com:8443/acme/payments",
        "https://github.com/acme/payments?token=abc",
    ],
)
def test_ssrf_url_validator_rejects_unsafe_inputs(bad_input: str) -> None:
    with pytest.raises(ValueError):
        parse_github_repo_input(bad_input)


@pytest.mark.parametrize(
    ("valid_input", "expected"),
    [
        ("https://github.com/acme/payments", ("acme", "payments")),
        ("acme/payments", ("acme", "payments")),
        ("https://github.com/acme/payments/pull/42", ("acme", "payments")),
    ],
)
def test_ssrf_url_validator_accepts_safe_github_inputs(
    valid_input: str, expected: tuple[str, str]
) -> None:
    assert parse_github_repo_input(valid_input) == expected


def test_connected_user_repo_dropdown_and_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _make_gh_app(tmp_path, monkeypatch)

    with TestClient(app) as client:
        # Unauthenticated -> 401
        assert client.get("/api/v1/github/repos").status_code == 401

        reg = client.post(
            "/api/v1/auth/register",
            json={"email": "dev@acme.com", "password": "StrongPassword1!", "display_name": "Dev"},
        )
        assert reg.status_code == 200
        csrf = reg.json()["csrf_token"]

        conn = client.post(
            "/api/v1/github/connect/pat",
            json={"token": _TEST_PAT},
            headers={"X-CSRF-Token": csrf},
        )
        assert conn.status_code == 200
        assert _TEST_PAT not in json.dumps(conn.json())

        repos_resp = client.get("/api/v1/github/repos")
        assert repos_resp.status_code == 200
        body = repos_resp.json()
        assert body["count"] == 2
        by_name = {r["full_name"]: r for r in body["repos"]}
        assert by_name["acme/public-docs"]["private"] is False
        assert by_name["acme/private-api"]["private"] is True
        assert by_name["acme/private-api"]["default_branch"] == "main"

        filtered = client.get("/api/v1/github/repos", params={"search": "private"})
        assert filtered.status_code == 200
        assert filtered.json()["count"] == 1
        assert filtered.json()["repos"][0]["full_name"] == "acme/private-api"


def test_refs_private_pr_fetch_and_parse_claims_without_leaking_pat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _make_gh_app(tmp_path, monkeypatch)

    with TestClient(app) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={"email": "lead@acme.com", "password": "StrongPassword1!", "display_name": "Lead"},
        )
        csrf = reg.json()["csrf_token"]

        conn = client.post(
            "/api/v1/github/connect/pat",
            json={"token": _TEST_PAT},
            headers={"X-CSRF-Token": csrf},
        )
        assert conn.status_code == 200

        refs_resp = client.get("/api/v1/github/repos/acme/private-api/refs")
        assert refs_resp.status_code == 200
        refs_body = refs_resp.json()
        branch_names = {b["name"] for b in refs_body["branches"]}
        assert {"main", "feat/payments"} == branch_names
        assert refs_body["pull_requests"][0]["number"] == 42
        assert _TEST_PAT not in json.dumps(refs_body)

        fetch_resp = client.post(
            "/api/v1/github/fetch-repo",
            json={"repo": "acme/private-api", "pr_number": 42},
            headers={"X-CSRF-Token": csrf},
        )
        assert fetch_resp.status_code == 200
        fetch_body = fetch_resp.json()
        assert _TEST_PAT not in json.dumps(fetch_body)

        bundle = fetch_body["bundle"]
        assert "app/routes.py" in bundle["python_files"]
        assert "openapi: 3.1.0" in bundle["openapi_yaml"]
        assert "CREATE TABLE payments" in bundle["sql_ddl"]
        assert fetch_body["stats"]["pr_number"] == 42
        assert fetch_body["pr_meta"]["number"] == 42

        # Parse PR markdown into structured Claim objects
        pr_parse = client.post(
            "/api/v1/parse-pr",
            json={
                "pr_markdown": fetch_body["pr_meta"]["body"],
                "repo_id": bundle["repo_id"],
            },
        )
        assert pr_parse.status_code == 200
        claims = pr_parse.json()["claims"]
        claim_types = {c["claim_type"] for c in claims}
        assert "ENDPOINT" in claim_types
        assert "RESPONSE_STATUS" in claim_types
        assert "DB_SCHEMA" in claim_types
        assert "TEST_METRIC" in claim_types

        # Error response with invalid PAT also never leaks token
        bad_pat = "ghp_badLeakedTokenCheck999999999"
        err_resp = client.post(
            "/api/v1/github/connect/pat",
            json={"token": bad_pat},
            headers={"X-CSRF-Token": csrf},
        )
        assert err_resp.status_code == 401
        assert bad_pat not in err_resp.text


def test_public_repo_fetch_in_demo_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _make_gh_app(tmp_path, monkeypatch)

    with TestClient(app) as guest:
        resp = guest.post(
            "/api/v1/github/fetch-repo",
            json={"repo": "https://github.com/acme/payments"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["bundle"]["repo_id"] == "acme/payments"
        assert "app/routes.py" in data["bundle"]["python_files"]
        assert data["stats"]["has_openapi"] is True
        assert data["stats"]["has_sql"] is True

        # SSRF rejection via API endpoint
        ssrf_resp = guest.post(
            "/api/v1/github/fetch-repo",
            json={"repo": "https://169.254.169.254/latest/meta-data"},
        )
        assert ssrf_resp.status_code == 400


def test_github_client_segment_encoding_and_avatar_validation() -> None:
    from verispec.api.github_client import GitHubClient

    seen_raw_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_raw_paths.append(request.url.raw_path.decode("ascii"))
        if request.url.path == "/user":
            return httpx.Response(
                200,
                json={
                    "login": "octo",
                    "name": "Octo",
                    "avatar_url": "https://evil.example/tracker.png",
                },
                headers={"X-OAuth-Scopes": "read:user"},
            )
        return httpx.Response(
            200,
            json={"size": 2, "encoding": "base64", "content": _b64("ok")},
        )

    client = GitHubClient(transport=httpx.MockTransport(handler))
    info = client.verify_token("ghp_test")
    assert info["avatar_url"] is None

    # Unsafe paths rejected before any HTTP request
    assert client._fetch_file_content("acme", "repo", "/etc/passwd", "main") is None
    assert client._fetch_file_content("acme", "repo", "a\\b.py", "main") is None
    assert client._fetch_file_content("acme", "repo", "a\nb.py", "main") is None
    assert seen_raw_paths == ["/user"]

    # Special chars in path segments are percent-encoded
    res = client._fetch_file_content("acme", "repo", "dir/my file#1.py", "main")
    assert res == "ok"
    assert any("my%20file%231.py" in p for p in seen_raw_paths)
