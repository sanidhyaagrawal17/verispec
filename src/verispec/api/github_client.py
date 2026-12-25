"""SSRF-safe GitHub REST API client for VeriSpec."""

from __future__ import annotations

import base64
import re
import time
from typing import Any
from urllib.parse import quote

import httpx

from verispec.api.security import validate_github_ref
from verispec.schemas import ArtifactBundle

_API_BASE = "https://api.github.com"
_OAUTH_TOKEN_URL = "https://github.com/login/oauth/access_token"
_ACCEPT_HEADER = "application/vnd.github+json"
_API_VERSION = "2022-11-28"
_USER_AGENT = "VeriSpec/1.0"

_MAX_FILE_BYTES = 200 * 1024
_MAX_TOTAL_BYTES = 3 * 1024 * 1024
_MAX_FETCH_WALL_SECONDS = 25.0
_AVATAR_URL_PREFIX = "https://avatars.githubusercontent.com/"
_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
    ".mypy_cache",
    ".pytest_cache",
}
_ROUTE_PRIORITY_KEYWORDS = (
    "@app.",
    "@router.",
    "FastAPI",
    "Flask",
    "APIRouter",
    "Blueprint",
)
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9])?$")


class GitHubAPIError(Exception):
    """Structured, secret-free error returned by the GitHub REST client."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _validate_owner_repo(owner: str, repo: str) -> tuple[str, str]:
    o = owner.strip()
    r = repo.strip()
    if not o or ".." in o or not _SAFE_IDENT_RE.match(o):
        raise GitHubAPIError(400, "Invalid GitHub owner identifier.")
    if not r or ".." in r or not _SAFE_IDENT_RE.match(r):
        raise GitHubAPIError(400, "Invalid GitHub repository identifier.")
    return o, r


def _headers(token: str | None = None) -> dict[str, str]:
    hdrs = {
        "Accept": _ACCEPT_HEADER,
        "X-GitHub-Api-Version": _API_VERSION,
        "User-Agent": _USER_AGENT,
    }
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    return hdrs


def _safe_error_message(resp: httpx.Response) -> str:
    if resp.status_code == 401:
        return "GitHub authentication failed. Check that your token is valid and not expired."
    if resp.status_code == 403:
        if resp.headers.get("X-RateLimit-Remaining") == "0":
            return "GitHub API rate limit exceeded. Connect a token or wait before retrying."
        return "GitHub access forbidden. Verify token permissions/scopes for this repository."
    if resp.status_code == 404:
        return "GitHub repository or reference not found (or requires authentication)."
    return f"GitHub API returned HTTP {resp.status_code}."


class GitHubClient:
    """Strict SSRF-safe client pinned to https://api.github.com with no redirects."""

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self._transport = transport
        self._timeout = timeout

    def _client(self) -> httpx.Client:
        return httpx.Client(
            timeout=self._timeout,
            follow_redirects=False,
            transport=self._transport,
        )

    def _get_json(
        self,
        path: str,
        *,
        token: str | None = None,
        params: dict[str, Any] | None = None,
        client: httpx.Client | None = None,
    ) -> tuple[Any, httpx.Headers]:
        if not path.startswith("/"):
            raise GitHubAPIError(400, "Invalid GitHub API path.")
        url = f"{_API_BASE}{path}"
        try:
            if client is not None:
                resp = client.get(url, headers=_headers(token), params=params)
            else:
                with self._client() as owned_client:
                    resp = owned_client.get(url, headers=_headers(token), params=params)
        except httpx.HTTPError as exc:
            raise GitHubAPIError(502, "Unable to reach GitHub API.") from exc

        if 300 <= resp.status_code < 400:
            raise GitHubAPIError(502, "Unexpected redirect from GitHub API.")
        if resp.status_code >= 400:
            raise GitHubAPIError(resp.status_code, _safe_error_message(resp))
        try:
            return resp.json(), resp.headers
        except ValueError as exc:
            raise GitHubAPIError(502, "GitHub API returned invalid JSON.") from exc

    def verify_token(self, token: str) -> dict[str, Any]:
        """Verify a GitHub token against GET /user and extract login + scopes."""
        data, headers = self._get_json("/user", token=token)
        if not isinstance(data, dict) or not data.get("login"):
            raise GitHubAPIError(401, "Invalid GitHub user response.")
        raw_scopes = headers.get("x-oauth-scopes", "")
        scopes = [s.strip() for s in raw_scopes.split(",") if s.strip()]
        raw_avatar = str(data.get("avatar_url") or "")
        safe_avatar = raw_avatar if raw_avatar.startswith(_AVATAR_URL_PREFIX) else None
        return {
            "login": str(data["login"]),
            "name": str(data.get("name") or data["login"]),
            "avatar_url": safe_avatar,
            "scopes": scopes,
        }

    def exchange_oauth_code(
        self,
        code: str,
        client_id: str,
        client_secret: str,
        redirect_uri: str,
    ) -> str:
        """Exchange a GitHub OAuth authorization code for an access token."""
        try:
            with self._client() as client:
                resp = client.post(
                    _OAUTH_TOKEN_URL,
                    headers={"Accept": "application/json", "User-Agent": _USER_AGENT},
                    data={
                        "client_id": client_id,
                        "client_secret": client_secret,
                        "code": code,
                        "redirect_uri": redirect_uri,
                    },
                )
        except httpx.HTTPError as exc:
            raise GitHubAPIError(502, "Unable to reach GitHub OAuth endpoint.") from exc

        if 300 <= resp.status_code < 400 or resp.status_code >= 400:
            raise GitHubAPIError(502, "GitHub OAuth token exchange failed.")
        try:
            payload = resp.json()
        except ValueError as exc:
            raise GitHubAPIError(502, "GitHub OAuth returned invalid JSON.") from exc

        access_token = payload.get("access_token") if isinstance(payload, dict) else None
        if not access_token:
            raise GitHubAPIError(400, "GitHub OAuth response did not include an access token.")
        return str(access_token)

    def list_user_repos(
        self,
        token: str,
        *,
        search: str = "",
        per_page: int = 100,
    ) -> list[dict[str, Any]]:
        """List repositories accessible to the authenticated GitHub user."""
        safe_per_page = max(1, min(int(per_page), 100))
        data, _ = self._get_json(
            "/user/repos",
            token=token,
            params={
                "affiliation": "owner,collaborator,organization_member",
                "sort": "updated",
                "per_page": safe_per_page,
            },
        )
        if not isinstance(data, list):
            return []
        needle = search.strip().lower()
        repos: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            full_name = str(item.get("full_name") or "")
            if needle and needle not in full_name.lower() and needle not in str(item.get("description") or "").lower():
                continue
            owner_obj = item.get("owner") if isinstance(item.get("owner"), dict) else {}
            repos.append(
                {
                    "id": item.get("id"),
                    "full_name": full_name,
                    "owner": str(owner_obj.get("login") or ""),
                    "name": str(item.get("name") or ""),
                    "private": bool(item.get("private", False)),
                    "default_branch": str(item.get("default_branch") or "main"),
                    "description": str(item.get("description") or ""),
                    "language": str(item.get("language") or ""),
                    "updated_at": str(item.get("updated_at") or ""),
                }
            )
        return repos

    def list_repo_refs(
        self,
        owner: str,
        repo: str,
        *,
        token: str | None = None,
    ) -> dict[str, Any]:
        """Fetch branches and open pull requests for a repository."""
        safe_owner, safe_repo = _validate_owner_repo(owner, repo)
        branches_data, _ = self._get_json(
            f"/repos/{safe_owner}/{safe_repo}/branches",
            token=token,
            params={"per_page": 50},
        )
        pulls_data, _ = self._get_json(
            f"/repos/{safe_owner}/{safe_repo}/pulls",
            token=token,
            params={"state": "open", "sort": "updated", "per_page": 30},
        )
        branches: list[dict[str, Any]] = []
        if isinstance(branches_data, list):
            for b in branches_data:
                if isinstance(b, dict) and b.get("name"):
                    commit = b.get("commit") if isinstance(b.get("commit"), dict) else {}
                    branches.append(
                        {
                            "name": str(b["name"]),
                            "sha": str(commit.get("sha") or "")[:12],
                            "protected": bool(b.get("protected", False)),
                        }
                    )
        pull_requests: list[dict[str, Any]] = []
        if isinstance(pulls_data, list):
            for pr in pulls_data:
                if isinstance(pr, dict) and pr.get("number") is not None:
                    head = pr.get("head") if isinstance(pr.get("head"), dict) else {}
                    pull_requests.append(
                        {
                            "number": int(pr["number"]),
                            "title": str(pr.get("title") or ""),
                            "head_ref": str(head.get("ref") or ""),
                            "head_sha": str(head.get("sha") or "")[:12],
                            "body": str(pr.get("body") or "")[:50000],
                            "updated_at": str(pr.get("updated_at") or ""),
                        }
                    )
        return {
            "owner": safe_owner,
            "repo": safe_repo,
            "branches": branches,
            "pull_requests": pull_requests,
        }

    def _fetch_file_content(
        self,
        owner: str,
        repo: str,
        path: str,
        ref: str,
        *,
        token: str | None = None,
        client: httpx.Client | None = None,
    ) -> str | None:
        if not path or path.startswith("/") or "\\" in path:
            return None
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
            return None
        parts = [part for part in path.split("/") if part]
        if not parts or any(part == ".." for part in parts):
            return None
        clean_path = "/".join(parts)
        encoded_path = "/".join(quote(part, safe="") for part in clean_path.split("/"))
        data, _ = self._get_json(
            f"/repos/{owner}/{repo}/contents/{encoded_path}",
            token=token,
            params={"ref": ref},
            client=client,
        )
        if not isinstance(data, dict):
            return None
        size = int(data.get("size") or 0)
        if size > _MAX_FILE_BYTES:
            return None
        encoding = str(data.get("encoding") or "")
        raw_content = str(data.get("content") or "")
        if encoding == "base64":
            try:
                decoded = base64.b64decode(raw_content)
            except (ValueError, TypeError):
                return None
            if len(decoded) > _MAX_FILE_BYTES:
                return None
            return decoded.decode("utf-8", errors="replace")
        return None

    def fetch_repo_bundle(
        self,
        owner: str,
        repo: str,
        *,
        ref: str | None = None,
        pr_number: int | None = None,
        token: str | None = None,
        max_python_files: int = 25,
    ) -> dict[str, Any]:
        """Fetch an ArtifactBundle from a GitHub repository branch or pull request."""
        safe_owner, safe_repo = _validate_owner_repo(owner, repo)
        safe_max_py = max(1, min(int(max_python_files), 30))
        deadline = time.monotonic() + _MAX_FETCH_WALL_SECONDS

        explicit_ref: str | None = None
        if ref is not None and ref.strip():
            try:
                explicit_ref = validate_github_ref(ref)
            except ValueError as exc:
                raise GitHubAPIError(400, str(exc)) from exc

        with self._client() as pooled_client:
            repo_info, _ = self._get_json(
                f"/repos/{safe_owner}/{safe_repo}",
                token=token,
                client=pooled_client,
            )
            if not isinstance(repo_info, dict):
                raise GitHubAPIError(502, "Unexpected repository metadata from GitHub.")
            default_branch = str(repo_info.get("default_branch") or "main")
            target_ref = explicit_ref if explicit_ref is not None else default_branch

            pr_meta: dict[str, Any] | None = None
            if pr_number is not None:
                pr_data, _ = self._get_json(
                    f"/repos/{safe_owner}/{safe_repo}/pulls/{int(pr_number)}",
                    token=token,
                    client=pooled_client,
                )
                if isinstance(pr_data, dict):
                    head = pr_data.get("head") if isinstance(pr_data.get("head"), dict) else {}
                    base = pr_data.get("base") if isinstance(pr_data.get("base"), dict) else {}
                    head_ref = str(head.get("ref") or "")
                    head_sha = str(head.get("sha") or "")
                    target_ref = head_sha or head_ref or target_ref
                    pr_meta = {
                        "number": int(pr_data.get("number") or pr_number),
                        "title": str(pr_data.get("title") or ""),
                        "body": str(pr_data.get("body") or "")[:50000],
                        "head_ref": head_ref,
                        "base_ref": str(base.get("ref") or ""),
                        "state": str(pr_data.get("state") or ""),
                        "html_url": str(pr_data.get("html_url") or ""),
                    }

            try:
                target_ref = validate_github_ref(target_ref)
            except ValueError as exc:
                raise GitHubAPIError(400, str(exc)) from exc

            quoted_ref = quote(target_ref, safe="")
            tree_data, _ = self._get_json(
                f"/repos/{safe_owner}/{safe_repo}/git/trees/{quoted_ref}",
                token=token,
                params={"recursive": "1"},
                client=pooled_client,
            )
            entries = tree_data.get("tree", []) if isinstance(tree_data, dict) else []
            if not isinstance(entries, list):
                entries = []

            py_candidates: list[tuple[int, str]] = []
            openapi_candidates: list[tuple[int, str]] = []
            sql_candidates: list[str] = []
            pytest_candidates: list[str] = []

            for entry in entries:
                if not isinstance(entry, dict) or entry.get("type") != "blob":
                    continue
                path = str(entry.get("path") or "")
                if not path or ".." in path.split("/"):
                    continue
                if any(part in _SKIP_DIRS for part in path.split("/")):
                    continue
                size = int(entry.get("size") or 0)
                if size > _MAX_FILE_BYTES:
                    continue
                lower = path.lower()
                if lower.endswith(".py"):
                    rank = 0 if any(k in lower for k in ("route", "api", "main", "app", "view", "server")) else 1
                    py_candidates.append((rank, path))
                elif lower.endswith((".yaml", ".yml")) and ("openapi" in lower or "swagger" in lower):
                    openapi_candidates.append((0, path))
                elif lower.endswith(".sql"):
                    sql_candidates.append(path)
                elif "pytest" in lower and lower.endswith(".log"):
                    pytest_candidates.append(path)

            py_candidates.sort(key=lambda item: (item[0], item[1]))
            openapi_candidates.sort(key=lambda item: (item[0], item[1]))
            sql_candidates.sort()
            pytest_candidates.sort()

            total_bytes = 0
            priority_py: list[tuple[str, str]] = []
            other_py: list[tuple[str, str]] = []

            for _, path in py_candidates[: safe_max_py * 2]:
                if len(priority_py) + len(other_py) >= safe_max_py:
                    break
                if total_bytes >= _MAX_TOTAL_BYTES or time.monotonic() >= deadline:
                    break
                content = self._fetch_file_content(
                    safe_owner, safe_repo, path, target_ref, token=token, client=pooled_client
                )
                if content is None:
                    continue
                b_len = len(content.encode("utf-8"))
                if total_bytes + b_len > _MAX_TOTAL_BYTES:
                    continue
                total_bytes += b_len
                if any(kw in content for kw in _ROUTE_PRIORITY_KEYWORDS):
                    priority_py.append((path, content))
                else:
                    other_py.append((path, content))

            selected_py = dict((priority_py + other_py)[:safe_max_py])

            openapi_yaml = ""
            for _, path in openapi_candidates[:2]:
                if total_bytes >= _MAX_TOTAL_BYTES or time.monotonic() >= deadline:
                    break
                content = self._fetch_file_content(
                    safe_owner, safe_repo, path, target_ref, token=token, client=pooled_client
                )
                if content and ("openapi:" in content or "swagger:" in content):
                    b_len = len(content.encode("utf-8"))
                    if total_bytes + b_len <= _MAX_TOTAL_BYTES:
                        total_bytes += b_len
                        openapi_yaml = content
                        break

            sql_chunks: list[str] = []
            for path in sql_candidates[:10]:
                if total_bytes >= _MAX_TOTAL_BYTES or time.monotonic() >= deadline:
                    break
                content = self._fetch_file_content(
                    safe_owner, safe_repo, path, target_ref, token=token, client=pooled_client
                )
                if content and content.strip():
                    b_len = len(content.encode("utf-8"))
                    if total_bytes + b_len <= _MAX_TOTAL_BYTES:
                        total_bytes += b_len
                        sql_chunks.append(f"-- {path}\n{content}")
            sql_ddl = "\n\n".join(sql_chunks)

            pytest_log = ""
            for path in pytest_candidates[:2]:
                if total_bytes >= _MAX_TOTAL_BYTES or time.monotonic() >= deadline:
                    break
                content = self._fetch_file_content(
                    safe_owner, safe_repo, path, target_ref, token=token, client=pooled_client
                )
                if content and content.strip():
                    b_len = len(content.encode("utf-8"))
                    if total_bytes + b_len <= _MAX_TOTAL_BYTES:
                        total_bytes += b_len
                        pytest_log = content
                        break

        bundle = ArtifactBundle(
            repo_id=f"{safe_owner}/{safe_repo}",
            python_files=selected_py,
            openapi_yaml=openapi_yaml,
            sql_ddl=sql_ddl,
            pytest_log=pytest_log,
        )
        stats = {
            "owner": safe_owner,
            "repo": safe_repo,
            "full_name": f"{safe_owner}/{safe_repo}",
            "ref": target_ref,
            "pr_number": pr_number,
            "python_files": len(selected_py),
            "has_openapi": bool(openapi_yaml),
            "has_sql": bool(sql_ddl),
            "has_pytest": bool(pytest_log),
            "total_bytes": total_bytes,
            "truncated": bool(tree_data.get("truncated")) if isinstance(tree_data, dict) else False,
        }
        return {
            "bundle": bundle,
            "stats": stats,
            "pr_meta": pr_meta,
        }
