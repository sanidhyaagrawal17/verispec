"""Cryptographic primitives, AES-256-GCM vault, rate limiting, and SSRF/path guards for VeriSpec."""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import tempfile
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi import HTTPException

_SCRYPT_N = 65536
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_SALT_BYTES = 16
_GCM_NONCE_BYTES = 12
_KEY_BYTES = 32
_SCRYPT_MAX_N = 2**20
_SCRYPT_MAX_R = 16
_SCRYPT_MAX_P = 4

_PASSWORD_MIN_LEN = 10
_PASSWORD_MAX_LEN = 128

_GH_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9])?$")
_GH_URL_PATH_RE = re.compile(
    r"^/(?P<owner>[^/]+)/(?P<repo>[^/]+?)(?:\.git)?(?:/pull/\d+|/tree/[^?#]+)?/?$"
)

_DEFAULT_RATE_LIMITS: dict[str, tuple[int, float]] = {
    "auth": (15, 60.0),
    "llm": (20, 60.0),
    "github": (30, 60.0),
    "scan": (20, 60.0),
    "admin_ops": (10, 60.0),
    "api": (180, 60.0),
}

_RATE_LIMIT_ENV_VARS: dict[str, str] = {
    "auth": "VERISPEC_RL_AUTH",
    "llm": "VERISPEC_RL_LLM",
    "github": "VERISPEC_RL_GITHUB",
    "scan": "VERISPEC_RL_SCAN",
    "admin_ops": "VERISPEC_RL_ADMIN_OPS",
    "api": "VERISPEC_RL_API",
}

_MAX_RATE_LIMIT_BUCKETS = 25_000
_RATE_LIMIT_PRUNE_INTERVAL_S = 5.0
_VALID_PROXY_MODES = {"none", "cloudflare", "reverse_proxy"}


@dataclass(frozen=True)
class RateLimitDecision:
    """Structured result of a sliding-window rate-limit check."""

    allowed: bool
    limit: int
    remaining: int
    reset_epoch: int
    retry_after: int


def load_rate_limits_from_env() -> dict[str, tuple[int, float]]:
    """Build rate-limit bucket definitions with optional integer env overrides."""
    limits = dict(_DEFAULT_RATE_LIMITS)
    for bucket, env_name in _RATE_LIMIT_ENV_VARS.items():
        raw = os.getenv(env_name, "").strip()
        if not raw:
            continue
        try:
            parsed = int(raw)
        except ValueError:
            continue
        if parsed >= 1:
            _, window_s = limits[bucket]
            limits[bucket] = (parsed, window_s)
    return limits


def validate_password_policy(password: str) -> tuple[bool, str | None]:
    """Validate password length and composition (10-128 chars, letter + digit)."""
    if not isinstance(password, str):
        return False, "Password must be a string."
    if len(password) < _PASSWORD_MIN_LEN:
        return False, f"Password must be at least {_PASSWORD_MIN_LEN} characters long."
    if len(password) > _PASSWORD_MAX_LEN:
        return False, f"Password must be at most {_PASSWORD_MAX_LEN} characters long."
    if not any(ch.isalpha() for ch in password):
        return False, "Password must contain at least one letter."
    if not any(ch.isdigit() for ch in password):
        return False, "Password must contain at least one digit."
    return True, None


def hash_password(password: str) -> str:
    """Hash a password using scrypt with a random 16-byte salt."""
    salt = secrets.token_bytes(_SCRYPT_SALT_BYTES)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=128 * 1024 * 1024,
        dklen=_SCRYPT_DKLEN,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    hash_b64 = base64.b64encode(derived).decode("ascii")
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${hash_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = base64.b64decode(parts[4].encode("ascii"), validate=True)
        expected = base64.b64decode(parts[5].encode("ascii"), validate=True)
    except (ValueError, TypeError):
        return False
    if (
        n <= 0
        or r <= 0
        or p <= 0
        or n > _SCRYPT_MAX_N
        or r > _SCRYPT_MAX_R
        or p > _SCRYPT_MAX_P
        or not salt
        or not expected
    ):
        return False
    try:
        needed_mem = max(64 * 1024 * 1024, 128 * n * r * p + 1024 * 1024)
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=min(needed_mem, 256 * 1024 * 1024),
            dklen=len(expected),
        )
    except ValueError:
        return False
    return hmac.compare_digest(derived, expected)


# Precomputed dummy hash for constant-time defense against email enumeration.
_DUMMY_PASSWORD_HASH = hash_password("Dummy!Password12345")


def dummy_verify_password(password: str) -> None:
    """Perform a scrypt verification against a dummy hash to equalize timing."""
    verify_password(password or "dummy", _DUMMY_PASSWORD_HASH)


def generate_token(prefix: str = "") -> str:
    """Generate a cryptographically random URL-safe opaque token."""
    raw = secrets.token_urlsafe(32)
    return f"{prefix}{raw}" if prefix else raw


def hash_token(raw_token: str) -> str:
    """Compute a SHA-256 hex digest of an opaque token for storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def mask_token(token: str) -> str:
    """Mask a secret token, preserving only a short prefix and last 4 characters."""
    if not token:
        return ""
    if len(token) <= 8:
        return "****"
    prefix = ""
    for known in ("ghp_", "gho_", "ghu_", "ghs_", "github_pat_", "vs_live_"):
        if token.startswith(known):
            prefix = known
            break
    if not prefix:
        prefix = token[:4]
    return f"{prefix}****{token[-4:]}"


def _decode_vault_key(raw: str, *, strict_production: bool = False) -> bytes:
    cleaned = raw.strip()
    if len(cleaned) == 64:
        try:
            key = bytes.fromhex(cleaned)
            if len(key) == _KEY_BYTES:
                return key
        except ValueError:
            pass
    try:
        decoded = base64.b64decode(cleaned.encode("ascii"), validate=True)
        if len(decoded) >= _KEY_BYTES:
            return decoded if len(decoded) == _KEY_BYTES else hashlib.sha256(decoded).digest()
    except (ValueError, UnicodeEncodeError):
        pass
    if strict_production:
        raise ValueError(
            "VERISPEC_VAULT_KEY must be a valid hex or base64 key decoding to at least 32 bytes in production."
        )
    return hashlib.sha256(cleaned.encode("utf-8")).digest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".vault_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:
            pass
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class SecretVault:
    """AES-256-GCM envelope encryption for user-scoped secrets with strict AAD binding."""

    def __init__(self, db_path: str | Path, *, key_env: str | None = None) -> None:
        env_val = key_env if key_env is not None else os.getenv("VERISPEC_VAULT_KEY", "")
        is_prod = os.getenv("VERISPEC_ENV", "").strip().lower() == "production"
        db_parent = Path(db_path).resolve().parent
        self.key_path = db_parent / ".verispec_vault.key"
        self.key_source = "env"

        if env_val.strip():
            self._key = _decode_vault_key(env_val, strict_production=is_prod)
            self.key_source = "env"
        elif is_prod:
            raise ValueError(
                "VERISPEC_VAULT_KEY must be set and decode to at least 32 bytes when VERISPEC_ENV=production."
            )
        elif self.key_path.is_file():
            raw = self.key_path.read_text(encoding="utf-8").strip()
            self._key = _decode_vault_key(raw)
            self.key_source = "keyfile"
        else:
            self._key = secrets.token_bytes(_KEY_BYTES)
            _atomic_write_bytes(self.key_path, base64.b64encode(self._key))
            self.key_source = "keyfile"

        self._aesgcm = AESGCM(self._key)

    def hmac_sign(self, data: bytes) -> str:
        """Compute a hex HMAC-SHA256 signature keyed by the vault key."""
        return hmac.new(self._key, data, hashlib.sha256).hexdigest()

    def encrypt_secret(self, plaintext: str, aad: bytes) -> tuple[str, str]:
        """Encrypt plaintext with AES-256-GCM and return (ciphertext_b64, nonce_b64)."""
        if not aad:
            raise ValueError("AAD binding is required for secret encryption.")
        nonce = secrets.token_bytes(_GCM_NONCE_BYTES)
        ct = self._aesgcm.encrypt(nonce, plaintext.encode("utf-8"), aad)
        return (
            base64.b64encode(ct).decode("ascii"),
            base64.b64encode(nonce).decode("ascii"),
        )

    def decrypt_secret(self, ciphertext_b64: str, nonce_b64: str, aad: bytes) -> str:
        """Decrypt AES-256-GCM ciphertext; fails closed if AAD or tag mismatches."""
        if not aad:
            raise ValueError("AAD binding is required for secret decryption.")
        ct = base64.b64decode(ciphertext_b64.encode("ascii"), validate=True)
        nonce = base64.b64decode(nonce_b64.encode("ascii"), validate=True)
        try:
            pt = self._aesgcm.decrypt(nonce, ct, aad)
        except InvalidTag as exc:
            raise ValueError("Secret decryption failed: integrity check mismatch.") from exc
        return pt.decode("utf-8")

    @staticmethod
    def build_aad(user_id: str, org_id: str, purpose: str = "github_token") -> bytes:
        return f"{user_id}:{org_id}:{purpose}".encode("utf-8")

    @staticmethod
    def mask_token(token: str) -> str:
        return mask_token(token)


class RateLimiter:
    """Thread-safe in-memory sliding-window rate limiter."""

    def __init__(
        self,
        limits: dict[str, tuple[int, float]] | None = None,
        *,
        enabled: bool = True,
        max_buckets: int = _MAX_RATE_LIMIT_BUCKETS,
        prune_interval_s: float = _RATE_LIMIT_PRUNE_INTERVAL_S,
    ) -> None:
        self._limits = dict(_DEFAULT_RATE_LIMITS)
        if limits:
            self._limits.update(limits)
        self.enabled = enabled
        self._max_buckets = max(1, int(max_buckets))
        self._prune_interval_s = max(0.0, float(prune_interval_s))
        self._lock = threading.Lock()
        self._buckets: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()
        self._last_prune: float = 0.0

    @staticmethod
    def _normalize_client_key(client_key: str) -> str:
        raw = client_key or "unknown"
        if raw.startswith("ip:"):
            addr = _parse_ip(raw[3:])
            if isinstance(addr, ipaddress.IPv6Address):
                return f"ip:{ipaddress.IPv6Network(f'{addr}/64', strict=False)}"
            if addr is not None:
                return f"ip:{addr}"
        return raw

    def _prune_locked(self, now: float) -> None:
        self._last_prune = now
        default_window = self._limits["api"][1]
        for key in list(self._buckets.keys()):
            dq = self._buckets[key]
            window_s = self._limits.get(key[0], (0, default_window))[1]
            cutoff = now - window_s
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if not dq:
                del self._buckets[key]

    def limits_summary(self) -> dict[str, dict[str, int]]:
        return {
            bucket: {
                "max_requests": max_req,
                "window_seconds": int(window_s),
            }
            for bucket, (max_req, window_s) in self._limits.items()
        }

    def check_decision(self, bucket: str, client_key: str) -> RateLimitDecision:
        """Evaluate the sliding-window rate limit and return full header metadata."""
        max_req, window_s = self._limits.get(bucket, self._limits["api"])
        wall_now = time.time()
        if not self.enabled:
            return RateLimitDecision(
                allowed=True,
                limit=max_req,
                remaining=max_req,
                reset_epoch=int(wall_now + window_s),
                retry_after=0,
            )
        now = time.monotonic()
        cutoff = now - window_s
        key = (bucket, self._normalize_client_key(client_key))
        with self._lock:
            if (now - self._last_prune) >= self._prune_interval_s:
                self._prune_locked(now)
            dq = self._buckets.get(key)
            if dq is None:
                while len(self._buckets) >= self._max_buckets:
                    self._buckets.popitem(last=False)
                dq = deque()
                self._buckets[key] = dq
            else:
                self._buckets.move_to_end(key)
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= max_req:
                oldest = dq[0]
                retry_after = max(1, int(window_s - (now - oldest) + 0.999))
                return RateLimitDecision(
                    allowed=False,
                    limit=max_req,
                    remaining=0,
                    reset_epoch=int(wall_now + retry_after),
                    retry_after=retry_after,
                )
            dq.append(now)
            remaining = max(0, max_req - len(dq))
            oldest = dq[0]
            reset_delta = max(1, int(window_s - (now - oldest) + 0.999))
            return RateLimitDecision(
                allowed=True,
                limit=max_req,
                remaining=remaining,
                reset_epoch=int(wall_now + reset_delta),
                retry_after=0,
            )

    def check(self, bucket: str, client_key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        decision = self.check_decision(bucket, client_key)
        return decision.allowed, decision.retry_after

    def enforce(self, bucket: str, client_key: str) -> RateLimitDecision:
        decision = self.check_decision(bucket, client_key)
        if not decision.allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded for '{bucket}'. Retry in {decision.retry_after}s.",
                headers={
                    "Retry-After": str(decision.retry_after),
                    "X-RateLimit-Limit": str(decision.limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(decision.reset_epoch),
                },
            )
        return decision


def validate_github_ref(ref: str) -> str:
    """Strictly validate a GitHub branch, tag, or commit ref against path injection."""
    if not isinstance(ref, str):
        raise ValueError("GitHub ref must be a string.")
    cleaned = ref.strip()
    if not cleaned:
        raise ValueError("GitHub ref must not be empty.")
    if len(cleaned) > 255:
        raise ValueError("GitHub ref must be at most 255 characters.")
    if cleaned.startswith("/"):
        raise ValueError("GitHub ref must not start with '/'.")
    if ".." in cleaned:
        raise ValueError("GitHub ref must not contain '..'.")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("GitHub ref must not contain whitespace.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("GitHub ref must not contain control characters.")
    if any(ch in cleaned for ch in ("?", "#", "%", "\\")):
        raise ValueError("GitHub ref contains forbidden characters.")
    return cleaned


def _validate_gh_identifier(name: str, label: str) -> str:
    cleaned = name.strip()
    if not cleaned or ".." in cleaned or not _GH_NAME_RE.match(cleaned):
        raise ValueError(f"Invalid GitHub {label}: '{name}'.")
    return cleaned


def _reject_ip_or_unsafe_host(hostname: str) -> None:
    low = hostname.lower().rstrip(".")
    if low != "github.com":
        raise ValueError("Only https://github.com repository URLs are allowed.")
    try:
        ipaddress.ip_address(low)
    except ValueError:
        return
    raise ValueError("IP literal hosts are not allowed.")


def parse_github_repo_input(raw: str) -> tuple[str, str]:
    """Strictly parse a GitHub slug or HTTPS URL into (owner, repo).

    Accepts ONLY:
      - ``owner/repo``
      - ``https://github.com/owner/repo(.git)?(/pull/<n>)?(/tree/<ref>)?``
    """
    if not isinstance(raw, str):
        raise ValueError("Repository input must be a string.")
    text = raw.strip()
    if not text or len(text) > 512:
        raise ValueError("Repository input is empty or too long.")
    if any(ch in text for ch in ("\x00", "\r", "\n", "\\", " ", "@")):
        if "@" in text:
            raise ValueError("Credentials in repository URLs are not allowed.")
        raise ValueError("Repository input contains invalid characters.")

    if "://" in text:
        parts = urlsplit(text)
        if parts.scheme.lower() != "https":
            raise ValueError("Only HTTPS GitHub URLs are allowed.")
        if parts.username or parts.password or parts.port is not None:
            raise ValueError("Credentials and custom ports are not allowed in GitHub URLs.")
        if parts.query or parts.fragment:
            raise ValueError("Query strings and fragments are not allowed in GitHub URLs.")
        _reject_ip_or_unsafe_host(parts.hostname or "")
        match = _GH_URL_PATH_RE.match(parts.path)
        if not match:
            raise ValueError(
                "Invalid GitHub repository URL path. Expected https://github.com/owner/repo."
            )
        owner = _validate_gh_identifier(match.group("owner"), "owner")
        repo = _validate_gh_identifier(match.group("repo"), "repository")
        return owner, repo

    # Otherwise expect strict owner/repo slug
    if text.startswith("/") or text.endswith("/"):
        raise ValueError("Repository slug must be in the form 'owner/repo'.")
    segments = text.split("/")
    if len(segments) != 2:
        raise ValueError("Repository slug must be in the form 'owner/repo'.")
    owner = _validate_gh_identifier(segments[0], "owner")
    repo = segments[1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    repo = _validate_gh_identifier(repo, "repository")
    return owner, repo


def resolve_allowed_scan_path(raw_path: str, allowed_roots: list[Path]) -> Path:
    """Resolve a local repository path strictly within allowed_roots."""
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise HTTPException(status_code=400, detail="Invalid repository path.")
    if not allowed_roots:
        raise HTTPException(
            status_code=403,
            detail="Local repository scanning is disabled (no allowed scan roots configured).",
        )
    try:
        candidate = Path(raw_path).expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid repository path.") from exc

    resolved_roots: list[Path] = []
    for root in allowed_roots:
        try:
            resolved_roots.append(Path(root).expanduser().resolve())
        except (OSError, RuntimeError, ValueError):
            continue

    if not any(candidate.is_relative_to(root) for root in resolved_roots):
        raise HTTPException(
            status_code=403,
            detail="Access denied: repository path is outside allowed scan roots.",
        )
    return candidate


def _parse_ip(raw: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        return None


_RFC1918_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)


def _is_rfc1918_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(addr, ipaddress.IPv4Address):
        return any(addr in net for net in _RFC1918_NETWORKS)
    return False


def resolve_proxy_mode(trust_proxy: bool, explicit_mode: str | None = None) -> str:
    """Resolve effective proxy header parsing mode."""
    if explicit_mode is not None:
        cleaned = explicit_mode.strip().lower()
        if cleaned in _VALID_PROXY_MODES:
            return cleaned
    env_mode = os.getenv("VERISPEC_PROXY_MODE", "").strip().lower()
    if env_mode in _VALID_PROXY_MODES:
        return env_mode
    return "reverse_proxy" if trust_proxy else "none"


def extract_client_ip(
    peer_host: str | None,
    cf_connecting_ip: str | None,
    x_forwarded_for: str | None,
    trust_proxy: bool,
    trusted_proxies: set[str] | None = None,
    proxy_mode: str | None = None,
) -> str:
    """Extract client IP safely, honoring proxy headers only from trusted peers."""
    peer_raw = (peer_host or "").strip() or "unknown"
    peer_addr = _parse_ip(peer_raw)
    normalized_peer = str(peer_addr) if peer_addr is not None else peer_raw

    effective_mode = resolve_proxy_mode(trust_proxy, explicit_mode=proxy_mode)
    if effective_mode == "none" or (not trust_proxy and proxy_mode is None):
        return normalized_peer

    normalized_trusted: set[str] = set()
    if trusted_proxies:
        for proxy in trusted_proxies:
            proxy_addr = _parse_ip(proxy)
            normalized_trusted.add(str(proxy_addr) if proxy_addr is not None else proxy.strip())

    def _is_trusted(addr: ipaddress.IPv4Address | ipaddress.IPv6Address, raw_val: str) -> bool:
        if addr.is_loopback or _is_rfc1918_ip(addr):
            return True
        return str(addr) in normalized_trusted or raw_val in normalized_trusted

    is_trusted_peer = False
    if peer_addr is not None and _is_trusted(peer_addr, peer_raw):
        is_trusted_peer = True
    elif peer_raw in normalized_trusted:
        is_trusted_peer = True

    if not is_trusted_peer:
        return normalized_peer

    if effective_mode == "cloudflare":
        cf_addr = _parse_ip(cf_connecting_ip)
        if cf_addr is not None:
            return str(cf_addr)

    if x_forwarded_for:
        valid_hops: list[tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, str]] = []
        for candidate in x_forwarded_for.split(","):
            fwd_addr = _parse_ip(candidate)
            if fwd_addr is not None:
                valid_hops.append((fwd_addr, candidate.strip()))
        # Walk right-to-left: skip trusted proxies, return first untrusted client IP.
        for fwd_addr, raw_hop in reversed(valid_hops):
            if not _is_trusted(fwd_addr, raw_hop):
                return str(fwd_addr)
        if valid_hops:
            return str(valid_hops[0][0])

    return normalized_peer


def get_client_ip(
    request: Any,
    *,
    trust_proxy: bool | None = None,
    trusted_proxies: set[str] | None = None,
    proxy_mode: str | None = None,
) -> str:
    """Extract client IP from a Starlette/FastAPI request with proxy-trust gating."""
    client = getattr(request, "client", None)
    peer_host = str(client.host) if client is not None and getattr(client, "host", None) else None
    headers = getattr(request, "headers", None) or {}
    cf_ip = headers.get("cf-connecting-ip") if hasattr(headers, "get") else None
    xff = headers.get("x-forwarded-for") if hasattr(headers, "get") else None

    if trust_proxy is None or trusted_proxies is None or proxy_mode is None:
        app_obj = getattr(request, "app", None)
        state = getattr(app_obj, "state", None)
        if trust_proxy is None:
            trust_proxy = bool(getattr(state, "trust_proxy", False))
        if trusted_proxies is None:
            trusted_proxies = getattr(state, "trusted_proxies", None)
        if proxy_mode is None:
            proxy_mode = getattr(state, "proxy_mode", None)

    return extract_client_ip(
        peer_host=peer_host,
        cf_connecting_ip=cf_ip,
        x_forwarded_for=xff,
        trust_proxy=bool(trust_proxy),
        trusted_proxies=trusted_proxies,
        proxy_mode=proxy_mode,
    )
