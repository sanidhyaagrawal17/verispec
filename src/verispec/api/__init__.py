"""VeriSpec FastAPI REST + SSE API and SQLite WAL audit store."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from verispec.api.app import app, create_app
    from verispec.api.store import AuditStore

__all__ = ["AuditStore", "app", "create_app"]


def __getattr__(name: str) -> Any:
    if name in ("app", "create_app"):
        app_module = importlib.import_module("verispec.api.app")
        value = getattr(app_module, name)
        globals()[name] = value
        return value
    if name == "AuditStore":
        store_module = importlib.import_module("verispec.api.store")
        value = getattr(store_module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
