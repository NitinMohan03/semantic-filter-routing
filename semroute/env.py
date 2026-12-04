"""Minimal .env loader (no extra dependency).

Reads KEY=VALUE lines from a .env file at the repo root into os.environ, without
overriding variables that are already set. Values are never printed or logged.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_dotenv(path: str | Path | None = None) -> list[str]:
    """Load .env; return the names (not values) of variables it set."""
    p = Path(path) if path else REPO_ROOT / ".env"
    if not p.exists():
        return []
    loaded = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded
