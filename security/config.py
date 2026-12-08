"""Local worker configuration and safety limits.

The worker stores only: API URL, node id, and its revocable bearer token (file mode 0600).
It never asks for or stores a wallet private key.
"""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

CONFIG_DIR = Path(os.environ.get("GPUFY_WORKER_HOME", Path.home() / ".gpufy-worker"))
CONFIG_FILE = CONFIG_DIR / "config.json"

MAX_SAFE_TEMP_C = float(os.environ.get("GPUFY_MAX_TEMP_C", "85"))
ABSOLUTE_TEMP_LIMIT_C = 90.0

# The only operations a server message can trigger. Anything else is ignored.
ALLOWED_SERVER_MESSAGES = frozenset({"challenge_available", "ping", "revoked"})


def validate_api_url(url: str) -> str:
    """TLS is mandatory except for loopback development servers."""
    u = urlparse(url)
    if u.scheme == "https":
        return url.rstrip("/")
    if u.scheme == "http" and u.hostname in ("localhost", "127.0.0.1", "::1"):
        return url.rstrip("/")
    raise ValueError("API URL must use https:// (plain http is only allowed for localhost)")


def load() -> Optional[dict]:
    if not CONFIG_FILE.exists():
        return None
    return json.loads(CONFIG_FILE.read_text())


def save(cfg: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2))
    try:
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass  # Windows: file lives in the user profile, ACL-protected
    tmp.replace(CONFIG_FILE)


def delete() -> None:
    if CONFIG_FILE.exists():
        CONFIG_FILE.unlink()


def temp_limit() -> float:
    return min(MAX_SAFE_TEMP_C, ABSOLUTE_TEMP_LIMIT_C)
