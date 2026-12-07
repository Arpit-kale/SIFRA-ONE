"""Content-addressed disk cache: re-preparing the same recording is instant and free."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

CACHE_DIR = Path(os.environ.get("SIFRA_CACHE_DIR", ".sifra_cache"))
TTL_SECONDS = 7 * 24 * 3600  # matches the original app's 7-day retention


def _path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def load(key: str) -> dict | None:
    p = _path(key)
    try:
        if not p.exists() or time.time() - p.stat().st_mtime > TTL_SECONDS:
            return None
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def save(key: str, payload: dict) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=CACHE_DIR, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, _path(key))  # atomic
    except Exception:
        pass


def purge(expired_only: bool = True) -> int:
    removed = 0
    if not CACHE_DIR.exists():
        return 0
    for p in CACHE_DIR.glob("*.json"):
        try:
            if not expired_only or time.time() - p.stat().st_mtime > TTL_SECONDS:
                p.unlink()
                removed += 1
        except OSError:
            pass
    return removed


def merge(key: str, extra: dict) -> None:
    """Add/overwrite fields (e.g. the teacher's saved edits) without losing the AI draft."""
    base = load(key) or {}
    base.update(extra)
    save(key, base)
