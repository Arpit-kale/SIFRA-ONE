"""Central configuration, tab metadata and environment handling."""
from __future__ import annotations

import os
from dataclasses import dataclass

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

TABS = ("transcript", "summary", "notes", "revise")

AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".aac")
MIME_BY_EXTENSION = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
}


@dataclass(frozen=True)
class TabMeta:
    label: str
    short: str
    description: str
    icon: str  # material symbol name, rendered in the segmented control label
    export_label: str
    export_eyebrow: str


TAB_META: dict[str, TabMeta] = {
    "transcript": TabMeta(
        "Transcripts", "Transcript", "The lecture, captured in full", "📄",
        "Transcripts", "The lecture in full",
    ),
    "summary": TabMeta(
        "Summary", "Summary", "The central ideas at a glance", "📝",
        "Lecture Summary", "The central ideas",
    ),
    "notes": TabMeta(
        "Structured Notes", "Notes", "Organised for study and revision", "🗂️",
        "Structured Lecture Notes", "Organised for study",
    ),
    "revise": TabMeta(
        "Quick Revise", "Revise", "Five questions for classroom review", "💬",
        "Quick Revise", "Five questions for review",
    ),
}

GENERIC_HEADINGS = {
    "lecture summary", "structured lecture notes", "lecture notes",
    "summary", "quick revise", "revision questions",
}

# Same default model chain as the original app; override with GEMINI_MODELS.
DEFAULT_MODELS = ("gemini-3.6-flash", "gemini-3.5-flash")

# Token budgets per generated section (mirrors the original service).
MAX_TOKENS = {"transcript": 32_768, "notes": 8_192, "summary": 4_096, "revise": 4_096}


def _secret(name: str) -> str:
    """Read from environment first, then Streamlit secrets (if available)."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        import streamlit as st

        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


def get_api_keys() -> list[str]:
    names = ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_FALLBACK")
    keys = [k for k in (_secret(n) for n in names) if k]
    return list(dict.fromkeys(keys))  # de-duplicate, keep order


def get_models() -> tuple[str, ...]:
    raw = _secret("GEMINI_MODELS")
    if raw:
        models = tuple(m.strip() for m in raw.split(",") if m.strip())
        if models:
            return models
    return DEFAULT_MODELS


def get_max_audio_mb() -> int:
    try:
        value = int(float(_secret("MAX_AUDIO_MB") or 102400))
        return max(1, min(value, 102400))
    except ValueError:
        return 102400


def cache_enabled() -> bool:
    return _secret("SIFRA_CACHE").lower() not in {"0", "false", "off", "no"}
