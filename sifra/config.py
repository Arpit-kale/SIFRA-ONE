"""Central configuration, tab metadata and environment handling."""
from __future__ import annotations

import os
from dataclasses import dataclass

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

TABS = ("notes", "summary", "flashcards", "quizzes")

AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".aac")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS + VIDEO_EXTENSIONS
MIME_BY_EXTENSION = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
}
VIDEO_MIME_BY_EXTENSION = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".m4v": "video/mp4",
}
MEDIA_MIME_BY_EXTENSION = {**MIME_BY_EXTENSION, **VIDEO_MIME_BY_EXTENSION}


@dataclass(frozen=True)
class TabMeta:
    label: str
    short: str
    description: str
    icon: str  # material symbol name, rendered in the segmented control label
    export_label: str
    export_eyebrow: str


TAB_META: dict[str, TabMeta] = {
    "notes": TabMeta(
        "Notes", "Notes", "Organised for study and revision", "file-text",
        "Structured Lecture Notes", "Organised for study",
    ),
    "summary": TabMeta(
        "Summary", "Summary", "The central ideas at a glance", "align-left",
        "Lecture Summary", "The central ideas",
    ),
    "flashcards": TabMeta(
        "Flashcards", "Flashcards", "Key concepts for active recall", "layers",
        "Lecture Flashcards", "Key concepts for recall",
    ),
    "quizzes": TabMeta(
        "Quizzes", "Quizzes", "Multiple-choice practice with answer explanations", "list-checks",
        "Lecture Quizzes", "Multiple-choice review",
    ),
}

GENERIC_HEADINGS = {
    "lecture summary", "structured lecture notes", "lecture notes",
    "summary", "lecture flashcards", "lecture quiz", "revision questions",
}

# Same default model chain as the original app; override with GEMINI_MODELS.
DEFAULT_MODELS = ("gemini-3.6-flash", "gemini-3.5-flash")

LLM_PROVIDERS = ("gemini", "openrouter")
TRANSCRIPTION_PROVIDERS = ("gemini",)
OPENROUTER_DEFAULT_MODELS = (
    "google/gemini-2.0-flash-exp:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "qwen/qwen-2.5-72b-instruct:free",
    "openai/gpt-4o-mini",
)

# Token budgets per generated section (mirrors the original service).
MAX_TOKENS = {
    "transcript": 32_768,
    "notes": 8_192,
    "summary": 4_096,
    "flashcards": 4_096,
    "quizzes": 4_096,
    "chat": 4_096,
}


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


def get_llm_provider() -> str:
    val = _secret("LLM_PROVIDER").lower()
    return val if val in LLM_PROVIDERS else "gemini"


def get_transcription_provider() -> str:
    val = _secret("TRANSCRIPTION_PROVIDER").lower()
    return val if val in TRANSCRIPTION_PROVIDERS else "gemini"


def get_openrouter_api_key() -> str:
    return _secret("OPENROUTER_API_KEY")


def get_openrouter_models() -> tuple[str, ...]:
    raw = _secret("OPENROUTER_MODELS") or _secret("OPENROUTER_MODEL")
    if raw:
        models = tuple(m.strip() for m in raw.split(",") if m.strip())
        if models:
            return models
    return OPENROUTER_DEFAULT_MODELS


def get_max_audio_mb() -> int:
    try:
        value = int(float(_secret("MAX_AUDIO_MB") or 102400))
        return max(1, min(value, 102400))
    except ValueError:
        return 102400


def cache_enabled() -> bool:
    return _secret("SIFRA_CACHE").lower() not in {"0", "false", "off", "no"}
