"""Gemini engine: key + model failover, retry with backoff, parallel generation.

Everything here is Streamlit-free so it can run inside worker threads.
"""
from __future__ import annotations

import glob
import os
import random
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Sequence

from google import genai
from google.genai import types

from .config import (
    MAX_TOKENS,
)
from .prompts import (
    SECTION_PROMPTS,
    SIFRA_PERSONA,
    TRANSCRIPT_FORMAT,
    TRANSCRIPT_PROMPT,
)

MAX_PARALLEL_PARTS = 4
SEGMENT_SECONDS = 900           # ~15 min per part for more even parallel work
SMALL_FILE_BYTES = 24 * 1024 * 1024
POLL_INTERVAL_S = 0.8
RETRIES_PER_MODEL = 2


class SifraError(Exception):
    """Error carrying a teacher-friendly message."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


FRIENDLY = {
    "NOT_CONFIGURED": "Sifra One is not set up yet. Add a model key in the app settings "
                      "(GEMINI_API_KEY) and try again.",
    "AUDIO_UNREADABLE": "This recording could not be read. Try a different MP3, WAV, "
                        "M4A or AAC file.",
    "AUDIO_TIMEOUT": "The recording took too long to process. Try a shorter file.",
    "EMPTY_RESPONSE": "Sifra One returned an empty draft. Please try again.",
    "GENERIC": "Sifra One could not prepare this recording. Please try again.",
}


def friendly_error(exc: BaseException) -> str:
    if isinstance(exc, SifraError):
        return exc.message
    text = str(exc).lower()
    if any(t in text for t in ("connection", "timed out", "timeout", "network")):
        return "Sifra One could not reach the model service. Check your connection and try again."
    return FRIENDLY["GENERIC"]


@dataclass
class EngineConfig:
    api_keys: Sequence[str]
    models: Sequence[str]


class SifraEngine:
    def __init__(self, config: EngineConfig):
        self.keys = list(config.api_keys)
        self.models = list(config.models)

    # ------------------------------------------------------------------ plumbing
    @property
    def configured(self) -> bool:
        return bool(self.keys)

    @staticmethod
    def _client(key: str, timeout_ms: int) -> genai.Client:
        # System instructions need the v1beta API.
        return genai.Client(
            api_key=key,
            http_options=types.HttpOptions(api_version="v1beta", timeout=timeout_ms),
        )

    def _with_key(self, op: Callable[[genai.Client], str | dict], timeout_ms: int = 120_000):
        """Run `op` with each key in turn; the first success wins."""
        if not self.keys:
            raise SifraError("NOT_CONFIGURED", FRIENDLY["NOT_CONFIGURED"])
        last: BaseException | None = None
        for key in self.keys:
            try:
                return op(self._client(key, timeout_ms))
            except SifraError as exc:
                if exc.code in {"AUDIO_UNREADABLE"}:
                    raise
                last = exc
            except Exception as exc:  # network / quota / invalid key -> next key
                last = exc
        assert last is not None
        raise last

    def _generate(
        self, client: genai.Client, contents, max_tokens: int, temperature: float = 0.2
    ) -> str:
        """Model fallback chain + exponential backoff with jitter on transient errors."""
        last: BaseException | None = None
        for model in self.models:
            for attempt in range(RETRIES_PER_MODEL):
                try:
                    response = client.models.generate_content(
                        model=model,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=SIFRA_PERSONA,
                            temperature=temperature,
                            max_output_tokens=max_tokens,
                        ),
                    )
                    text = (response.text or "").strip()
                    if text:
                        return text
                    last = SifraError("EMPTY_RESPONSE", FRIENDLY["EMPTY_RESPONSE"])
                    break  # empty -> try next model rather than retrying
                except Exception as exc:
                    last = exc
                    msg = str(exc).lower()
                    transient = any(
                        t in msg for t in ("429", "500", "502", "503", "504", "unavailable",
                                           "overloaded", "deadline", "timeout", "reset")
                    )
                    if not transient:
                        break
                    time.sleep(min(8.0, (2 ** attempt) + random.random()))
        assert last is not None
        raise last

    # ------------------------------------------------------------------ audio
    @staticmethod
    def _wait_ready(client: genai.Client, name: str, timeout_s: int = 900):
        started = time.monotonic()
        while time.monotonic() - started < timeout_s:
            current = client.files.get(name=name)
            state = getattr(current.state, "name", str(current.state))
            if state == "ACTIVE":
                return current
            if state == "FAILED":
                raise SifraError("AUDIO_UNREADABLE", FRIENDLY["AUDIO_UNREADABLE"])
            time.sleep(POLL_INTERVAL_S)
        raise SifraError("AUDIO_TIMEOUT", FRIENDLY["AUDIO_TIMEOUT"])

    def _transcribe_file(self, client, path: str, mime_type: str, display_name: str, note: str) -> str:
        """Upload one file (files are scoped to a credential), transcribe, always delete the copy."""
        uploaded = None
        try:
            uploaded = client.files.upload(
                file=path,
                config=types.UploadFileConfig(mime_type=mime_type, display_name=display_name[:180]),
            )
            if not uploaded.name:
                raise SifraError("AUDIO_UNREADABLE", FRIENDLY["AUDIO_UNREADABLE"])
            ready = self._wait_ready(client, uploaded.name)
            if not ready.uri or not ready.mime_type:
                raise SifraError("AUDIO_UNREADABLE", FRIENDLY["AUDIO_UNREADABLE"])
            contents = [
                types.Part.from_uri(file_uri=ready.uri, mime_type=ready.mime_type),
                f"{TRANSCRIPT_PROMPT}{note}\n\n{TRANSCRIPT_FORMAT}",
            ]
            return self._generate(client, contents, MAX_TOKENS["transcript"])
        finally:
            if uploaded is not None and uploaded.name:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:
                    pass

    def transcribe(self, path: str, mime_type: str, display_name: str, suffix: str = "",
                   duration: float | None = None, progress: dict | None = None) -> str:
        """Large-file strategy: with ffmpeg, long/large recordings are compressed to mono 16 kHz
        (speech-grade, ~20x smaller) and cut into ~15 min parts that are transcribed in parallel,
        then stitched back in order. Without ffmpeg the original file is sent as-is."""
        workdir = tempfile.mkdtemp(prefix="sifra_seg_")
        try:
            segs = prepare_segments(path, workdir, duration)
            total = len(segs)
            if progress is not None:
                progress.update(done=0, total=total)

            def one(i: int) -> str:
                seg_path, seg_mime = segs[i]
                note = (f"\n\nThis recording is part {i + 1} of {total} of one continuous lecture; "
                        "transcribe only what is in this part." if total > 1 else "")
                text = self._with_key(
                    lambda c: self._transcribe_file(c, seg_path, seg_mime or mime_type, display_name, note),
                    timeout_ms=900_000,
                )
                if progress is not None:
                    progress["done"] = progress.get("done", 0) + 1
                return text

            if total == 1:
                parts = [one(0)]
            else:
                with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_PARTS, total)) as pool:
                    parts = list(pool.map(one, range(total)))
            return "\n\n".join(p.strip() for p in parts if p.strip())
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    # ------------------------------------------------------------------ text sections
    def generate_section(self, section: str, transcript: str, notes: str | None = None) -> str:
        """`notes` = teacher-edited notes; when given they take precedence over the transcript."""
        prompt, fmt = SECTION_PROMPTS[section]
        extra = ""
        if notes and notes.strip():
            extra = ("\n\nTeacher-edited lecture notes (authoritative; where they differ from the "
                     f"transcript, follow the notes):\n{notes}")
        text = f"{prompt}\n\nLecture transcript:\n{transcript}{extra}\n\n{fmt}"
        return self._with_key(lambda c: self._generate(c, text, MAX_TOKENS[section]))

    def generate_sections(
        self,
        jobs: dict[str, tuple[str, str | None]],
        on_done: Callable[[str], None] | None = None,
        poll: Callable[[], None] | None = None,
    ) -> dict[str, str]:
        """Run {section: (transcript, notes_or_None)} in parallel. `poll` is called ~2x/sec from the
        caller's thread so the UI can tick; `on_done(section)` fires as each lands."""
        results: dict[str, str] = {}
        if not jobs:
            return results
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures: dict[str, Future] = {
                s: pool.submit(self.generate_section, s, t, n) for s, (t, n) in jobs.items()
            }
            pending = set(jobs)
            while pending:
                for s in list(pending):
                    if futures[s].done():
                        results[s] = futures[s].result()  # raises on failure
                        pending.discard(s)
                        if on_done:
                            on_done(s)
                if pending:
                    if poll:
                        poll()
                    time.sleep(0.4)
        return results

    def generate_materials(self, transcript: str, on_done=None, poll=None) -> dict[str, str]:
        return self.generate_sections({s: (transcript, None) for s in ("notes", "summary", "flashcards", "quizzes")},
                                      on_done=on_done, poll=poll)

# ---------------------------------------------------------------------- ffmpeg helpers
def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def prepare_segments(path: str, workdir: str, duration: float | None) -> list[tuple[str, str | None]]:
    """[(file, mime_or_None)]. Falls back to the untouched original on any problem."""
    size = os.path.getsize(path)
    if not have_ffmpeg() or (size < SMALL_FILE_BYTES and (duration or 0) < SEGMENT_SECONDS):
        return [(path, None)]
    pattern = os.path.join(workdir, "part_%03d.mp3")
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k",
           "-f", "segment", "-segment_time", str(SEGMENT_SECONDS), "-reset_timestamps", "1", pattern]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=3 * 3600)
        parts = sorted(glob.glob(os.path.join(workdir, "part_*.mp3")))
        return [(p, "audio/mpeg") for p in parts if os.path.getsize(p) > 0] or [(path, None)]
    except Exception:
        return [(path, None)]
