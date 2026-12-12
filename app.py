"""Sifra One Teacher Companion - Streamlit edition.

Run:  streamlit run app.py
"""
from __future__ import annotations

import copy
import glob
import hashlib
import os
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import streamlit as st

from sifra import __version__, audio, cache
from sifra import ui
from sifra.ai import EngineConfig, SifraEngine, SifraError, friendly_error, have_ffmpeg
from sifra.config import (
    MEDIA_EXTENSIONS, MEDIA_MIME_BY_EXTENSION, OPENROUTER_DEFAULT_MODELS,
    TAB_META, TABS, VIDEO_EXTENSIONS, TabMeta,
    cache_enabled, get_api_keys, get_llm_provider, get_max_audio_mb, get_models,
    get_openrouter_api_key, get_openrouter_models, get_transcription_provider,
)
from sifra.export import ExportPayload, export_docx, export_markdown, export_pdf, file_stem
from sifra.prompts import CHAT_COMMANDS, CUSTOM_COMMAND_FORMAT, CUSTOM_COMMANDS
from sifra.textutils import (
    clean_markdown, clean_transcript, count_words, extract_topic, format_bytes,
    format_clock, highlight_html, parse_quiz, title_from_filename, transcript_paragraphs,
)

APP_LOGO = os.path.join(os.path.dirname(__file__), "Logo.jpg")
st.set_page_config(
    page_title="Sifra One", page_icon=APP_LOGO, layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_css()

MAX_HISTORY = 8
MODES = ["Edit", "Split", "Preview"]
PAGES = ("workspace", "transcription", "chat", "custom")
PAGE_LABELS = {
    "workspace": ":material/folder_open: Workspace",
    "transcription": ":material/mic: Transcription",
    "chat": ":material/forum: AI Chat",
    "custom": ":material/auto_awesome: Custom commands",
}
NAV_ITEMS = (
    ("workspace", "Workspace", ":material/folder_open:"),
    ("transcription", "Transcription", ":material/mic:"),
    ("chat", "AI Chat", ":material/forum:"),
    ("custom", "Custom commands", ":material/auto_awesome:"),
)
ALL_VIEWS = ("transcript", *TABS)
VIEW_META: dict[str, TabMeta] = {
    "transcript": TabMeta(
        "Transcript", "Transcript", "Canonical lecture transcript", "mic",
        "Lecture Transcript", "Verbatim speech",
    ),
    **TAB_META,
}
AUDIO_DIR = os.path.join(tempfile.gettempdir(), "sifra_audio")
GEMINI_FILE_LIMIT = int(1.9 * 1024 ** 3)  # Files API hard limit is 2 GB (ffmpeg compression avoids it)

# Dependency graph: editing a view makes the views derived from it out of date.
DOWNSTREAM = {
    "transcript": ("notes", "summary", "flashcards", "quizzes"),
    "notes": ("summary", "flashcards", "quizzes"),
}


# ============================================================== state helpers
def init_state() -> None:
    ss = st.session_state
    ss.pop("chat_history", None)
    ss.pop("ins_scope", None)
    or_models = get_openrouter_models()
    defaults = dict(
        page="workspace", page_nav="workspace",
        source_mode="media", text_source_input="", text_source_title="",
        is_video=False, video_name="", video_path="",
        file_name="", file_path="", file_size=0, file_hash="", file_ext="", mime="", audio_info=None,
        preview_path="", stage="empty", docs={"transcript": "", **{t: "" for t in TABS}}, originals={}, saved={},
        history={v: [] for v in ALL_VIEWS}, nonce={v: 0 for v in ALL_VIEWS}, touched=set(), stale=set(),
        topic="", active_tab="notes", approved=False, approved_at=None, saved_at=None,
        error=None, inline_error=None, failed_phase=None, rejected_hash="", toasts=[],
        from_cache=False, use_cache=cache_enabled(), auto_sync=True, uploader_nonce=0, seek=0,
        tab_sel="notes", mode="Split", tr_mode="Split", progress={},
        chat_messages=[],
        artifacts=[], custom_instruction="", custom_title="",
        custom_scope="Transcript + study materials",
        llm_provider=get_llm_provider(),
        openrouter_selected_model=or_models[0],
        openrouter_custom_model="",
        transcription_provider=get_transcription_provider(),
    )
    for k, v in defaults.items():
        ss.setdefault(k, v)
    # Backfill transcript keys if upgrading an active session
    for v in ALL_VIEWS:
        ss.history.setdefault(v, [])
        ss.nonce.setdefault(v, 0)


def apply_pending() -> None:
    """Widget-bound keys can only change before their widgets exist: queue late changes here."""
    ss = st.session_state
    pending = ss.pop("pending", None)
    if pending:
        ss.update(pending)


def toast(message: str, icon: str | None = None) -> None:
    st.session_state.toasts.append((message, icon))


def flush_toasts() -> None:
    ss = st.session_state
    for msg, icon in ss.toasts:
        st.toast(msg, icon=icon)
    ss.toasts = []


def reset_workspace(keep_file: bool = False) -> None:
    ss = st.session_state
    ss.update(stage="selected" if keep_file else "empty",
              docs={"transcript": "", **{t: "" for t in TABS}}, originals={}, saved={},
              history={v: [] for v in ALL_VIEWS}, nonce={v: 0 for v in ALL_VIEWS}, touched=set(), stale=set(),
              approved=False, approved_at=None, saved_at=None, error=None, inline_error=None, failed_phase=None,
              from_cache=False, active_tab="notes", progress={}, chat_messages=[],
              artifacts=[], custom_instruction="", custom_title="",
              pending={"tab_sel": "notes", "mode": "Split", "tr_mode": "Split", "seek": 0})
    if not keep_file:
        ss.update(file_name="", file_path="", file_size=0, file_hash="", file_ext="", mime="", audio_info=None,
                  is_video=False, video_name="", video_path="",
                  preview_path="", topic="", uploader_nonce=ss.uploader_nonce + 1)


def unsaved_tabs(include_transcript: bool = True) -> list[str]:
    ss = st.session_state
    views = ALL_VIEWS if include_transcript else TABS
    return [v for v in views if ss.docs[v] != ss.saved.get(v, ss.docs[v])]


def sync_editors() -> None:
    """Pull text-area edits into `docs` at the top of every run, so a click on Save / Approve /
    Refresh right after typing never sees stale text. Also keeps title + approval in step."""
    ss = st.session_state
    changed = False
    for view in ALL_VIEWS:
        key = f"edit_{view}_{ss.nonce[view]}"
        if key in ss and ss[key] != ss.docs[view]:
            ss.docs[view] = ss[key]
            ss.touched.add(view)
            changed = True
            if view == "transcript":
                ss.stale |= set(DOWNSTREAM["transcript"])
            elif view == "notes":  # the document title follows the notes heading immediately
                ss.topic = extract_topic(ss.docs["notes"], ss.docs["summary"], ss.topic)
    if changed and ss.approved:
        ss.approved, ss.approved_at = False, None
        toast("Approval cleared — save your edits and approve again before export.", ":material/edit:")
    if ss.get("tab_sel") not in TABS:
        ss.tab_sel = "notes"
    if ss.get("mode") is None:
        ss.mode = "Split"
    if ss.get("tr_mode") is None:
        ss.tr_mode = "Split"
    if ss.get("page_nav") not in PAGES:
        ss.page_nav = ss.get("page", "workspace")
    ss.page = ss.page_nav
    ss.active_tab = ss.tab_sel


def sync_artifact_edits() -> None:
    """Keep inline artefact edits in session state even before the teacher clicks Save."""
    ss = st.session_state
    for art in ss.get("artifacts", []):
        aid = art.get("id", "")
        title_key = f"artifact_title_{aid}"
        content_key = f"artifact_edit_{aid}"
        if title_key in ss and ss[title_key] != art.get("title", ""):
            art["title"] = ss[title_key]
        if content_key in ss and ss[content_key] != art.get("content", ""):
            art["content"] = ss[content_key]


def purge_old_audio(hours: int = 12) -> None:
    for f in glob.glob(os.path.join(AUDIO_DIR, "*")):
        try:
            if time.time() - os.path.getmtime(f) > hours * 3600:
                os.unlink(f)
        except OSError:
            pass


def on_upload() -> None:
    ss = st.session_state
    uploaded = ss.get(f"uploader_{ss.uploader_nonce}")
    if uploaded is not None:
        accept_upload(uploaded)


def accept_upload(uploaded) -> None:
    """Validate, stream the file to disk once (never keep GBs in session RAM), extract audio if
    video, and reset workspace."""
    ss = st.session_state
    name = uploaded.name
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    size = uploaded.size
    limit = get_max_audio_mb() * 1024 * 1024
    is_video = ext in VIDEO_EXTENSIONS
    problem = None
    if ext not in MEDIA_EXTENSIONS:
        problem = "Choose an audio (MP3, WAV, M4A, AAC) or video (MP4, MOV, MKV, WEBM, AVI, M4V) file."
    elif size == 0:
        problem = "This recording appears to be empty. Please choose another file."
    elif size > limit:
        problem = f"This recording is larger than {format_bytes(limit)}. Raise MAX_AUDIO_MB or choose a smaller file."
    elif is_video and not have_ffmpeg():
        problem = "Video files require ffmpeg installed on the server so Sifra One can extract the audio track."
    elif size > GEMINI_FILE_LIMIT and not have_ffmpeg():
        problem = "Files over 1.9 GB need ffmpeg installed on the server so Sifra One can compress them first."
    if problem:
        ss.inline_error = problem
        toast(problem, ":material/error:")
        return
    os.makedirs(AUDIO_DIR, exist_ok=True)
    purge_old_audio()
    tmp = os.path.join(AUDIO_DIR, f"upload_{os.getpid()}_{int(time.time() * 1000)}{ext}")
    with open(tmp, "wb") as fh:  # chunked copy: no giant bytes object
        buf = uploaded
        buf.seek(0)
        while chunk := buf.read(16 * 1024 * 1024):
            fh.write(chunk)
    digest = audio.sha256_file(tmp)
    if digest == ss.file_hash:
        os.unlink(tmp)
        return
    path = os.path.join(AUDIO_DIR, f"{digest[:24]}{ext}")
    os.replace(tmp, path)

    audio_path, audio_ext, audio_mime, audio_size = path, ext, MEDIA_MIME_BY_EXTENSION[ext], size
    video_path, video_name = "", ""
    if is_video:
        video_path, video_name = path, name
        try:
            audio_path = audio.extract_audio_from_video(video_path, digest, AUDIO_DIR)
            audio_ext = ".mp3"
            audio_mime = "audio/mpeg"
            audio_size = os.path.getsize(audio_path)
        except Exception as exc:
            ss.inline_error = str(exc)
            toast(ss.inline_error, ":material/error:")
            return

    had = bool(ss.file_hash)
    reset_workspace(keep_file=True)
    ss.update(
        source_mode="media",
        is_video=is_video, video_name=video_name, video_path=video_path,
        file_name=name, file_path=audio_path, file_size=audio_size, file_hash=digest,
        file_ext=audio_ext, inline_error=None, mime=audio_mime,
        topic=title_from_filename(name), stage="selected",
        audio_info=load_audio_info(digest, audio_path, audio_ext), preview_path="",
    )
    msg = (
        "Video audio extracted — check the preview, then prepare the material."
        if is_video else
        ("A new recording is ready — the previous draft was cleared." if had else
         "Recording added — check the preview, then prepare the material.")
    )
    toast(msg, ":material/movie:" if is_video else ":material/headphones:")


def apply_text_source(text: str, title: str = "") -> bool:
    """Use pasted or typed lecture text directly as the canonical transcript."""
    ss = st.session_state
    cleaned = clean_transcript(text)
    if len(cleaned) < 20:
        ss.inline_error = "Enter at least a couple of sentences (20+ characters) to prepare learning material."
        toast(ss.inline_error, ":material/error:")
        return False
    digest = audio.sha256(cleaned.encode("utf-8"))
    reset_workspace(keep_file=False)
    label = title.strip() or "Pasted lecture text"
    ss.update(
        source_mode="text",
        text_source_input=cleaned,
        text_source_title=title.strip(),
        file_name=label,
        file_path="",
        file_size=len(cleaned.encode("utf-8")),
        file_hash=digest,
        file_ext=".txt",
        mime="text/plain",
        audio_info=None,
        inline_error=None,
        topic=title.strip() or "Lecture notes",
        stage="verifying",
    )
    ss.docs["transcript"] = cleaned
    ss.originals["transcript"] = cleaned
    ss.saved["transcript"] = cleaned
    return True


@st.cache_data(show_spinner=False, max_entries=6)
def load_audio_info(_digest: str, path: str, ext: str):
    return audio.analyse_audio(path, ext)


@st.cache_data(show_spinner=False, max_entries=12)
def build_export(fmt: str, docs: tuple, topic: str, source: str, stamp: str) -> bytes:
    payload = ExportPayload(dict(docs), topic or "Lecture learning material", source or "Lecture recording",
                            True, datetime.fromisoformat(stamp))
    return {"pdf": export_pdf, "docx": export_docx, "md": export_markdown}[fmt](payload)


# ============================================================== engine / processing
def get_engine() -> SifraEngine:
    ss = st.session_state
    custom = (ss.get("openrouter_custom_model") or "").strip()
    selected = custom or ss.get("openrouter_selected_model") or get_openrouter_models()[0]
    or_models = tuple(dict.fromkeys([selected, *get_openrouter_models()]))
    return SifraEngine(
        EngineConfig(
            api_keys=get_api_keys(),
            models=get_models(),
            llm_provider=ss.get("llm_provider", get_llm_provider()),
            openrouter_api_key=get_openrouter_api_key(),
            openrouter_models=or_models,
            transcription_provider=ss.get("transcription_provider", get_transcription_provider()),
        )
    )


def begin_processing() -> None:
    ss = st.session_state
    ss.update(stage="verifying", approved=False, approved_at=None, error=None, inline_error=None,
              failed_phase=None, progress={})


def apply_materials(transcript: str, materials: dict[str, str], from_cache: bool,
                    saved: dict[str, str] | None = None,
                    artifacts: list[dict] | None = None) -> None:
    ss = st.session_state
    ai_docs = {
        "transcript": clean_transcript(transcript),
        "notes": clean_markdown(materials["notes"]),
        "summary": clean_markdown(materials["summary"]),
        "flashcards": clean_markdown(materials.get("flashcards", materials.get("revise", ""))),
        "quizzes": clean_markdown(materials.get("quizzes", materials.get("revise", ""))),
    }
    docs = {v: (saved or {}).get(v, ai_docs[v]) for v in ALL_VIEWS}
    ss.docs, ss.originals, ss.saved = docs, copy.deepcopy(ai_docs), copy.deepcopy(docs)
    ss.history = {v: [] for v in ALL_VIEWS}
    ss.nonce = {v: ss.nonce[v] + 1 for v in ALL_VIEWS}
    ss.touched, ss.stale = (set(v for v in ALL_VIEWS if docs[v] != ai_docs[v]), set())
    ss.artifacts = copy.deepcopy(artifacts or [])
    ss.topic = extract_topic(docs["notes"], docs["summary"], ss.topic or title_from_filename(ss.file_name))
    ss.update(active_tab="notes", approved=False, approved_at=None, stage="ready", from_cache=from_cache,
              saved_at=datetime.now().strftime("%H:%M") if saved else None,
              pending={"tab_sel": "notes", "mode": "Split", "seek": ss.seek})


def run_pipeline(engine: SifraEngine, pl_slot, ws_slot, hdr_slot, date_label: str) -> None:
    ss = st.session_state
    t0 = time.monotonic()
    done: set[str] = set()
    phase = "verify"
    text_only = ss.source_mode == "text" and not ss.file_path and len(ss.docs.get("transcript", "").strip()) >= 20

    def paint(stage: str, full: bool = True) -> None:
        ss.stage = stage
        if full:
            if pl_slot is not None:
                pl_slot.markdown(ui.pipeline(stage, False, None), unsafe_allow_html=True)
            hdr_slot.markdown(ui.header("Preparing material", "working", date_label), unsafe_allow_html=True)
        detail = ""
        prog = ss.progress
        if stage == "transcribing" and prog.get("total", 1) > 1:
            detail = f"Part {min(prog.get('done', 0) + 1, prog['total'])} of {prog['total']} · long recording split for speed"
        if ws_slot is not None:
            ws_slot.markdown(ui.processing_state(stage, time.monotonic() - t0, set(done), detail=detail),
                             unsafe_allow_html=True)

    try:
        paint("verifying")
        if not text_only and not engine.transcription_configured:
            raise SifraError("NOT_CONFIGURED", "Sifra One is not set up yet. Add GEMINI_API_KEY in the app "
                                               "secrets or environment, then try again.")
        if not engine.generation_configured:
            key_name = "OPENROUTER_API_KEY" if engine.llm_provider == "openrouter" else "GEMINI_API_KEY"
            raise SifraError("NOT_CONFIGURED", f"Sifra One is not set up yet. Add {key_name} in the app "
                                               "secrets or environment, then try again.")
        time.sleep(0.35)
        cached = cache.load(ss.file_hash) if ss.use_cache and ss.file_hash else None
        if cached and all(k in cached for k in ("transcript", "notes", "summary")):
            phase = "compose"
            paint("composing")
            time.sleep(0.5)
            apply_materials(cached["transcript"], cached, from_cache=True, saved=cached.get("saved"),
                            artifacts=cached.get("artifacts"))
        else:
            if text_only:
                transcript = ss.docs["transcript"]
            else:
                phase = "transcribe"
                paint("transcribing")
                progress = ss.progress = {"done": 0, "total": 1}
                dur = ss.audio_info.duration if ss.audio_info else None
                with ThreadPoolExecutor(max_workers=1) as pool:
                    fut = pool.submit(engine.transcribe, ss.file_path, ss.mime, ss.file_name, ss.file_ext, dur, progress)
                    while not fut.done():
                        paint("transcribing", full=False)
                        time.sleep(0.5)
                    transcript = fut.result()
                if len(transcript.strip()) < 20:
                    raise SifraError("EMPTY_RESPONSE", "No speech could be found in this recording.")
            phase = "compose"
            paint("composing")
            materials = engine.generate_materials(
                transcript,
                on_done=lambda s: (done.add(s), paint("composing", full=False)),
                poll=lambda: paint("composing", full=False),
            )
            if ss.use_cache and ss.file_hash:
                cache.save(ss.file_hash, {"transcript": transcript, **materials})
            apply_materials(transcript, materials, from_cache=False)
        toast("Learning material is ready — review each view, save, then approve it for export.", ":material/check_circle:")
    except Exception as exc:  # noqa: BLE001 - surfaced as a friendly message
        ss.update(stage="error", failed_phase=phase, error=friendly_error(exc))
        toast(ss.error, ":material/error:")
    st.rerun()


def _push_history(tab: str) -> None:
    ss = st.session_state
    hist = ss.history[tab]
    hist.append(ss.docs[tab])
    del hist[:-MAX_HISTORY]


def _install(tab: str, text: str) -> None:
    """Replace a view with freshly generated text (undoable) and mark it saved + up to date."""
    ss = st.session_state
    _push_history(tab)
    ss.docs[tab] = text
    ss.saved[tab] = text
    ss.nonce[tab] += 1
    ss.touched.discard(tab)
    ss.stale.discard(tab)
    if tab == "notes":
        ss.topic = extract_topic(text, ss.docs["summary"], ss.topic)


def regenerate(engine: SifraEngine, tab: str) -> None:
    ss = st.session_state
    try:
        with st.spinner(f"Refreshing {VIEW_META[tab].short.lower()}…"):
            if tab == "transcript":
                if not ss.file_path:
                    raise SifraError("AUDIO_UNREADABLE", "No audio or video recording is loaded to re-transcribe.")
                text = clean_transcript(engine.transcribe(
                    ss.file_path, ss.mime, ss.file_name, ss.file_ext,
                    ss.audio_info.duration if ss.audio_info else None, {}))
                if len(text) < 20:
                    raise SifraError("EMPTY_RESPONSE", "No speech could be found in this recording.")
            else:
                source = ss.docs["transcript"]
                if len(source.strip()) < 20:
                    raise SifraError("EMPTY_RESPONSE", "Add a little more transcript text before refreshing this section.")
                notes = ss.docs["notes"] if tab in ("summary", "flashcards", "quizzes") and "notes" in ss.touched else None
                text = clean_markdown(engine.generate_section(tab, source, notes))
    except Exception as exc:  # noqa: BLE001
        toast(friendly_error(exc), ":material/error:")
        return
    _install(tab, text)
    if tab == "transcript":
        ss.stale |= {d for d in DOWNSTREAM["transcript"]}
    elif tab == "notes":
        ss.stale |= {d for d in DOWNSTREAM["notes"] if d in ss.touched}
    ss.update(approved=False, approved_at=None)
    toast(f"{VIEW_META[tab].short} refreshed." + (" Other views can be updated from it." if tab == "transcript" else ""), ":material/refresh:")


def refresh_stale_views(engine: SifraEngine, include_touched: bool = False) -> None:
    """Refresh stale downstream views on explicit user request."""
    ss = st.session_state
    targets = [t for t in TABS if t in ss.stale and (include_touched or t not in ss.touched)]
    if not targets:
        return
    if len(ss.docs["transcript"].strip()) < 20:
        toast("Add a little more transcript text before refreshing materials.", ":material/error:")
        return
    try:
        with st.spinner("Refreshing out-of-date views…"):
            notes_src = ss.docs["notes"] if ("notes" in ss.touched and "notes" not in targets) else None
            jobs = {d: (ss.docs["transcript"], notes_src if d != "notes" else None) for d in targets}
            results = engine.generate_sections(jobs)
            for d, text in results.items():
                _install(d, clean_markdown(text))
        ss.update(approved=False, approved_at=None)
        toast(f"Refreshed {', '.join(VIEW_META[d].short for d in targets)}.", ":material/refresh:")
    except Exception as exc:  # noqa: BLE001
        toast(friendly_error(exc), ":material/error:")


def save_all(engine: SifraEngine) -> None:
    """Commit every edit, persist the draft, then propagate changes through the dependency graph:
    views the teacher has not hand-edited are regenerated in parallel; hand-edited ones are never
    overwritten - they are flagged 'out of date' instead."""
    ss = st.session_state
    changed = unsaved_tabs()
    if not changed:
        toast("Everything is already saved.", ":material/check:")
        return
    ss.saved = copy.deepcopy(ss.docs)
    ss.saved_at = datetime.now().strftime("%H:%M")
    if ss.use_cache and ss.file_hash:
        cache.merge(ss.file_hash, {"saved": ss.docs})
    down = {d for t in changed for d in DOWNSTREAM.get(t, ())} - set(changed)
    auto = sorted(d for d in down if d not in ss.touched)
    manual = {d for d in down if d in ss.touched}
    ss.stale |= manual
    names = ", ".join(VIEW_META[t].short for t in changed)
    if auto and ss.auto_sync and engine.generation_configured and len(ss.docs["transcript"].strip()) >= 20:
        try:
            with st.status("Updating related views from your edits…", expanded=False) as status:
                # Summary/revise lean on the teacher's notes whenever the teacher authored them.
                notes_src = ss.docs["notes"] if ("notes" in ss.touched and "notes" not in auto) else None
                jobs = {d: (ss.docs["transcript"], notes_src if d != "notes" else None) for d in auto}
                results = engine.generate_sections(jobs)
                for d, text in results.items():
                    _install(d, clean_markdown(text))
                status.update(label=f"Updated {', '.join(VIEW_META[d].short for d in auto)}", state="complete")
            toast(f"Saved {names}. Updated {', '.join(VIEW_META[d].short for d in auto)} to match "
                  "(undo from History).", ":material/save:")
        except Exception as exc:  # noqa: BLE001
            ss.stale |= set(auto)
            toast(f"Saved {names}, but related views could not be updated: {friendly_error(exc)}", ":material/error:")
    else:
        ss.stale |= set(auto)
        suffix = " Related views are marked out of date." if (auto or manual) else ""
        toast(f"Saved {names}.{suffix}", ":material/save:")
    ss.update(approved=False, approved_at=None)


def restore(tab: str, source: str) -> None:
    ss = st.session_state
    if source == "undo" and ss.history[tab]:
        ss.docs[tab] = ss.history[tab].pop()
    elif source == "original" and tab in ss.originals:
        _push_history(tab)
        ss.docs[tab] = ss.originals[tab]
    else:
        return
    ss.nonce[tab] += 1
    ss.touched.add(tab)
    if tab == "transcript":
        ss.stale |= set(DOWNSTREAM["transcript"])
    elif tab == "notes":
        ss.topic = extract_topic(ss.docs["notes"], ss.docs["summary"], ss.topic)
    ss.update(approved=False, approved_at=None)
    toast(f"{VIEW_META[tab].short} restored — save to keep it.", ":material/undo:")


def approve() -> None:
    ss = st.session_state
    if ss.stage != "ready":
        return
    if unsaved_tabs():  # approval implies save
        ss.saved = copy.deepcopy(ss.docs)
        ss.saved_at = datetime.now().strftime("%H:%M")
        if ss.use_cache and ss.file_hash:
            cache.merge(ss.file_hash, {"saved": ss.docs})
    ss.update(approved=True, approved_at=datetime.now().isoformat(timespec="seconds"), mode="Preview")
    msg = "Approved for export — this workspace now carries your teacher review mark."
    if ss.stale:
        msg += " Note: some views are still marked out of date."
    toast(msg, ":material/verified_user:")


# ============================================================== views
def player_source() -> str | None:
    """Big files get a light 32 kbps preview so the browser player stays responsive."""
    ss = st.session_state
    if ss.is_video or ss.file_size < 120 * 1024 * 1024:
        return ss.file_path
    if not ss.preview_path and have_ffmpeg():
        ss.preview_path = audio.make_preview(ss.file_path, ss.file_hash, AUDIO_DIR) or ""
    return ss.preview_path or None


@st.fragment
def audio_panel() -> None:
    """Player + waveform live in a fragment: seeking only reruns this block, not the whole app."""
    ss = st.session_state
    info = ss.audio_info
    dur = info.duration if info else None
    chips = [ss.file_ext.upper().lstrip('.'), format_bytes(ss.file_size)]
    if dur:
        chips.insert(1, format_clock(dur))
    if info and info.bitrate_kbps:
        chips.append(f"{info.bitrate_kbps} kbps")
    st.markdown(
        f'<div class="eyebrow" style="margin:.6rem 0 .3rem">Preview · {ui.esc(title_from_filename(ss.file_name))}</div>'
        f'<div class="audio-chips">{"".join(f"<span class=chip>{ui.esc(c)}</span>" for c in chips)}</div>',
        unsafe_allow_html=True)
    start = 0
    if dur and dur > 2:
        start = st.slider("Jump to", 0, int(dur), key="seek", label_visibility="collapsed",
                          format="%d s", disabled=ss.stage in ("verifying", "transcribing", "composing"))
    if info and info.peaks is not None:
        st.plotly_chart(ui.waveform_figure(info.peaks, (start / dur) if dur else 0.0), width="stretch",
                        config={"displayModeBar": False, "staticPlot": True}, key="wave")
    if dur:
        st.caption(f"{format_clock(start)} / {format_clock(dur)}")
    src = player_source()
    if src:
        st.audio(src, format=ss.mime if src == ss.file_path else "audio/mpeg", start_time=int(start))
    else:
        st.caption("Playback preview is skipped for very large files (install ffmpeg to enable it).")


def media_or_text_ingest(engine: SifraEngine, key_prefix: str = "") -> None:
    """Shared source ingest: Audio/Video upload (with FFmpeg extraction) or direct Text input."""
    ss = st.session_state
    busy = ss.stage in ("verifying", "transcribing", "composing")
    mode_labels = {"media": ":material/headphones: Audio / Video", "text": ":material/notes: Text input"}
    src_key = f"{key_prefix}src_mode_sel"
    ss.setdefault(src_key, ss.source_mode)
    src_mode = st.segmented_control(
        "Source type",
        ["media", "text"],
        key=src_key,
        format_func=lambda m: mode_labels[m],
        label_visibility="collapsed",
        disabled=busy,
    )
    if src_mode and src_mode != ss.source_mode:
        ss.source_mode = src_mode

    if ss.source_mode == "text":
        def text_source_form() -> None:
            title_val = st.text_input(
                "Lecture title (optional)",
                value=ss.text_source_title,
                key=f"{key_prefix}text_title",
                placeholder="e.g. Photosynthesis — Lecture 04",
                disabled=busy,
            )
            text_val = st.text_area(
                "Lecture transcript or notes",
                value=ss.text_source_input,
                key=f"{key_prefix}text_body",
                height=220,
                placeholder="Paste or type a lecture transcript here to generate notes, summary, flashcards, and quizzes…",
                disabled=busy,
            )
            if ss.inline_error:
                st.markdown(f'<div class="note">{ui.icon("alert", 13)}<div>{ui.esc(ss.inline_error)}</div></div>',
                            unsafe_allow_html=True)
            if not engine.generation_configured:
                key_name = "OPENROUTER_API_KEY" if engine.llm_provider == "openrouter" else "GEMINI_API_KEY"
                st.markdown(f'<div class="note info">{ui.icon("info", 13)}<div>Add <code>{key_name}</code> to '
                            '<code>.streamlit/secrets.toml</code> (or the environment) to enable preparation.</div></div>',
                            unsafe_allow_html=True)
            if st.button(":material/auto_awesome: Prepare from text", type="primary", width="stretch",
                         key=f"{key_prefix}prepare_text", disabled=busy):
                if apply_text_source(text_val, title_val):
                    st.rerun()

        if ss.stage == "ready":
            title = ss.text_source_title.strip() or "Pasted lecture text"
            words = count_words(ss.docs.get("transcript", ""))
            st.markdown(f'<div class="note ok">{ui.icon("check-circle", 13)}<div><b>Text source prepared</b> · '
                        f'{ui.esc(title)}<br>{words:,} words ready for review. Use the expander below to start over.</div></div>',
                        unsafe_allow_html=True)
            with st.expander("Replace text source"):
                text_source_form()
        else:
            text_source_form()
        return

    st.markdown('<div class="ftypes">' + "".join(
        f'<span class="ftype">{e.lstrip(".").upper()}</span>' for e in MEDIA_EXTENSIONS) + "</div>",
        unsafe_allow_html=True)
    st.file_uploader(
        "Lecture recording", type=[e.lstrip(".") for e in MEDIA_EXTENSIONS],
        label_visibility="collapsed", disabled=busy, key=f"{key_prefix}uploader_{ss.uploader_nonce}",
        help=f"Audio (MP3, WAV, M4A, AAC) or Video (MP4, MOV, MKV, WEBM, AVI, M4V) · up to {format_bytes(get_max_audio_mb() * 1024 * 1024)}",
        on_change=lambda: accept_upload(ss.get(f"{key_prefix}uploader_{ss.uploader_nonce}"))
        if ss.get(f"{key_prefix}uploader_{ss.uploader_nonce}") is not None else None,
    )
    if ss.inline_error:
        st.markdown(f'<div class="note">{ui.icon("alert", 13)}<div>{ui.esc(ss.inline_error)}</div></div>',
                    unsafe_allow_html=True)
    if not engine.transcription_configured or not engine.generation_configured:
        missing = []
        if not engine.transcription_configured:
            missing.append("<code>GEMINI_API_KEY</code> (transcription)")
        if not engine.generation_configured:
            missing.append("<code>OPENROUTER_API_KEY</code>" if engine.llm_provider == "openrouter" else "<code>GEMINI_API_KEY</code>")
        st.markdown(
            f'<div class="note info">{ui.icon("info", 13)}<div>Sifra One is not connected yet. Add {" and ".join(dict.fromkeys(missing))} to '
            '<code>.streamlit/secrets.toml</code> (or the environment) to enable preparation.</div></div>',
            unsafe_allow_html=True,
        )
    if ss.file_path:
        if ss.is_video and ss.video_name:
            st.markdown(
                f'<div class="note ok">{ui.icon("film", 13)}<div><b>Video audio extracted</b> · '
                f'{ui.esc(ss.video_name)} converted to speech audio via FFmpeg.</div></div>',
                unsafe_allow_html=True,
            )
        audio_panel()
    if ss.stage == "ready":
        st.markdown(f'<div class="note ok">{ui.icon("check-circle", 13)}<div><b>Learning material prepared</b>' +
                    (' · restored from your saved draft' if ss.from_cache else '') +
                    '<br>Continue with review in the workspace.</div></div>', unsafe_allow_html=True)
    else:
        label = (":material/hourglass_top: Preparing the learning material…" if busy else
                 (":material/refresh: Try preparing again" if ss.stage == "error"
                  else ":material/auto_awesome: Prepare learning material"))
        st.button(label, type="primary", width="stretch", key=f"{key_prefix}prepare",
                  disabled=(not ss.file_path) or busy, on_click=begin_processing)


def ingest_panel(engine: SifraEngine) -> tuple:
    ss = st.session_state
    with st.container(key="ingest"):
        st.markdown(ui.h(f"""<div style="padding:.15rem .15rem 0">
          <div style="display:flex;justify-content:space-between;align-items:center">
          <span class="eyebrow">01 / Source recording</span>
          {'<span class="chip ok">' + ui.icon("check", 11) + ' File ready</span>' if ss.file_path else ''}</div>
          <div class="h-card">Bring in a lecture.</div>
          <p class="p-muted">Upload audio or video — FFmpeg extracts the video audio track — or switch to text. Sifra One prepares the first draft for your review.</p></div>"""),
                    unsafe_allow_html=True)
        media_or_text_ingest(engine, key_prefix="")
        st.markdown('<div class="tiny" style="text-align:center;margin:.3rem 0 .4rem">Four review-ready views. '
                    'No changes are published automatically.</div>', unsafe_allow_html=True)
    with st.container(key="pipeline"):
        pl_slot = st.empty()
        pl_slot.markdown(ui.pipeline(ss.stage, ss.approved, ss.failed_phase), unsafe_allow_html=True)
    with st.popover(":material/info: Sifra One's approach", width="stretch"):
        st.markdown(ui.approach(), unsafe_allow_html=True)
    return (pl_slot,)


def render_preview(tab: str) -> None:
    ss = st.session_state
    text = ss.docs[tab]
    with st.container(key="docview"):
        if tab == "transcript":
            q = st.text_input("Find in transcript", key="tq", placeholder="Search the transcript…",
                              label_visibility="collapsed")
            body, n = highlight_html(transcript_paragraphs(text), q.strip())
            if q.strip():
                st.caption(f"{n} match{'es' if n != 1 else ''}")
            st.markdown(f'<div class="doc">{body}</div>', unsafe_allow_html=True)
        else:
            st.markdown(text)


def render_quiz_preview() -> None:
    """Render an interactive MCQ quiz when the generated Markdown can be parsed.

    The document stays plain Markdown (so editing/export are unchanged); this is only a richer
    Preview surface with immediate feedback and explanations.
    """
    ss = st.session_state
    text = ss.docs.get("quizzes", "")
    questions = parse_quiz(text)
    if not questions:
        st.markdown(text)
        st.caption("This quiz could not be parsed into multiple-choice questions. "
                   "Use Edit to adjust it, or refresh the view.")
        return

    signature = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    answered = correct = 0
    for qi, q in enumerate(questions):
        key = f"quiz_{signature}_{qi}"
        selected = ss.get(key)
        if selected:
            answered += 1
            if str(selected)[:1].upper() == q["answer"]:
                correct += 1

    c_info, c_reset = st.columns([4, 1.2], vertical_alignment="center")
    with c_info:
        st.markdown(
            f'<div class="quiz-meter"><span><b>{len(questions)}</b> questions</span>'
            f'<span>{answered}/{len(questions)} answered · <b>{correct}</b> correct</span></div>',
            unsafe_allow_html=True,
        )
    with c_reset:
        if st.button("Reset", key=f"quiz_reset_{signature}", width="stretch",
                     disabled=answered == 0, help="Clear every selected answer"):
            for qi in range(len(questions)):
                ss.pop(f"quiz_{signature}_{qi}", None)
            st.rerun()

    for qi, q in enumerate(questions):
        key = f"quiz_{signature}_{qi}"
        st.markdown(
            f'<div class="quiz-q"><span class="quiz-num">{q["number"]}</span>'
            f'<span>{ui.esc(str(q["question"]))}</span></div>',
            unsafe_allow_html=True,
        )
        labels = [f'{o["letter"]}) {o["text"]}' for o in q["options"]]
        selected = st.radio(
            f"Question {q['number']}", labels, index=None, key=key,
            label_visibility="collapsed",
        )
        if selected:
            letter = str(selected)[:1].upper()
            options = {o["letter"]: o["text"] for o in q["options"]}
            answer = q["answer"]
            explanation = str(q.get("explanation") or "").strip()
            if letter == answer:
                st.markdown(
                    f'<div class="quiz-feedback ok">{ui.icon("check-circle", 14)}<div>'
                    f'<b>Correct.</b> {ui.esc(options.get(answer, ""))}'
                    f'{(" " + ui.esc(explanation)) if explanation else ""}</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="quiz-feedback err">{ui.icon("alert", 14)}<div>'
                    f'<b>Not quite — the correct answer is {answer}) {ui.esc(options.get(answer, ""))}.</b>'
                    f'{(" " + ui.esc(explanation)) if explanation else ""}</div></div>',
                    unsafe_allow_html=True,
                )
        st.markdown('<div style="height:.35rem"></div>', unsafe_allow_html=True)


def render_editor(tab: str) -> None:
    ss = st.session_state
    st.text_area(
        f"Edit {VIEW_META[tab].short}", value=ss.docs[tab], key=f"edit_{tab}_{ss.nonce[tab]}",
        height=520, label_visibility="collapsed",
        placeholder=f"Begin editing the {VIEW_META[tab].short.lower()} here…",
        help="Click outside the box (or press Ctrl+Enter) to apply, then press Save.",
    )


def workspace_toolbar(engine: SifraEngine, ready: bool, pending: list[str]) -> None:
    """Unified document toolbar: view tabs, mode toggle, and compact actions."""
    ss = st.session_state
    tab = ss.active_tab
    editable = tab in TABS

    def tab_label(t: str) -> str:
        return TAB_META[t].label

    with st.container(key="doctoolbar"):
        c_tabs, c_mode, c_act = st.columns([4.2, 3.1, 4.7], gap="medium", vertical_alignment="center")
        with c_tabs:
            st.segmented_control("View", TABS, key="tab_sel", label_visibility="collapsed",
                                 disabled=not ready, format_func=tab_label)
        with c_mode:
            st.segmented_control("Mode", MODES, key="mode", label_visibility="collapsed",
                                 disabled=not ready or not editable)
        with c_act:
            a_save, a_ref, a_hist, a_app, a_exp = st.columns(
                [1.3, 0.8, 0.8, 1.65, 0.8], gap="small", vertical_alignment="center")
            with a_save:
                save_label = "Save" if pending or not ready else "Saved"
                if st.button(save_label, key="save", type="primary" if pending else "secondary",
                             width="stretch", disabled=not ready or not pending,
                             help="Saves every view and updates the views that depend on what you changed."):
                    save_all(engine)
                    st.rerun()
            with a_ref:
                if st.button(":material/refresh:", key="refresh", width="stretch",
                             help="Generate a fresh version of this view. You can undo it.",
                             disabled=not ready or not editable):
                    regenerate(engine, tab)
                    st.rerun()
            with a_hist:
                with st.popover(":material/history:", width="stretch", disabled=not ready or not editable,
                                help="Restore an earlier draft"):
                    n = len(ss.history.get(tab, []))
                    if st.button(f"Undo last change ({n})", key="undo", disabled=n == 0, width="stretch"):
                        restore(tab, "undo"); st.rerun()
                    if st.button("Reset to first draft", key="orig", disabled=tab not in ss.originals
                                 or ss.docs[tab] == ss.originals.get(tab), width="stretch"):
                        restore(tab, "original"); st.rerun()
            with a_app:
                if ss.approved:
                    st.button("Approved", key="approve_done", width="stretch", disabled=True)
                else:
                    st.button("Approve", key="approve", width="stretch",
                              disabled=not ready, on_click=approve)
            with a_exp:
                with st.popover(":material/download:", width="stretch", disabled=not (ready and ss.approved),
                                help="Export the approved document"):
                    # Streamlit still executes the body of a disabled popover, so gate the build explicitly.
                    if ready and ss.approved and ss.approved_at:
                        stem = file_stem(ss.topic or "learning material",
                                         datetime.fromisoformat(ss.approved_at))
                        docs_t = tuple(sorted(ss.docs.items()))
                        for fmt, label, mime, ext in (
                            ("pdf", ":material/picture_as_pdf: PDF document", "application/pdf", "pdf"),
                            ("docx", ":material/description: Word document",
                             "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "docx"),
                            ("md", ":material/notes: Markdown", "text/markdown", "md"),
                        ):
                            st.download_button(label, build_export(fmt, docs_t, ss.topic, ss.file_name,
                                                                   ss.approved_at),
                                               file_name=f"{stem}.{ext}", mime=mime, width="stretch",
                                               on_click="ignore", key=f"dl_{fmt}")


def workspace_panel(engine: SifraEngine):
    ss = st.session_state
    ready = ss.stage == "ready"
    busy = ss.stage in ("verifying", "transcribing", "composing")
    tab = ss.active_tab
    pending = unsaved_tabs()
    with st.container(key="workspace"):
        words = count_words(ss.docs[tab])
        if ss.approved:
            chip = f'<span class="chip ok">{ui.icon("shield", 11)} Teacher approved</span>'
        elif busy:
            chip = f'<span class="chip warn">{ui.icon("clock", 11)} In preparation</span>'
        elif ready and pending:
            chip = f'<span class="chip warn">{len(pending)} unsaved</span>'
        elif ready:
            chip = (f'<span class="chip ok">{ui.icon("check", 11)} Saved</span>' if ss.saved_at
                    else '<span class="chip">Draft · awaiting review</span>')
        else:
            chip = '<span class="chip">Not started</span>'
        meta = ""
        if ready:
            meta = (f'<i></i><span>{words:,} words</span><i></i>'
                    f'<span>{max(1, -(-words // 220)) if words else 0} min read</span>')
            if ss.saved_at:
                meta += f'<i></i><span>Saved {ss.saved_at}</span>'
        st.markdown(ui.h(f"""<div style="padding:.15rem .15rem 0;display:flex;justify-content:space-between;gap:1rem">
          <div style="min-width:0;flex:1"><div class="eyebrow">02 / Your materials</div>
          <div class="ws-title">{ui.esc(ss.topic) or 'Learning space'}</div>
          <div class="ws-meta"><span>{ui.esc(ss.file_name) or 'Awaiting a recording'}</span>{meta}</div></div>
          <div style="padding-top:.15rem">{chip}</div></div>"""), unsafe_allow_html=True)

        if ready:
            workspace_toolbar(engine, ready, pending)

        slot = st.empty()
        if ready:
            with slot.container():
                meta_t = TAB_META[tab]
                st.markdown(f'<div class="tabcap"><div><span class="dot"></span>{meta_t.description}</div>'
                            f'<span class="r">{words:,} words · {ss.mode}</span></div>', unsafe_allow_html=True)
                if tab in ss.stale:
                    c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
                    c1.markdown(f'<div class="note">{ui.icon("alert", 13)}<div><b>This view is out of date.</b> '
                                'You edited something it was built from, and you have also edited this view yourself, '
                                'so Sifra One left it untouched. Refresh it when ready.</div></div>', unsafe_allow_html=True)
                    if c2.button("Update now", key="refresh_stale", width="stretch"):
                        regenerate(engine, tab); st.rerun()
                mode = ss.mode or "Split"
                if mode == "Edit":
                    render_editor(tab)
                elif mode == "Preview":
                    render_quiz_preview() if tab == "quizzes" else render_preview(tab)
                else:
                    left, right = st.columns(2, gap="medium")
                    with left:
                        render_editor(tab)
                    with right:
                        render_quiz_preview() if tab == "quizzes" else render_preview(tab)
                st.markdown(f'<div class="doc-end">End of {meta_t.short.lower()}</div>', unsafe_allow_html=True)
        elif busy:
            pass  # filled live by run_pipeline
        else:
            slot.markdown(ui.empty_state(ss.stage != "empty", ss.error), unsafe_allow_html=True)
    return slot


def provider_settings_popover(engine: SifraEngine) -> None:
    ss = st.session_state
    active_label = "OpenRouter" if ss.llm_provider == "openrouter" else "Gemini"
    with st.popover(f":material/tune: Providers · {active_label}", width="stretch"):
        st.markdown('<div class="eyebrow">Generation & Chat Provider</div>', unsafe_allow_html=True)
        provider = st.radio(
            "Chat & material generation provider",
            options=["gemini", "openrouter"],
            index=0 if ss.llm_provider == "gemini" else 1,
            format_func=lambda p: "Gemini (GEMINI_API_KEY)" if p == "gemini" else "OpenRouter (OPENROUTER_API_KEY)",
            key="provider_radio",
        )
        if provider != ss.llm_provider:
            ss.llm_provider = provider
        if ss.llm_provider == "openrouter":
            or_models = list(dict.fromkeys([*get_openrouter_models(), *OPENROUTER_DEFAULT_MODELS]))
            idx = or_models.index(ss.openrouter_selected_model) if ss.openrouter_selected_model in or_models else 0
            ss.openrouter_selected_model = st.selectbox(
                "OpenRouter model",
                options=or_models,
                index=idx,
                key="or_model_select",
            )
            ss.openrouter_custom_model = st.text_input(
                "Or custom OpenRouter model ID",
                value=ss.openrouter_custom_model,
                placeholder="e.g. meta-llama/llama-3.3-70b-instruct:free",
                key="or_model_custom",
            )
            key_ok = bool(get_openrouter_api_key())
            st.caption("Key status: " + ("Configured in secrets/env" if key_ok else "Missing OPENROUTER_API_KEY"))
            st.markdown(
                '<div class="note info">' + ui.icon("info", 13) + '<div>OpenRouter free-tier model availability, rate limits, '
                'and pricing can change. Confirm current terms on OpenRouter before relying on a model.</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption(f"Models: {', '.join(get_models())}")
            st.caption("Key status: " + ("Configured in secrets/env" if engine.keys else "Missing GEMINI_API_KEY"))

        st.divider()
        st.markdown('<div class="eyebrow">Transcription Provider (Separate)</div>', unsafe_allow_html=True)
        st.caption("Audio & video transcription uses Gemini (GEMINI_API_KEY) + FFmpeg.")
        st.caption(
            "Status: " + ("Ready" if engine.transcription_configured else "Missing GEMINI_API_KEY")
        )
        st.checkbox(
            "Auto-refresh untouched views on Save",
            key="auto_sync",
        )


def transcription_page(engine: SifraEngine) -> None:
    ss = st.session_state
    ready = ss.stage == "ready"
    tr_text = ss.docs.get("transcript", "")
    tr_words = count_words(tr_text)
    pending = unsaved_tabs()
    tr_unsaved = "transcript" in pending

    left, right = st.columns([32, 68], gap="medium")
    with right:
        with st.container(key="tr_right"):
            if tr_unsaved:
                chip = f'<span class="chip warn">{len(pending)} unsaved</span>'
            elif ss.stale:
                chip = f'<span class="chip warn">{len(ss.stale)} view(s) out of date</span>'
            elif tr_text:
                chip = f'<span class="chip ok">{ui.icon("check", 11)} Canonical transcript</span>'
            else:
                chip = '<span class="chip">Awaiting transcript</span>'

            st.markdown(ui.h(f"""<div style="padding:.35rem .15rem 0;display:flex;justify-content:space-between;gap:1rem">
              <div style="min-width:0;flex:1"><div class="eyebrow">Canonical transcript</div>
              <div class="ws-title">{ui.esc(ss.topic) or 'Lecture transcription'}</div>
              <div class="ws-meta"><span>{ui.esc(ss.file_name) or 'No source loaded'}</span>
              <i></i><span>{tr_words:,} words</span></div></div>
              <div style="padding-top:.2rem">{chip}</div></div>"""), unsafe_allow_html=True)

            if tr_text:
                st.markdown(
                    '<div class="tabcap"><div><span class="dot"></span>Single canonical transcript · '
                    'edits propagate to dependent materials</div>'
                    f'<span class="r">{tr_words:,} words · {ss.tr_mode}</span></div>',
                    unsafe_allow_html=True,
                )
                mode = ss.tr_mode or "Split"
                if mode == "Edit":
                    render_editor("transcript")
                elif mode == "Preview":
                    render_preview("transcript")
                else:
                    c_ed, c_pr = st.columns(2, gap="medium")
                    with c_ed:
                        render_editor("transcript")
                    with c_pr:
                        render_preview("transcript")

                if ss.stale:
                    stale_names = ", ".join(VIEW_META[t].short for t in TABS if t in ss.stale)
                    c1, c2 = st.columns([3.8, 1.5], vertical_alignment="center")
                    c1.markdown(
                        f'<div class="note">{ui.icon("alert", 13)}<div><b>Dependent views out of date:</b> '
                        f'{ui.esc(stale_names)}. Save to auto-refresh untouched views, or refresh manually '
                        f'(hand-edited views are preserved).</div></div>',
                        unsafe_allow_html=True,
                    )
                    if c2.button("Refresh stale", key="tr_refresh_stale", width="stretch"):
                        refresh_stale_views(engine, include_touched=False)
                        st.rerun()
            else:
                st.markdown(ui.h(f"""<div class="empty"><div class="empty-card">
                  <div class="empty-head"><span class="eyebrow">Transcription studio</span>
                  <span class="chip">{ui.icon("mic", 11)} Canonical source</span></div>
                  <div class="empty-title">Audio, video, or direct text.</div>
                  <p class="empty-lead">Upload an audio or video lecture on the left (FFmpeg extracts video audio
                  automatically), or paste a transcript to populate the canonical transcript.</p>
                  <div class="empty-foot">{ui.icon("check", 12)}
                  One canonical transcript powers all study materials</div></div></div>"""),
                    unsafe_allow_html=True,
                )

            if tr_text:
                st.divider()
                c_m, c_s, c_r, c_h = st.columns([2.4, 1.4, 1.4, 1.3], gap="small", vertical_alignment="center")
                with c_m:
                    st.segmented_control("Mode", MODES, key="tr_mode", label_visibility="collapsed")
                with c_s:
                    s_lbl = (f":material/save: Save & Sync ({len(pending)})" if pending
                             else ":material/check: Saved")
                    if st.button(s_lbl, key="tr_save", type="primary", width="stretch", disabled=not pending):
                        save_all(engine)
                        st.rerun()
                with c_r:
                    if st.button(":material/refresh: Re-transcribe", key="tr_regen", width="stretch",
                                 disabled=not (ready and ss.file_path)):
                        regenerate(engine, "transcript")
                        st.rerun()
                with c_h:
                    with st.popover(":material/history: History", width="stretch"):
                        n = len(ss.history.get("transcript", []))
                        if st.button(f"Undo ({n})", key="tr_undo", disabled=n == 0, width="stretch"):
                            restore("transcript", "undo"); st.rerun()
                        if st.button("Reset to first draft", key="tr_orig",
                                     disabled="transcript" not in ss.originals or tr_text == ss.originals.get("transcript"),
                                     width="stretch"):
                            restore("transcript", "original"); st.rerun()

        tr_ws_slot = st.empty()
    with left:
        with st.container(key="tr_left"):
            st.markdown(ui.h("""<div style="padding:.35rem .15rem 0">
              <div class="eyebrow">Source input</div>
              <div class="h-card" style="font-size:19px">Audio, video, or text.</div>
              <p class="p-muted">Video files are converted to speech audio with FFmpeg before entering the transcription pipeline.</p></div>"""),
                        unsafe_allow_html=True)
            media_or_text_ingest(engine, key_prefix="tr_")
        with st.container(key="pipeline"):
            tr_pl_slot = st.empty()
            tr_pl_slot.markdown(ui.pipeline(ss.stage, ss.approved, ss.failed_phase), unsafe_allow_html=True)

    if ss.stage == "verifying":
        date_label = datetime.now().strftime("%a, %d %b")
        run_pipeline(engine, tr_pl_slot, tr_ws_slot, st.empty(), date_label)


def build_chat_context() -> str:
    ss = st.session_state
    parts = [f"Lecture topic: {ss.topic or 'Untitled lecture'}"]
    if ss.docs.get("transcript", "").strip():
        parts.append(f"=== CANONICAL TRANSCRIPT ===\n{ss.docs['transcript'].strip()}")
    for t in TABS:
        content = ss.docs.get(t, "").strip()
        if content:
            flags = []
            if t in ss.touched:
                flags.append("teacher-edited")
            if t in ss.stale:
                flags.append("marked out-of-date")
            suffix = f" ({', '.join(flags)})" if flags else ""
            parts.append(f"=== {VIEW_META[t].export_label.upper()}{suffix} ===\n{content}")
    return "\n\n".join(parts)


def resolve_chat_command(user_text: str) -> str:
    stripped = user_text.strip()
    if not stripped.startswith("/"):
        return stripped
    cmd_word, _, rest = stripped.partition(" ")
    cmd_word = cmd_word.lower()
    for item in CHAT_COMMANDS:
        if item["cmd"] == cmd_word:
            base = item["prompt"]
            return f"{base}\n\nAdditional teacher focus: {rest.strip()}" if rest.strip() else base
    return stripped


def _send_chat_turn(engine: SifraEngine, prompt_text: str, display_text: str | None = None,
                    show_stream: bool = True) -> None:
    ss = st.session_state
    shown = display_text or prompt_text
    ss.chat_messages.append({"role": "user", "content": shown})
    api_messages = [*ss.chat_messages[:-1], {"role": "user", "content": prompt_text}]
    try:
        if show_stream:
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(shown)
            with st.chat_message("assistant", avatar=":material/auto_awesome:"):
                reply = st.write_stream(engine.stream_chat(api_messages, build_chat_context()))
            reply = "".join(reply) if isinstance(reply, list) else str(reply or "")
        else:
            with st.spinner("Thinking with the lecture context…"):
                reply = "".join(engine.stream_chat(api_messages, build_chat_context()))
        reply = reply.strip()
        if not reply:
            raise SifraError("EMPTY_RESPONSE", "The assistant returned an empty reply. Please try again.")
        ss.chat_messages.append({"role": "assistant", "content": reply})
    except Exception as exc:  # noqa: BLE001
        err = friendly_error(exc)
        if show_stream:
            with st.chat_message("assistant", avatar=":material/error:"):
                st.markdown(f"**Error:** {err}")
        ss.chat_messages.append({"role": "assistant", "content": f"**Error:** {err}"})
        toast(err, ":material/error:")


# ============================================================== custom commands
CUSTOM_SCOPES = ("Transcript + study materials", "Transcript only", "Notes only")


def build_custom_context(scope: str) -> str:
    ss = st.session_state
    parts = [f"Lecture topic: {ss.topic or 'Untitled lecture'}"]
    transcript = ss.docs.get("transcript", "").strip()
    if scope != "Notes only" and transcript:
        parts.append(f"=== CANONICAL TRANSCRIPT ===\n{transcript}")
    if scope == "Notes only":
        notes = ss.docs.get("notes", "").strip()
        if notes:
            parts.append(f"=== STRUCTURED LECTURE NOTES ===\n{notes}")
    elif scope == "Transcript + study materials":
        for t in TABS:
            content = ss.docs.get(t, "").strip()
            if content:
                parts.append(f"=== {VIEW_META[t].export_label.upper()} ===\n{content}")
    return "\n\n".join(parts)


def _persist_artifacts() -> None:
    ss = st.session_state
    if ss.use_cache and ss.file_hash:
        cache.merge(ss.file_hash, {"artifacts": ss.artifacts})


def artifacts_markdown() -> str:
    ss = st.session_state
    lines = [f"# {ss.topic or 'Lecture'} — Custom artefacts", ""]
    for art in ss.artifacts:
        lines += [f"## {art.get('title') or 'Untitled artefact'}", "",
                  f"*Instruction: {art.get('instruction', '')}*", "", art.get("content", ""), ""]
    return "\n".join(lines)


def run_custom_command(engine: SifraEngine, instruction: str, title: str = "",
                       scope: str | None = None) -> bool:
    ss = st.session_state
    instruction = (instruction or "").strip()
    if not instruction:
        toast("Write an instruction for the custom command first.", ":material/edit:")
        return False
    if not (ss.docs.get("transcript", "").strip() or ss.docs.get("notes", "").strip()):
        toast("Load a lecture or article first — custom commands need source material.", ":material/error:")
        return False
    if not engine.generation_configured:
        key_name = "OPENROUTER_API_KEY" if engine.llm_provider == "openrouter" else "GEMINI_API_KEY"
        toast(f"Add {key_name} in secrets or environment before running custom commands.", ":material/key:")
        return False
    scope = scope or ss.get("custom_scope", CUSTOM_SCOPES[0])
    context = build_custom_context(scope)
    try:
        with st.spinner("Creating your artefact from the source material…"):
            reply = engine.chat(
                [{"role": "user", "content": f"{instruction}\n\n{CUSTOM_COMMAND_FORMAT}"}],
                context,
            )
    except Exception as exc:  # noqa: BLE001 - surfaced as a friendly message
        toast(friendly_error(exc), ":material/error:")
        return False
    now = datetime.now()
    art_title = (title or "").strip() or instruction.splitlines()[0][:70].strip() or "Custom artefact"
    ss.artifacts.insert(0, {
        "id": f"art_{uuid.uuid4().hex[:10]}",
        "title": art_title,
        "instruction": instruction,
        "scope": scope,
        "content": reply.strip(),
        "created_at": now.isoformat(timespec="seconds"),
        "updated_at": "",
    })
    _persist_artifacts()
    toast(f"Saved “{art_title}” as a separate editable artefact.", ":material/auto_awesome:")
    return True


def custom_page(engine: SifraEngine) -> None:
    ss = st.session_state
    if ss.pop("_reset_custom_form", False):
        for key in ("custom_title_input", "custom_instruction_input"):
            ss.pop(key, None)

    has_context = bool(ss.docs.get("transcript", "").strip() or ss.docs.get("notes", "").strip())
    left, right = st.columns([32, 68], gap="medium")

    with left:
        with st.container(key="custom_left"):
            st.markdown(ui.h("""<div style="padding:.35rem .15rem 0">
              <div class="eyebrow">Open-ended instruction</div>
              <div class="h-card">Ask for anything.</div>
              <p class="p-muted">Run any open-ended command against the source. Each result becomes its
              own editable artefact.</p></div>"""),
                        unsafe_allow_html=True)
            if not has_context:
                st.markdown('<div class="note info">' + ui.icon("info", 13) +
                            '<div>Load or prepare an article first — custom commands need source material.</div></div>',
                            unsafe_allow_html=True)
            elif not engine.generation_configured:
                key_name = "OPENROUTER_API_KEY" if engine.llm_provider == "openrouter" else "GEMINI_API_KEY"
                st.markdown(f'<div class="note info">{ui.icon("info", 13)}<div>Add <code>{key_name}</code> in secrets or environment '
                            'to run custom commands.</div></div>', unsafe_allow_html=True)

            st.markdown('<div class="eyebrow" style="margin:.4rem 0 .45rem">Test commands · one click</div>',
                        unsafe_allow_html=True)
            for i in range(0, len(CUSTOM_COMMANDS), 2):
                cols = st.columns(2, gap="medium")
                for col, item in zip(cols, CUSTOM_COMMANDS[i:i + 2]):
                    with col:
                        if st.button(f"{item['icon']} {item['label']}", key=f"preset_{item['id']}",
                                     width="stretch",
                                     disabled=not (has_context and engine.generation_configured),
                                     help=item.get("help") or item["prompt"]):
                            if run_custom_command(engine, item["prompt"], item["title"]):
                                st.rerun()

            st.divider()
            st.markdown('<div class="eyebrow" style="margin:.2rem 0 .45rem">Write your own</div>',
                        unsafe_allow_html=True)
            st.text_input("Artefact title", key="custom_title_input",
                          placeholder="e.g. Debate brief for Friday")
            st.text_area("Instruction", key="custom_instruction_input", height=100,
                         placeholder="Create a fresh LinkedIn captioning post based on this article. "
                                     "Give it a strong opening and a closing question.")
            st.selectbox("Source material", CUSTOM_SCOPES, key="custom_scope")
            if st.button(":material/auto_awesome: Generate artefact", key="custom_run", type="primary", width="stretch",
                         disabled=not (has_context and engine.generation_configured)):
                if run_custom_command(engine,
                                      ss.get("custom_instruction_input", ""),
                                      ss.get("custom_title_input", "")):
                    ss._reset_custom_form = True
                    st.rerun()

    with right:
        with st.container(key="custom_main"):
            c_hdr, c_all = st.columns([4, 1.3], vertical_alignment="center")
            with c_hdr:
                st.markdown(ui.h(f"""<div style="padding:.3rem .1rem 0">
                  <div class="eyebrow">Editable artefact library</div>
                  <div class="ws-title" style="font-size:23px">{len(ss.artifacts)} saved artefact{'s' if len(ss.artifacts) != 1 else ''}</div></div>"""),
                            unsafe_allow_html=True)
            with c_all:
                if ss.artifacts:
                    st.download_button(":material/download: All (.md)", artifacts_markdown().encode("utf-8"),
                                       file_name=f"{file_stem(ss.topic or 'custom-artefacts', datetime.now())}.md",
                                       mime="text/markdown", width="stretch", on_click="ignore",
                                       key="dl_all_artifacts")

            if not ss.artifacts:
                st.markdown(ui.h(f"""<div class="empty"><div class="empty-card">
                  <div class="empty-head"><span class="eyebrow">No artefacts yet</span>
                  <span class="chip">Your library</span></div>
                  <div class="empty-title">A library of your own making.</div>
                  <p class="empty-lead">Choose a test command on the left or write your own instruction.
                  Each response is preserved here as a separate, editable artefact.</p>
                  <div class="empty-foot">{ui.icon("sparkles", 12)}
                  Captions, analyses, translations and more</div></div></div>"""),
                    unsafe_allow_html=True,
                )

            for art in list(ss.artifacts):
                aid = art["id"]
                with st.container(border=True, key=f"art_{aid}"):
                    c_title, c_del = st.columns([6, 0.7], vertical_alignment="center")
                    with c_title:
                        st.text_input("Artefact title", value=art.get("title", ""),
                                      key=f"artifact_title_{aid}", label_visibility="collapsed")
                    with c_del:
                        if st.button(":material/delete:", key=f"delete_art_{aid}", help="Delete this artefact",
                                     width="stretch"):
                            ss.artifacts = [a for a in ss.artifacts if a["id"] != aid]
                            for prefix in ("artifact_title_", "artifact_edit_", "save_art_", "dl_art_"):
                                ss.pop(f"{prefix}{aid}", None)
                            _persist_artifacts()
                            toast("Artefact deleted.", ":material/delete:")
                            st.rerun()
                    words = count_words(art.get("content", ""))
                    stamp = art.get("updated_at") or art.get("created_at", "")
                    try:
                        stamp = datetime.fromisoformat(stamp).strftime("%d %b %Y · %H:%M")
                    except (TypeError, ValueError):
                        stamp = ""
                    st.caption(f"{words:,} words · {stamp} · source: {art.get('scope', '')}")
                    preview, edit = st.tabs(["Preview", "Edit"])
                    with preview:
                        st.markdown(art.get("content", ""))
                    with edit:
                        st.text_area("Artefact content", value=art.get("content", ""), height=320,
                                     key=f"artifact_edit_{aid}", label_visibility="collapsed")
                    c_save, c_dl, _ = st.columns([1.2, 1.2, 2])
                    with c_save:
                        if st.button(":material/save: Save", key=f"save_art_{aid}", width="stretch"):
                            art["content"] = ss.get(f"artifact_edit_{aid}", art.get("content", ""))
                            art["title"] = ss.get(f"artifact_title_{aid}", art.get("title", ""))
                            art["updated_at"] = datetime.now().isoformat(timespec="seconds")
                            _persist_artifacts()
                            toast("Artefact saved.", ":material/save:")
                            st.rerun()
                    with c_dl:
                        st.download_button(":material/download: .md", art.get("content", "").encode("utf-8"),
                                           file_name=f"{file_stem(art.get('title') or 'artefact', datetime.now())}.md",
                                           mime="text/markdown", width="stretch", on_click="ignore",
                                           key=f"dl_art_{aid}")
                    with st.expander("Source instruction"):
                        st.code(art.get("instruction", ""), language=None)


def chat_page(engine: SifraEngine) -> None:
    ss = st.session_state
    has_context = any(ss.docs.get(v, "").strip() for v in ALL_VIEWS)
    left, right = st.columns([28, 72], gap="medium")

    with left:
        with st.container(key="chat_ctx"):
            st.markdown(ui.h("""<div style="padding:.3rem .1rem 0">
              <div class="eyebrow">Context loaded</div>
              <div class="h-card" style="font-size:19px">Lecture companion.</div>
              <p class="p-muted">Chat uses your canonical transcript and current study materials. Seven commands are ready below.</p></div>"""),
                        unsafe_allow_html=True)
            rows_html = []
            for v in ALL_VIEWS:
                w = count_words(ss.docs.get(v, ""))
                badge = "stale" if v in ss.stale else ("ready" if w else "empty")
                rows_html.append(f'<div class="ctx-row"><span class="nm">{ui.icon(VIEW_META[v].icon, 12)} '
                                 f'{VIEW_META[v].short}</span>'
                                 f'<span class="tiny">{w:,}&nbsp;words · {badge}</span></div>')
            st.markdown(f'<div style="border:1px solid var(--line);border-radius:10px;background:#fff;margin-bottom:.75rem">{"".join(rows_html)}</div>',
                        unsafe_allow_html=True)

            st.markdown('<div class="eyebrow" style="margin:.4rem 0 .45rem">Seven quick commands</div>', unsafe_allow_html=True)
            for item in CHAT_COMMANDS:
                if st.button(
                    f"{item['icon']} {item['cmd']} — {item['label']}",
                    key=f"cmd_{item['cmd'].lstrip('/')}",
                    width="stretch",
                    disabled=not (has_context and engine.generation_configured),
                    help=item["description"],
                ):
                    _send_chat_turn(engine, item["prompt"], display_text=f"{item['cmd']} ({item['label']})",
                                    show_stream=False)
                    st.rerun()

    with right:
        with st.container(key="chat_main"):
            c_hdr, c_clr = st.columns([4, 1], vertical_alignment="center")
            with c_hdr:
                st.markdown(ui.h(f"""<div style="padding:.3rem .1rem 0">
                  <div class="eyebrow">AI Chat · {'OpenRouter' if engine.llm_provider == 'openrouter' else 'Gemini'}</div>
                  <div class="ws-title" style="font-size:22px">{ui.esc(ss.topic) or 'Ask about this lecture'}</div></div>"""),
                            unsafe_allow_html=True)
            with c_clr:
                if st.button("Clear chat", key="clear_chat", width="stretch", disabled=not ss.chat_messages):
                    ss.chat_messages = []
                    st.rerun()

            if not engine.generation_configured:
                key_name = "OPENROUTER_API_KEY" if engine.llm_provider == "openrouter" else "GEMINI_API_KEY"
                st.markdown(f'<div class="note info">{ui.icon("info", 13)}<div>Add <code>{key_name}</code> in secrets or environment to chat.</div></div>',
                            unsafe_allow_html=True)
            if not has_context:
                st.markdown(ui.h(f"""<div class="empty"><div class="empty-card">
                  <div class="empty-head"><span class="eyebrow">No source loaded</span>
                  <span class="chip">AI chat</span></div>
                  <div class="empty-title">Chat with the lecture.</div>
                  <p class="empty-lead">Upload an audio/video file or paste text in <b>Transcription</b> or
                  <b>Workspace</b> first, then return here for answers grounded in the lecture.</p>
                  <div class="empty-foot">{ui.icon("arrow-right", 12)} One canonical source, seven commands</div>
                  </div></div>"""),
                    unsafe_allow_html=True,
                )
            else:
                if not ss.chat_messages:
                    st.markdown(
                        '<div class="note ok">' + ui.icon("message", 13) + '<div><b>Context ready.</b> '
                        'Type a question below or use any of the seven commands: '
                        '<code>/summarize</code>, <code>/explain</code>, <code>/quiz</code>, '
                        '<code>/flashcards</code>, <code>/lesson-plan</code>, <code>/simplify</code>, <code>/gaps</code>.</div></div>',
                        unsafe_allow_html=True,
                    )
                with st.container(height=520, border=False):
                    for idx, msg in enumerate(ss.chat_messages):
                        avatar = ":material/person:" if msg["role"] == "user" else ":material/auto_awesome:"
                        with st.chat_message(msg["role"], avatar=avatar):
                            st.markdown(msg["content"])
                            if msg["role"] == "assistant" and not msg["content"].startswith("**Error:**"):
                                if st.button(":material/add: Append to Notes", key=f"append_note_{idx}"):
                                    existing = ss.docs["notes"].rstrip()
                                    ss.docs["notes"] = (existing + "\n\n" + msg["content"]).strip()
                                    ss.touched.add("notes")
                                    ss.nonce["notes"] += 1
                                    ss.approved, ss.approved_at = False, None
                                    toast("Appended to Notes (save in Workspace to keep & sync).", ":material/notes:")
                                    st.rerun()

            user_prompt = st.chat_input(
                "Ask a question or type a command (/summarize, /explain, /quiz, /flashcards, /lesson-plan, /simplify, /gaps)…",
                disabled=not (has_context and engine.generation_configured),
                key="chat_input_box",
            )
            if user_prompt:
                resolved = resolve_chat_command(user_prompt)
                _send_chat_turn(engine, resolved, display_text=user_prompt)
                st.rerun()


# ============================================================== main
def render_sidebar(engine: SifraEngine) -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown(ui.sidebar_brand(__version__), unsafe_allow_html=True)
        st.markdown('<div class="nav-label">Workspace</div>', unsafe_allow_html=True)
        for page, label, icon_name in NAV_ITEMS:
            active = ss.page_nav == page
            if st.button(f"{icon_name}  {label}", key=f"nav_{page}", width="stretch",
                         type="primary" if active else "tertiary"):
                ss.page_nav = page
                ss.page = page
                st.rerun()
        st.markdown('<div class="nav-label">Configuration</div>', unsafe_allow_html=True)
        provider_settings_popover(engine)
        st.markdown(ui.sidebar_footer(__version__), unsafe_allow_html=True)


def status_for(ss) -> tuple[str, str]:
    if ss.stage in ("verifying", "transcribing", "composing"):
        return "Preparing material", "working"
    if ss.approved:
        return "Teacher approved", "approved"
    if ss.stage == "ready" and unsaved_tabs():
        return "Unsaved changes", "working"
    return {"ready": ("Ready for review", "ready"), "error": ("Needs attention", "error"),
            "selected": ("Recording added", "ready")}.get(ss.stage, ("Awaiting source", "idle"))


def main() -> None:
    init_state()
    apply_pending()
    sync_editors()
    sync_artifact_edits()
    ss = st.session_state
    engine = get_engine()
    date_label = datetime.now().strftime("%a, %d %b")

    section_titles = {
        "workspace": "Lecture workspace",
        "transcription": "Transcription studio",
        "chat": "AI companion chat",
        "custom": "Custom command studio",
    }
    with st.container(key="hdr"):
        hdr_slot = st.empty()
        label, tone = status_for(ss)
        hdr_slot.markdown(ui.header(label, tone, date_label, section_titles.get(ss.page, "Lecture workspace")),
                          unsafe_allow_html=True)

    render_sidebar(engine)
    ss.page = ss.page_nav if ss.get("page_nav") in PAGES else "workspace"

    if ss.page == "transcription":
        transcription_page(engine)
    elif ss.page == "chat":
        chat_page(engine)
    elif ss.page == "custom":
        custom_page(engine)
    else:
        left, right = st.columns([32, 68], gap="medium")
        # Right column first: its placeholder must exist while the left column runs the long pipeline.
        with right:
            ws_slot = workspace_panel(engine)
        with left:
            (pl_slot,) = ingest_panel(engine)

        if ss.stage == "verifying":
            run_pipeline(engine, pl_slot, ws_slot, hdr_slot, date_label)

    flush_toasts()


main()
