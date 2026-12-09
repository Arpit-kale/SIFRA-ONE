"""Sifra One Teacher Companion - Streamlit edition.

Run:  streamlit run app.py
"""
from __future__ import annotations

import copy
import glob
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import streamlit as st

from sifra import audio, cache
from sifra import ui
from sifra.ai import EngineConfig, SifraEngine, SifraError, friendly_error, have_ffmpeg
from sifra.config import (
    AUDIO_EXTENSIONS, MIME_BY_EXTENSION, TAB_META, TABS,
    cache_enabled, get_api_keys, get_max_audio_mb, get_models,
)
from sifra.export import ExportPayload, export_docx, export_markdown, export_pdf, file_stem
from sifra.textutils import (
    clean_markdown, clean_transcript, count_words, extract_topic, format_bytes,
    format_clock, highlight_html, strip_markdown, title_from_filename, transcript_paragraphs,
)

APP_LOGO = os.path.join(os.path.dirname(__file__), "Logo.jpg")
st.set_page_config(
    page_title="Sifra One", page_icon=APP_LOGO, layout="wide",
    initial_sidebar_state="collapsed",
)
ui.inject_css()

MAX_HISTORY = 8
MODES = ["Edit", "Split", "Preview"]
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
    defaults = dict(
        file_name="", file_path="", file_size=0, file_hash="", file_ext="", mime="", audio_info=None,
        preview_path="", stage="empty", docs={"transcript": "", **{t: "" for t in TABS}}, originals={}, saved={},
        history={t: [] for t in TABS}, nonce={t: 0 for t in TABS}, touched=set(), stale=set(),
        topic="", active_tab="notes", approved=False, approved_at=None, saved_at=None,
        error=None, inline_error=None, failed_phase=None, rejected_hash="", toasts=[],
        from_cache=False, use_cache=cache_enabled(), auto_sync=True, uploader_nonce=0, seek=0,
        tab_sel="notes", mode="Split", progress={},
    )
    for k, v in defaults.items():
        ss.setdefault(k, v)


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
              history={t: [] for t in TABS}, nonce={t: 0 for t in TABS}, touched=set(), stale=set(),
              approved=False, approved_at=None, saved_at=None, error=None, inline_error=None, failed_phase=None,
              from_cache=False, active_tab="notes", tab_sel="notes", mode="Split", seek=0, progress={})
    if not keep_file:
        ss.update(file_name="", file_path="", file_size=0, file_hash="", file_ext="", mime="", audio_info=None,
                  preview_path="", topic="", uploader_nonce=ss.uploader_nonce + 1)


def unsaved_tabs() -> list[str]:
    ss = st.session_state
    return [t for t in TABS if ss.docs[t] != ss.saved.get(t, ss.docs[t])]


def sync_editors() -> None:
    """Pull text-area edits into `docs` at the top of every run, so a click on Save / Approve /
    Refresh right after typing never sees stale text. Also keeps title + approval in step."""
    ss = st.session_state
    changed = False
    for tab in TABS:
        key = f"edit_{tab}_{ss.nonce[tab]}"
        if key in ss and ss[key] != ss.docs[tab]:
            ss.docs[tab] = ss[key]
            ss.touched.add(tab)
            changed = True
            if tab == "notes":  # the document title follows the notes heading immediately
                ss.topic = extract_topic(ss.docs["notes"], ss.docs["summary"], ss.topic)
    if changed and ss.approved:
        ss.approved, ss.approved_at = False, None
        toast("Approval cleared — save your edits and approve again before export.", "✏️")
    if ss.get("tab_sel") not in TABS:
        ss.tab_sel = "notes"
    if ss.get("mode") is None:
        ss.mode = "Split"
    ss.active_tab = ss.tab_sel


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
    """Validate, stream the file to disk once (never keep GBs in session RAM), reset workspace."""
    ss = st.session_state
    name = uploaded.name
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    size = uploaded.size
    limit = get_max_audio_mb() * 1024 * 1024
    problem = None
    if ext not in AUDIO_EXTENSIONS:
        problem = "Choose an MP3, WAV, M4A, or AAC recording."
    elif size == 0:
        problem = "This recording appears to be empty. Please choose another file."
    elif size > limit:
        problem = f"This recording is larger than {format_bytes(limit)}. Raise MAX_AUDIO_MB or choose a smaller file."
    elif size > GEMINI_FILE_LIMIT and not have_ffmpeg():
        problem = "Files over 1.9 GB need ffmpeg installed on the server so Sifra One can compress them first."
    if problem:
        ss.inline_error = problem
        toast(problem, "⚠️")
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
    had = bool(ss.file_hash)
    reset_workspace(keep_file=True)
    ss.update(file_name=name, file_path=path, file_size=size, file_hash=digest, file_ext=ext, inline_error=None,
              mime=MIME_BY_EXTENSION[ext], topic=title_from_filename(name), stage="selected",
              audio_info=load_audio_info(digest, path, ext), preview_path="")
    toast("A new recording is ready — the previous draft was cleared." if had else
          "Recording added — check the preview, then prepare the material.", "🎧")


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
    return SifraEngine(EngineConfig(get_api_keys(), get_models()))


def begin_processing() -> None:
    ss = st.session_state
    ss.update(stage="verifying", approved=False, approved_at=None, error=None, inline_error=None,
              failed_phase=None, progress={})


def apply_materials(transcript: str, materials: dict[str, str], from_cache: bool,
                    saved: dict[str, str] | None = None) -> None:
    ss = st.session_state
    ai_docs = {
        "transcript": clean_transcript(transcript),
        "notes": clean_markdown(materials["notes"]),
        "summary": clean_markdown(materials["summary"]),
        "flashcards": clean_markdown(materials.get("flashcards", materials.get("revise", ""))),
        "quizzes": clean_markdown(materials.get("quizzes", materials.get("revise", ""))),
    }
    docs = {"transcript": ai_docs["transcript"], **{t: (saved or {}).get(t, ai_docs[t]) for t in TABS}}
    ss.docs, ss.originals, ss.saved = docs, copy.deepcopy(ai_docs), copy.deepcopy(docs)
    ss.history = {t: [] for t in TABS}
    ss.nonce = {t: ss.nonce[t] + 1 for t in TABS}
    ss.touched, ss.stale = (set(t for t in TABS if docs[t] != ai_docs[t]), set())
    ss.topic = extract_topic(docs["notes"], docs["summary"], title_from_filename(ss.file_name))
    ss.update(active_tab="notes", approved=False, approved_at=None, stage="ready", from_cache=from_cache,
              saved_at=datetime.now().strftime("%H:%M") if saved else None,
              pending={"tab_sel": "notes", "mode": "Split", "seek": ss.seek})


def run_pipeline(engine: SifraEngine, pl_slot, ws_slot, hdr_slot, date_label: str) -> None:
    ss = st.session_state
    t0 = time.monotonic()
    done: set[str] = set()
    phase = "verify"

    def paint(stage: str, full: bool = True) -> None:
        ss.stage = stage
        if full:
            pl_slot.markdown(ui.pipeline(stage, False, None), unsafe_allow_html=True)
            hdr_slot.markdown(ui.header("Preparing material", "working", date_label), unsafe_allow_html=True)
        detail = ""
        prog = ss.progress
        if stage == "transcribing" and prog.get("total", 1) > 1:
            detail = f"Part {min(prog.get('done', 0) + 1, prog['total'])} of {prog['total']} · long recording split for speed"
        ws_slot.markdown(ui.processing_state(stage, time.monotonic() - t0, set(done), detail=detail),
                         unsafe_allow_html=True)

    try:
        paint("verifying")
        if not engine.configured:
            raise SifraError("NOT_CONFIGURED", "Sifra One is not set up yet. Add GEMINI_API_KEY in the app "
                                               "secrets or environment, then try again.")
        time.sleep(0.35)
        cached = cache.load(ss.file_hash) if ss.use_cache else None
        if cached and all(k in cached for k in ("transcript", "notes", "summary")):
            phase = "compose"
            paint("composing")
            time.sleep(0.5)
            apply_materials(cached["transcript"], cached, from_cache=True, saved=cached.get("saved"))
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
            if ss.use_cache:
                cache.save(ss.file_hash, {"transcript": transcript, **materials})
            apply_materials(transcript, materials, from_cache=False)
        toast("Learning material is ready — review each view, save, then approve it for export.", "✅")
    except Exception as exc:  # noqa: BLE001 - surfaced as a friendly message
        ss.update(stage="error", failed_phase=phase, error=friendly_error(exc))
        toast(ss.error, "⚠️")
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
        with st.spinner(f"Refreshing {TAB_META[tab].short.lower()}…"):
            if tab == "transcript":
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
        toast(friendly_error(exc), "⚠️")
        return
    _install(tab, text)
    if tab == "transcript":
        ss.stale |= {d for d in DOWNSTREAM["transcript"]}
    elif tab == "notes":
        ss.stale |= {d for d in DOWNSTREAM["notes"] if d in ss.touched}
    ss.update(approved=False, approved_at=None)
    toast(f"{TAB_META[tab].short} refreshed." + (" Other views can be updated from it." if tab == "transcript" else ""), "🔄")


def save_all(engine: SifraEngine) -> None:
    """Commit every edit, persist the draft, then propagate changes through the dependency graph:
    views the teacher has not hand-edited are regenerated in parallel; hand-edited ones are never
    overwritten - they are flagged 'out of date' instead."""
    ss = st.session_state
    changed = unsaved_tabs()
    if not changed:
        toast("Everything is already saved.", "✔️")
        return
    ss.saved = copy.deepcopy(ss.docs)
    ss.saved_at = datetime.now().strftime("%H:%M")
    if ss.use_cache and ss.file_hash:
        cache.merge(ss.file_hash, {"saved": ss.docs})
    down = {d for t in changed for d in DOWNSTREAM.get(t, ())} - set(changed)
    auto = sorted(d for d in down if d not in ss.touched)
    manual = {d for d in down if d in ss.touched}
    ss.stale |= manual
    names = ", ".join(TAB_META[t].short for t in changed)
    if auto and ss.auto_sync and engine.configured and len(ss.docs["transcript"].strip()) >= 20:
        try:
            with st.status("Updating related views from your edits…", expanded=False) as status:
                # Summary/revise lean on the teacher's notes whenever the teacher authored them.
                notes_src = ss.docs["notes"] if ("notes" in ss.touched and "notes" not in auto) else None
                jobs = {d: (ss.docs["transcript"], notes_src if d != "notes" else None) for d in auto}
                results = engine.generate_sections(jobs)
                for d, text in results.items():
                    _install(d, clean_markdown(text))
                status.update(label=f"Updated {', '.join(TAB_META[d].short for d in auto)}", state="complete")
            toast(f"Saved {names}. Updated {', '.join(TAB_META[d].short for d in auto)} to match "
                  "(undo from History).", "💾")
        except Exception as exc:  # noqa: BLE001
            ss.stale |= set(auto)
            toast(f"Saved {names}, but related views could not be updated: {friendly_error(exc)}", "⚠️")
    else:
        ss.stale |= set(auto)
        suffix = " Related views are marked out of date." if (auto or manual) else ""
        toast(f"Saved {names}.{suffix}", "💾")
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
    if tab == "notes":
        ss.topic = extract_topic(ss.docs["notes"], ss.docs["summary"], ss.topic)
    ss.update(approved=False, approved_at=None)
    toast(f"{TAB_META[tab].short} restored — save to keep it.", "↩️")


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
    toast(msg, "🛡️")


# ============================================================== views
def player_source() -> str | None:
    """Big files get a light 32 kbps preview so the browser player stays responsive."""
    ss = st.session_state
    if ss.file_size < 80 * 1024 * 1024:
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
    chips = [f"🎧 {ss.file_ext.upper().lstrip('.')}", format_bytes(ss.file_size)]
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


def ingest_panel(engine: SifraEngine) -> tuple:
    ss = st.session_state
    busy = ss.stage in ("verifying", "transcribing", "composing")
    with st.container(key="ingest"):
        st.markdown(ui.h(f"""<div style="padding:.6rem .5rem 0">
          <div style="display:flex;justify-content:space-between"><span class="eyebrow">01 / Source recording</span>
          {'<span class="chip ok">File ready</span>' if ss.file_path else ''}</div>
          <div class="h-card">Bring in a lecture.</div>
          <p class="p-muted">A clear recording is all you need — even multi-hour, multi-GB files. Sifra One will listen closely, then prepare the first draft for your review.</p></div>"""),
                    unsafe_allow_html=True)
        st.file_uploader(
            "Lecture recording", type=[e.lstrip(".") for e in AUDIO_EXTENSIONS],
            label_visibility="collapsed", disabled=busy, key=f"uploader_{ss.uploader_nonce}",
            help=f"MP3, WAV, M4A or AAC · up to {format_bytes(get_max_audio_mb() * 1024 * 1024)}", on_change=on_upload,
        )
        if ss.inline_error:
            st.markdown(f'<div class="note"><span>⚠️</span><div>{ui.esc(ss.inline_error)}</div></div>', unsafe_allow_html=True)
        if not engine.configured:
            st.markdown('<div class="note info">🔑 Sifra One is not connected yet. Add <code>GEMINI_API_KEY</code> to '
                        '<code>.streamlit/secrets.toml</code> (or the environment) to enable preparation.</div>',
                        unsafe_allow_html=True)
        if ss.file_path:
            audio_panel()
        if ss.stage == "ready":
            st.markdown('<div class="note ok"><span>✅</span><div><b>Learning material prepared</b>' +
                        (' · restored from your saved draft' if ss.from_cache else '') +
                        '<br>Continue with review in the workspace.</div></div>', unsafe_allow_html=True)
        else:
            label = ("✨ Preparing the learning material…" if busy else
                     ("↻ Try preparing again" if ss.stage == "error" else "✨ Prepare learning material"))
            st.button(label, type="primary", width="stretch", key="prepare",
                      disabled=(not ss.file_path) or busy, on_click=begin_processing)
        st.markdown('<div class="tiny" style="text-align:center;margin:.3rem 0 .5rem">Four review-ready views. '
                    'No changes are published automatically.</div>', unsafe_allow_html=True)
    with st.container(key="pipeline"):
        pl_slot = st.empty()
        pl_slot.markdown(ui.pipeline(ss.stage, ss.approved, ss.failed_phase), unsafe_allow_html=True)
    st.markdown(ui.persona(), unsafe_allow_html=True)
    return (pl_slot,)


def render_preview(tab: str) -> None:
    ss = st.session_state
    text = ss.docs[tab]
    with st.container(key="docview"):
        if tab == "transcript":
            q = st.text_input("Find in transcript", key="tq", placeholder="🔎  Find in transcript…",
                              label_visibility="collapsed")
            body, n = highlight_html(transcript_paragraphs(text), q.strip())
            if q.strip():
                st.caption(f"{n} match{'es' if n != 1 else ''}")
            st.markdown(f'<div class="doc">{body}</div>', unsafe_allow_html=True)
        else:
            st.markdown(text)


def render_editor(tab: str) -> None:
    ss = st.session_state
    st.text_area(
        f"Edit {TAB_META[tab].short}", value=ss.docs[tab], key=f"edit_{tab}_{ss.nonce[tab]}",
        height=520, label_visibility="collapsed",
        placeholder=f"Begin editing the {TAB_META[tab].short.lower()} here…",
        help="Click outside the box (or press Ctrl+Enter) to apply, then press Save.",
    )


def action_bar(engine: SifraEngine) -> None:
    ss = st.session_state
    ready = ss.stage == "ready"
    tab = ss.active_tab
    editable_tab = tab in TABS
    pending = unsaved_tabs()
    st.divider()
    c_mode, c_save, c_ref, c_hist, c_app, c_exp = st.columns([2.3, 1.25, 1.3, 1.25, 1.35, 1.2], gap="small",
                                                              vertical_alignment="center")
    with c_mode:
        st.segmented_control("Mode", MODES, key="mode", label_visibility="collapsed", disabled=not ready or not editable_tab)
    with c_save:
        label = f"💾 Save ({len(pending)})" if pending else "✓ Saved"
        if st.button(label, key="save", type="primary", width="stretch", disabled=not ready or not pending,
                     help="Saves every view and updates the views that depend on what you changed."):
            save_all(engine)
            st.rerun()
    with c_ref:
        label = "🔄 Refresh"
        if st.button(label, key="refresh", width="stretch", disabled=not ready or not editable_tab,
                     help="Generate a fresh version of this view. You can undo it."):
            regenerate(engine, tab)
            st.rerun()
    with c_hist:
        with st.popover("↩ History", width="stretch", disabled=not ready or not editable_tab):
            n = len(ss.history.get(tab, []))
            if st.button(f"Undo last change ({n})", key="undo", disabled=n == 0, width="stretch"):
                restore(tab, "undo"); st.rerun()
            if st.button("Reset to first draft", key="orig", disabled=tab not in ss.originals
                         or ss.docs[tab] == ss.originals.get(tab), width="stretch"):
                restore(tab, "original"); st.rerun()
    with c_app:
        st.button("✔ Approved" if ss.approved else "✔ Approve", key="approve", width="stretch",
                  disabled=not ready or ss.approved, on_click=approve)
    with c_exp:
        with st.popover("⬇ Export", width="stretch", disabled=not (ready and ss.approved)):
            # Streamlit still executes the body of a disabled popover, so gate the build explicitly.
            if ready and ss.approved and ss.approved_at:
                stem = file_stem(ss.topic or "learning material", datetime.fromisoformat(ss.approved_at))
                docs_t = tuple(sorted(ss.docs.items()))
                for fmt, label, mime, ext in (
                    ("pdf", "📕 PDF document", "application/pdf", "pdf"),
                    ("docx", "📘 Word document",
                     "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "docx"),
                    ("md", "📝 Markdown", "text/markdown", "md"),
                ):
                    st.download_button(label, build_export(fmt, docs_t, ss.topic, ss.file_name, ss.approved_at),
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
            chip = '<span class="chip ok">🛡 Teacher approved</span>'
        elif busy:
            chip = '<span class="chip warn">⏳ In preparation</span>'
        elif ready and pending:
            chip = f'<span class="chip warn">● {len(pending)} unsaved</span>'
        elif ready:
            chip = '<span class="chip ok">✓ Saved</span>' if ss.saved_at else '<span class="chip">Draft · awaiting review</span>'
        else:
            chip = '<span class="chip">Not started</span>'
        meta = ""
        if ready:
            meta = (f'<i></i><span>{words:,} words</span><i></i>'
                    f'<span>{max(1, -(-words // 220)) if words else 0} min read</span>')
            if ss.saved_at:
                meta += f'<i></i><span>Saved {ss.saved_at}</span>'
        st.markdown(ui.h(f"""<div style="padding:.6rem .5rem 0;display:flex;justify-content:space-between;gap:1rem">
          <div style="min-width:0;flex:1"><div class="eyebrow">02 / Your materials</div>
          <div class="ws-title">{ui.esc(ss.topic) or 'Learning space'}</div>
          <div class="ws-meta"><span>{ui.esc(ss.file_name) or 'Awaiting a recording'}</span>{meta}</div></div>
          <div style="padding-top:.2rem">{chip}</div></div>"""), unsafe_allow_html=True)

        def label(t: str) -> str:
            mark = "⚠ " if t in ss.stale else ("● " if t in pending else "")
            return f"{TAB_META[t].icon} {mark}{TAB_META[t].label}"

        st.segmented_control("View", TABS, key="tab_sel", label_visibility="collapsed",
                             disabled=not ready, format_func=label)

        slot = st.empty()
        if ready:
            with slot.container():
                meta_t = TAB_META[tab]
                st.markdown(f'<div class="tabcap"><div><span class="dot"></span>{meta_t.description}</div>'
                            f'<span class="r">{words:,} words · {ss.mode}</span></div>', unsafe_allow_html=True)
                if tab in ss.stale:
                    c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
                    c1.markdown('<div class="note"><span>⚠️</span><div><b>This view is out of date.</b> '
                                'You edited something it was built from, and you have also edited this view yourself, '
                                'so Sifra One left it untouched. Refresh it when ready.</div></div>', unsafe_allow_html=True)
                    if c2.button("Update now", key="refresh_stale", width="stretch"):
                        regenerate(engine, tab); st.rerun()
                mode = ss.mode or "Split"
                if mode == "Edit":
                    render_editor(tab)
                elif mode == "Preview":
                    render_preview(tab)
                else:
                    left, right = st.columns(2, gap="medium")
                    with left:
                        render_editor(tab)
                    with right:
                        render_preview(tab)
                st.markdown(f'<div class="doc-end">End of {meta_t.short.lower()}</div>', unsafe_allow_html=True)
        elif busy:
            pass  # filled live by run_pipeline
        else:
            slot.markdown(ui.empty_state(ss.stage != "empty", ss.error), unsafe_allow_html=True)
        action_bar(engine)
    return slot


# ============================================================== main
def status_for(ss) -> tuple[str, str]:
    if ss.stage in ("verifying", "transcribing", "composing"):
        return "Preparing material", "working"
    if ss.approved:
        return "Teacher approved", "approved"
    if ss.stage == "ready" and unsaved_tabs():
        return "Unsaved changes", "working"
    return {"ready": ("Ready for review", "ready"), "error": ("Needs attention", "error"),
            "selected": ("Recording added", "ready")}.get(ss.stage, ("Workspace ready", "idle"))


def main() -> None:
    init_state()
    apply_pending()
    sync_editors()
    ss = st.session_state
    engine = get_engine()
    date_label = datetime.now().strftime("%a, %d %b")

    with st.container(key="hdr"):
        hdr_slot = st.empty()
        label, tone = status_for(ss)
        hdr_slot.markdown(ui.header(label, tone, date_label), unsafe_allow_html=True)

    left, right = st.columns([40, 60], gap="medium")
    # Right column first: its placeholder must exist while the left column runs the long pipeline.
    with right:
        ws_slot = workspace_panel(engine)
    with left:
        (pl_slot,) = ingest_panel(engine)

    st.markdown(ui.footer(), unsafe_allow_html=True)
    flush_toasts()

    if ss.stage == "verifying":
        run_pipeline(engine, pl_slot, ws_slot, hdr_slot, date_label)


main()
