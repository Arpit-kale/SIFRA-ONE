"""Headless end-to-end tests of the Streamlit UI with the Gemini engine mocked."""
import math, os, struct, subprocess, sys, tempfile, wave
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest

from sifra import audio, cache
from sifra.ai import EngineConfig, SifraEngine, prepare_segments

APP = str(Path(__file__).resolve().parents[1] / "app.py")
TRANSCRIPT = ("Today we study photosynthesis. Plants convert light energy into chemical energy. "
              "Chlorophyll absorbs light in the chloroplast.\n\nThe light reactions produce ATP and NADPH. "
              "The Calvin cycle uses them to fix carbon dioxide. [unclear] Oxygen is released as a by-product.")
MATS = {
    "notes": "# Photosynthesis Basics\n\n## Light reactions\n\n- **ATP** is produced\n\n## For teacher review\n\n- Check the unclear passage",
    "summary": "## Lecture Summary\n\nPlants turn light into sugar.",
    "flashcards": "## Lecture Flashcards\n\n- **Front:** What is produced by light reactions?\n  **Back:** ATP and NADPH",
    "quizzes": "## Lecture Quiz\n\n1. What is made?",
}


def make_wav(path, seconds=6, rate=8000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(i / 20) * (1 + math.sin(i / 4000)) / 2))
                               for i in range(rate * seconds)))


def seeded(at, tmp):
    p = Path(tmp) / "photosynthesis_lecture.wav"
    make_wav(p)
    ss = at.session_state
    ss["file_name"], ss["file_path"], ss["file_size"] = p.name, str(p), p.stat().st_size
    ss["file_hash"] = audio.sha256_file(str(p))
    ss["file_ext"], ss["mime"], ss["stage"] = ".wav", "audio/wav", "selected"
    ss["topic"] = "Photosynthesis Lecture"
    ss["audio_info"] = audio.analyse_audio(str(p), ".wav")


class Calls(list):
    def __call__(self, section, transcript, notes=None):
        self.append((section, notes))
        return MATS[section] + (f"\n\nrefreshed {len(self)}" if len(self) > 3 else "")


def ready_app(tmp_path, monkeypatch, calls=None):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    cache.CACHE_DIR = tmp_path / "cache"
    calls = calls if calls is not None else Calls()
    monkeypatch.setattr(SifraEngine, "transcribe", lambda self, *a, **k: TRANSCRIPT)
    monkeypatch.setattr(SifraEngine, "generate_section", lambda self, s, t, n=None: calls(s, t, n))
    at = AppTest.from_file(APP, default_timeout=60).run()
    seeded(at, tmp_path); at.run()
    at.button(key="prepare").click().run()
    assert not at.exception, at.exception
    assert at.session_state["stage"] == "ready", at.session_state["error"]
    return at, calls, ()


def pick(at, key, value):
    """Drive a segmented control through the app's own pending-state hook (AppTest can't map
    format_func labels back to values)."""
    at.session_state["pending"] = {key: value}
    at.run()
    assert not at.exception, at.exception


def edit(at, tab, text):
    pick(at, "tab_sel", tab)
    at.text_area(key=f"edit_{tab}_{at.session_state['nonce'][tab]}").set_value(text).run()
    assert not at.exception, at.exception


def test_full_flow_save_approve_export(tmp_path, monkeypatch):
    at, calls, ps = ready_app(tmp_path, monkeypatch)
    try:
        ss = at.session_state
        assert ss["topic"] == "Photosynthesis Basics"
        assert at.button(key="save").disabled is True            # nothing to save yet
        edit(at, "summary", "## Lecture Summary\n\nTeacher wrote this.")
        assert at.button(key="save").disabled is False           # unsaved edit enables Save
        assert "summary" in [t for t in ("summary",) if ss["docs"][t] != ss["saved"][t]]
        at.button(key="save").click().run()
        assert not at.exception, at.exception
        assert ss["saved"]["summary"].endswith("Teacher wrote this.")
        assert at.button(key="save").disabled is True            # now "all saved"
        # summary has no downstream views -> no extra model calls
        assert len(calls) == 4
        at.button(key="approve").click().run()
        assert ss["approved"] is True and ss["mode"] == "Preview"
        pick(at, "mode", "Edit")
        edit(at, "notes", "# New Title\n\nEdited.")
        assert ss["approved"] is False and ss["topic"] == "New Title"   # title follows notes instantly
    finally:
        pass


def test_transcript_edit_propagates_downstream(tmp_path, monkeypatch):
    at, calls, ps = ready_app(tmp_path, monkeypatch)
    try:
        n0 = len(calls)
        edit(at, "notes", "# Photosynthesis Basics\n\nExtra material added to the notes.")
        at.button(key="save").click().run()
        assert not at.exception, at.exception
        regenerated = sorted(s for s, _ in calls[n0:])
        assert regenerated == ["flashcards", "quizzes", "summary"]  # whole chain refreshed
        assert not at.session_state["stale"]
    finally:
        pass


def test_hand_edited_views_are_never_overwritten(tmp_path, monkeypatch):
    at, calls, ps = ready_app(tmp_path, monkeypatch)
    try:
        edit(at, "summary", "## Lecture Summary\n\nMY OWN SUMMARY.")
        at.button(key="save").click().run()
        n0 = len(calls)
        edit(at, "notes", "# Photosynthesis Basics\n\nNew notes by teacher.")
        at.button(key="save").click().run()
        assert not at.exception, at.exception
        new = calls[n0:]
        assert sorted(s for s, _ in new) == ["flashcards", "quizzes"]  # untouched views regenerate
        assert new[0][1] and "New notes by teacher." in new[0][1]  # ... using the teacher's notes
        assert at.session_state["docs"]["summary"].endswith("MY OWN SUMMARY.")
        assert at.session_state["stale"] == {"summary"}           # flagged, not clobbered
    finally:
        pass


def test_auto_sync_off_marks_stale_only(tmp_path, monkeypatch):
    at, calls, ps = ready_app(tmp_path, monkeypatch)
    try:
        at.session_state["auto_sync"] = False
        n0 = len(calls)
        edit(at, "notes", "# Photosynthesis Basics\n\nEdited notes.")
        at.button(key="save").click().run()
        assert len(calls) == n0
        assert at.session_state["stale"] == {"summary", "flashcards", "quizzes"}
    finally:
        pass


def test_saved_edits_restored_from_cache(tmp_path, monkeypatch):
    at, calls, ps = ready_app(tmp_path, monkeypatch)
    edit(at, "summary", "## Lecture Summary\n\nPersisted edit.")
    at.button(key="save").click().run()
    monkeypatch.setattr(SifraEngine, "transcribe", lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("cached")))
    if True:
        at2 = AppTest.from_file(APP, default_timeout=60).run()
        seeded(at2, tmp_path); at2.run()
        at2.button(key="prepare").click().run()
        assert not at2.exception, at2.exception
        assert at2.session_state["from_cache"] is True
        assert at2.session_state["docs"]["summary"].endswith("Persisted edit.")


def test_review_views_have_requested_order(tmp_path, monkeypatch):
    from sifra.config import TABS

    at, calls, ps = ready_app(tmp_path, monkeypatch)
    view = next(widget for widget in at.segmented_control if widget.key == "tab_sel")
    assert TABS == ("notes", "summary", "flashcards", "quizzes")
    assert [o.split(" ", 1)[-1] for o in view.options] == ["Notes", "Summary", "Flashcards", "Quizzes"]
    assert at.session_state["tab_sel"] == "notes"
    assert "chat_history" not in at.session_state
    assert "ins_scope" not in at.session_state


def test_max_audio_size_defaults_to_100_gb_and_is_capped(monkeypatch):
    from sifra.config import get_max_audio_mb

    monkeypatch.delenv("MAX_AUDIO_MB", raising=False)
    assert get_max_audio_mb() == 102400
    monkeypatch.setenv("MAX_AUDIO_MB", "120000")
    assert get_max_audio_mb() == 102400


def test_not_configured(monkeypatch, tmp_path):
    for k in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_FALLBACK"):
        monkeypatch.delenv(k, raising=False)
    cache.CACHE_DIR = tmp_path / "c"
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert at.session_state["auto_sync"] is True
    assert at.session_state["use_cache"] is True
    assert not any(button.label in {"❔ Tutorial", "⚙ Settings"} for button in at.button)
    seeded(at, tmp_path); at.run()
    at.button(key="prepare").click().run()
    assert at.session_state["stage"] == "error" and at.session_state["failed_phase"] == "verify"
    assert "not set up" in at.session_state["error"]


def test_ai_failure_message(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    cache.CACHE_DIR = tmp_path / "c"
    with patch("sifra.ai.SifraEngine.transcribe", side_effect=RuntimeError("boom 500")):
        at = AppTest.from_file(APP, default_timeout=30).run()
        seeded(at, tmp_path); at.run()
        at.button(key="prepare").click().run()
        assert at.session_state["stage"] == "error" and at.session_state["failed_phase"] == "transcribe"


def test_large_file_is_split_and_stitched_in_parallel(tmp_path, monkeypatch):
    """~11 min of audio forced into 3 s parts: checks ffmpeg splitting + ordered stitching."""
    import sifra.ai as ai
    src = tmp_path / "long.wav"
    make_wav(src, seconds=20, rate=8000)
    monkeypatch.setattr(ai, "SEGMENT_SECONDS", 3)
    monkeypatch.setattr(ai, "SMALL_FILE_BYTES", 1)
    work = tmp_path / "w"; work.mkdir()
    segs = prepare_segments(str(src), str(work), 20.0)
    assert len(segs) >= 6 and all(m == "audio/mpeg" for _, m in segs)
    eng = SifraEngine(ai.EngineConfig(["k"], ["m"]))
    order = []

    def fake_file(self, client, path, mime, name, note):
        idx = int(Path(path).stem.split("_")[1]); order.append(idx)
        import time; time.sleep(0.05 * (6 - idx % 6))      # finish out of order on purpose
        return f"part{idx}"
    monkeypatch.setattr(SifraEngine, "_transcribe_file", fake_file)
    monkeypatch.setattr(SifraEngine, "_with_key", lambda self, op, timeout_ms=0: op(None))
    prog = {}
    out = eng.transcribe(str(src), "audio/wav", "long.wav", ".wav", 20.0, prog)
    assert out.split("\n\n") == [f"part{i}" for i in range(len(segs))]   # stitched in original order
    assert prog["done"] == prog["total"] == len(segs)


def test_video_audio_extraction_with_ffmpeg(tmp_path):
    exe = audio.ffmpeg_exe()
    assert exe is not None
    mp4 = tmp_path / "lecture.mp4"
    subprocess.run(
        [exe, "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=160x120:d=2",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-shortest", str(mp4)],
        check=True, capture_output=True, timeout=30,
    )
    extracted = audio.extract_audio_from_video(str(mp4), "a" * 32, str(tmp_path))
    assert extracted.endswith("_extracted.mp3")
    assert Path(extracted).exists() and Path(extracted).stat().st_size > 0


def test_transcription_page_canonical_transcript_sync_and_preserve(tmp_path, monkeypatch):
    at, calls, _ = ready_app(tmp_path, monkeypatch)
    # Hand-edit summary so it must never be overwritten silently
    edit(at, "summary", "## Lecture Summary\n\nTeacher custom summary.")
    at.button(key="save").click().run()
    assert not at.exception, at.exception

    # Switch to Transcription page and edit canonical transcript
    pick(at, "page_nav", "transcription")
    assert at.session_state["page"] == "transcription"
    n0 = len(calls)
    nonce_tr = at.session_state["nonce"]["transcript"]
    at.text_area(key=f"edit_transcript_{nonce_tr}").set_value(TRANSCRIPT + "\n\nAdded canonical sentence.").run()
    assert not at.exception, at.exception
    assert at.session_state["stale"] == {"notes", "summary", "flashcards", "quizzes"}

    # Save & Sync on Transcription page: untouched views regenerate, hand-edited summary stays untouched & stale
    at.button(key="tr_save").click().run()
    assert not at.exception, at.exception
    regenerated = sorted(s for s, _ in calls[n0:])
    assert regenerated == ["flashcards", "notes", "quizzes"]
    assert at.session_state["docs"]["summary"].endswith("Teacher custom summary.")
    assert at.session_state["stale"] == {"summary"}


def test_text_input_source_generates_materials(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    cache.CACHE_DIR = tmp_path / "cache"
    calls = Calls()
    monkeypatch.setattr(SifraEngine, "transcribe", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not transcribe")))
    monkeypatch.setattr(SifraEngine, "generate_section", lambda self, s, t, n=None: calls(s, t, n))

    at = AppTest.from_file(APP, default_timeout=60).run()
    pick(at, "page_nav", "transcription")
    pick(at, "tr_src_mode_sel", "text")
    at.text_input(key="tr_text_title").set_value("Cell Biology")
    at.text_area(key="tr_text_body").set_value(TRANSCRIPT)
    at.button(key="tr_prepare_text").click().run()
    assert not at.exception, at.exception
    assert at.session_state["stage"] == "ready"
    assert sorted(s for s, _ in calls) == ["flashcards", "notes", "quizzes", "summary"]
    assert at.session_state["docs"]["transcript"].startswith("Today we study photosynthesis.")


def test_ai_chat_page_context_and_seven_commands(tmp_path, monkeypatch):
    from sifra.prompts import CHAT_COMMANDS

    assert len(CHAT_COMMANDS) == 7
    at, _, _ = ready_app(tmp_path, monkeypatch)
    captured = []

    def fake_chat(self, messages, context):
        captured.append((messages, context))
        return "Grounded response based on photosynthesis."

    monkeypatch.setattr(SifraEngine, "chat", fake_chat)
    pick(at, "page_nav", "chat")
    assert at.session_state["page"] == "chat"

    at.button(key="cmd_summarize").click().run()
    assert not at.exception, at.exception
    assert len(captured) == 1
    assert "CANONICAL TRANSCRIPT" in captured[0][1]
    assert "Chlorophyll absorbs light" in captured[0][1]
    assert "STRUCTURED LECTURE NOTES" in captured[0][1]
    assert at.session_state["chat_messages"][-1]["content"] == "Grounded response based on photosynthesis."

    at.chat_input[0].set_value("/explain ATP").run()
    assert not at.exception, at.exception
    assert len(captured) == 2
    assert "Additional teacher focus: ATP" in captured[1][0][-1]["content"]


def test_custom_commands_create_separate_editable_artifacts(tmp_path, monkeypatch):
    from sifra.prompts import CUSTOM_COMMANDS

    assert len(CUSTOM_COMMANDS) == 8
    at, _, _ = ready_app(tmp_path, monkeypatch)
    captured = []

    def fake_chat(self, messages, context):
        instruction = messages[-1]["content"]
        captured.append((instruction, context))
        return f"## Generated\n\nResponse {len(captured)} for the source."

    monkeypatch.setattr(SifraEngine, "chat", fake_chat)
    pick(at, "page_nav", "custom")
    assert at.session_state["page"] == "custom"

    at.button(key="preset_linkedin").click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["artifacts"]) == 1
    first = at.session_state["artifacts"][0]
    assert first["title"] == "LinkedIn captioning post"
    assert "LinkedIn captioning post" in captured[0][0]
    assert "Return polished Markdown" in captured[0][0]
    assert "CANONICAL TRANSCRIPT" in captured[0][1]

    at.button(key="preset_weak-arguments").click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["artifacts"]) == 2
    second = at.session_state["artifacts"][0]
    assert second["id"] != first["id"]
    assert first["content"] != second["content"]

    # Each artefact is independently editable and saveable.
    at.text_area(key=f"artifact_edit_{first['id']}").set_value("# Teacher edited artefact\n\nMy changes.").run()
    assert not at.exception, at.exception
    assert next(a for a in at.session_state["artifacts"] if a["id"] == first["id"])["content"].startswith(
        "# Teacher edited artefact")
    at.button(key=f"save_art_{first['id']}").click().run()
    assert not at.exception, at.exception
    saved = next(a for a in at.session_state["artifacts"] if a["id"] == first["id"])
    assert saved["updated_at"]
    assert saved["content"].startswith("# Teacher edited artefact")

    # The free-form instruction box also produces its own artefact.
    at.text_input(key="custom_title_input").set_value("Debate brief")
    at.text_area(key="custom_instruction_input").set_value(
        "Present three credible counterarguments to the author's central thesis.")
    at.button(key="custom_run").click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["artifacts"]) == 3
    assert at.session_state["artifacts"][0]["title"] == "Debate brief"


def test_custom_artifacts_restore_with_saved_draft(tmp_path, monkeypatch):
    at, _, _ = ready_app(tmp_path, monkeypatch)
    monkeypatch.setattr(SifraEngine, "chat", lambda self, m, c: "## Saved\n\nArtefact body.")
    pick(at, "page_nav", "custom")
    at.button(key="preset_linkedin").click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["artifacts"]) == 1

    monkeypatch.setattr(SifraEngine, "transcribe",
                        lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("cached")))
    at2 = AppTest.from_file(APP, default_timeout=60).run()
    seeded(at2, tmp_path); at2.run()
    at2.button(key="prepare").click().run()
    assert not at2.exception, at2.exception
    assert at2.session_state["from_cache"] is True
    assert len(at2.session_state["artifacts"]) == 1
    assert at2.session_state["artifacts"][0]["title"] == "LinkedIn captioning post"


def test_openrouter_provider_separate_from_transcription(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    eng = SifraEngine(EngineConfig(
        api_keys=[],
        models=["gemini-3.6-flash"],
        llm_provider="openrouter",
        openrouter_api_key="or-test-key",
        openrouter_models=["meta-llama/llama-3.3-70b-instruct:free"],
        transcription_provider="gemini",
    ))
    assert eng.generation_configured is True
    assert eng.transcription_configured is False

    class FakeResp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self):
            return {"choices": [{"message": {"content": "## Lecture Summary\n\nOpenRouter output."}}]}

    seen = {}
    def fake_post(url, headers=None, json=None, timeout=None):
        seen["url"] = url
        seen["model"] = json["model"]
        seen["auth"] = headers["Authorization"]
        return FakeResp()

    with patch("sifra.ai.requests.post", side_effect=fake_post):
        out = eng.generate_section("summary", TRANSCRIPT)
    assert "OpenRouter output." in out
    assert seen["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert seen["model"] == "meta-llama/llama-3.3-70b-instruct:free"
    assert seen["auth"] == "Bearer or-test-key"
