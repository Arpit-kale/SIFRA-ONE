# Sifra One — Teacher Companion

Python/Streamlit port of the Next.js app, with the same editorial look and the same flow:
**upload lecture → Transcripts → Summary → Structured Notes → Quizzes → teacher edits → approve → export.**

## Run
```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add GEMINI_API_KEY (or use .env)
streamlit run app.py
```
`ffmpeg` (optional) enables waveforms for MP3/M4A/AAC; WAV works without it.
Docker: `docker build -t sifra-one . && docker run -p 8501:8501 -e GEMINI_API_KEY=... sifra-one`

## What's new vs. the web app
| Area | Upgrade |
|---|---|
| Speed | Summary, structured notes and quizzes are generated **in parallel** (threads); transcription runs off the UI thread with a live timer |
| Transcription | Long recordings are split into **15-minute parts** and processed with up to **6 parallel workers**. Video audio is extracted once to speech-grade mono MP3, then split with a stream copy instead of a second decode/encode pass |
| Repeat uploads | **SHA-256 content cache** — the same recording loads instantly, no model call (enabled by default; 7-day TTL) |
| Resilience | Multi-key failover, model fallback chain, exponential backoff + jitter on transient errors |
| UI speed | Player/waveform/seek and transcript search are `st.fragment`s, so they don't rerun the whole app; exports are `cache_data`-cached |
| Custom commands | **Open-ended instructions** run against the canonical transcript and study materials. Every response is preserved as its own **editable artefact** (title, Markdown preview/edit, save, delete, individual or bulk `.md` download) — separate from the four standard views. Includes ready-made test commands for LinkedIn captions, weak arguments, assumptions, counterarguments, simplification, critical analysis, Hindi translation and discussion questions |
| AI Chat | Token-by-token streaming replies with conversation history, grounded in the transcript and current materials. Works with Gemini or OpenRouter and behaves like a normal conversational assistant |
| Quizzes | Standard quizzes are **multiple-choice (A–D)** with one correct answer and an explanation. Preview mode is interactive: choose an answer and get immediate feedback plus the reason |
| Editing | Edit / **Split (live preview)** / Preview, undo history, "reset to first draft", transcript search with highlighting |
| Huge files | Up to **100 GB by default** (`MAX_AUDIO_MB`). Streamlit's transfer cap is also set to 100 GB in `.streamlit/config.toml`; the app validates the configured per-file limit. Audio is streamed to disk. With ffmpeg, long recordings are compressed to speech-grade mono and **split into 15-minute parts transcribed in parallel**, then stitched in order. Extracted video audio is used directly for playback so no extra preview encode is needed |
| Save + auto-sync | **Save** button on every view (shows unsaved count; tabs show ● unsaved / ⚠ out of date). Saving persists your edits (restored when you re-open the same recording) and **updates dependent views by default**: transcript → summary → notes/questions. Views you edited by hand are **never overwritten** — they are flagged with an *Update now* button. Titles follow edits instantly; undo via History |
| Audio | Numpy waveform envelope (vectorised), seek slider, duration/bitrate |
| Export | PDF (ReportLab: cover, running headers, page numbers, Unicode fonts), Word, Markdown — approval re-checked server-side |

## Layout
```
app.py            UI, state, pipeline
sifra/ai.py       Gemini engine (failover, retries, parallel)
sifra/audio.py    waveform + duration
sifra/export.py   PDF / DOCX / MD
sifra/ui.py       CSS design system + HTML components
sifra/cache.py    disk cache
tests/            headless UI tests (mocked model) + mock launcher
```
Test: `python -m pytest tests -q`. Preview without an API key: `streamlit run tests/mock_run.py`.

## Custom commands
Open **✨ Custom commands** after preparing a lecture. You can run any of the eight test commands in
one click, or type your own title and open-ended instruction. Each result is saved as a separate,
editable artefact and restored with the same recording's cache.

The eight built-in test commands are:

1. LinkedIn captioning post
2. Find weak arguments
3. Identify assumptions
4. Generate opposing viewpoints
5. Simplify the language
6. Critical analysis
7. Translate the output to Hindi
8. Generate discussion questions

Custom commands are generation-only. Audio/video **transcription remains a separate Gemini step**, and
the canonical transcript keeps its original language. Standard outputs stay in English; a custom
command can explicitly request another language (for example, Hindi).

## Notes
- Model names default to the original app's (`gemini-3.6-flash`, `gemini-3.5-flash`); override with `GEMINI_MODELS`.
- Streamlit has no rich-text widget, so content is edited as Markdown with live preview (instead of Tiptap).
- Big uploads: set the same limit in `.streamlit/config.toml` (`maxUploadSize`, in MB) and, behind nginx, `client_max_body_size`. Streamlit holds an upload in server RAM while it is received, so budget roughly the file size in memory. Install `ffmpeg` for compression/splitting (without it a file must be under Gemini's 2 GB limit).
- The 100 GB upload limit requires matching limits in `MAX_AUDIO_MB`, `server.maxUploadSize`, and any reverse proxy. Ensure the host, proxy, disk, and available memory can support files this large. Streamlit may hold the upload in server memory while receiving it, so this cap is not suitable for every deployment.
- Split points can fall mid-word; the model is told each part belongs to one lecture, but review part boundaries in very long transcripts.
- Like the original, there is no authentication — protect a public deployment.
- Saved drafts contain transcripts; disable with `SIFRA_CACHE=0`.
