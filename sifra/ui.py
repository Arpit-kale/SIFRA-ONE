"""Design system and HTML building blocks for the Sifra One interface."""
from __future__ import annotations

import base64
import html as _html
from functools import lru_cache
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .config import TAB_META, TABS

WAVEFORM_PLAYED = "#b84a24"
WAVEFORM_REMAINING = "#d8d3c8"


def h(s: str) -> str:
    """Collapse an HTML snippet to one line (Markdown treats indented lines as code)."""
    return "".join(line.strip() for line in s.strip().splitlines())


def esc(s: str) -> str:
    return _html.escape(s or "")


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,300..700;1,6..72,300..600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--canvas:#fbf9f5;--paper:#fff;--ink:#1a1a1a;--charcoal:#334155;--muted:#64748b;--line:#e5e3dc;
--line-cool:#e2e8f0;--terra:#b84a24;--terra-deep:#9b3c1b;--terra-soft:#f8ece6;--navy:#1e293b;
--navy-deep:#0f172a;--navy-soft:#f4eee5;--bronze:#a9865b;--bronze-soft:#f4eee5;--success:#4f6f52;--success-soft:#eef3ec;
--heading:'Newsreader',Georgia,serif;--sans:'Plus Jakarta Sans',system-ui,sans-serif;}
html,body,[class*="css"],.stApp{font-family:var(--sans)!important;color:var(--ink);}
.stApp{background:linear-gradient(rgba(251,249,245,.7),rgba(248,246,241,.94)),
repeating-linear-gradient(90deg,transparent 0,transparent 79px,rgba(169,134,91,.035) 80px),var(--canvas);}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"],header[data-testid="stHeader"]{display:none!important;}
.block-container{max-width:1480px;}
::selection{background:#efd2c4;color:#3f1c0e;}

/* ---------- header ---------- */
.sf-header{display:flex;align-items:center;justify-content:space-between;gap:1rem;height:76px;}
.st-key-hdr{border-bottom:1px solid var(--line);margin-bottom:1.15rem;padding-bottom:.25rem;}
.sf-brand{display:flex;align-items:center;gap:.85rem;}
.sf-logo{display:block;width:62px;height:62px;object-fit:contain;border:1px solid rgba(169,134,91,.38);border-radius:14px;background:#08090b;box-shadow:0 3px 8px rgba(15,23,42,.16);}
.sf-name{font-family:var(--heading);font-size:24px;font-weight:600;letter-spacing:-.03em;color:var(--navy);line-height:1;}
.sf-sub{margin-top:5px;font-size:9px;font-weight:700;letter-spacing:.18em;text-transform:uppercase;color:var(--bronze);line-height:1;}
.sf-mid{display:flex;gap:.8rem;align-items:center;font-size:12px;font-weight:500;color:var(--muted);}
.sf-mid .sep{width:1px;height:14px;background:var(--line);}
.sf-pill{display:inline-flex;align-items:center;gap:.5rem;border:1px solid var(--line);border-radius:999px;
padding:7px 13px;font-size:11px;font-weight:600;white-space:nowrap;}
.sf-pill b{width:6px;height:6px;border-radius:50%;background:var(--muted);display:inline-block;}
.sf-pill.working{background:var(--terra-soft);color:var(--terra-deep);border-color:rgba(184,74,36,.2);}
.sf-pill.working b{background:var(--terra);animation:pulse 1.2s infinite;}
.sf-pill.ready{background:var(--bronze-soft);color:#7a5f3d;border-color:rgba(169,134,91,.25);}
.sf-pill.ready b{background:var(--bronze);}
.sf-pill.approved{background:var(--success-soft);color:var(--success);border-color:rgba(79,111,82,.2);}
.sf-pill.approved b{background:var(--success);}
.sf-pill.error{background:#fbefeb;color:#9a3f29;border-color:rgba(201,140,122,.3);}
.sf-pill.error b{background:var(--terra);}
.sf-pill.idle{background:#fdfcf9;color:var(--muted);}
@keyframes pulse{0%,100%{opacity:.35}50%{opacity:1}}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes scan{0%{transform:translateX(-100%)}100%{transform:translateX(300%)}}
@keyframes spin{to{transform:rotate(360deg)}}

/* ---------- typography helpers ---------- */
.eyebrow{color:var(--bronze);font-size:.64rem;font-weight:700;letter-spacing:.18em;text-transform:uppercase;line-height:1.2;}
.serif{font-family:var(--heading);}
.h-card{margin:.5rem 0 0;font-family:var(--heading);font-size:29px;font-weight:500;line-height:1.03;letter-spacing:-.03em;color:var(--navy);}
.p-muted{margin:.45rem 0 .9rem;font-size:12.5px;line-height:1.65;color:var(--muted);max-width:360px;}
.tiny{font-size:9.5px;color:#9a9488;}

/* ---------- cards (keyed containers) ---------- */
.st-key-ingest,.st-key-workspace,.st-key-tr_left,.st-key-tr_right,.st-key-chat_ctx,.st-key-chat_main,.st-key-custom_left,.st-key-custom_main{background:var(--paper);border:1px solid var(--line-cool)!important;border-radius:16px!important;
box-shadow:0 2px 8px rgba(0,0,0,.04);animation:rise .46s cubic-bezier(.2,.8,.2,1) both;padding:.4rem .55rem;}
.st-key-workspace,.st-key-tr_right,.st-key-chat_main,.st-key-custom_main{animation-delay:.1s;min-height:680px;}
.st-key-custom_main [data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--line)!important;border-radius:12px!important;background:#fdfcf9;}
.st-key-custom_left [data-testid="stTextArea"] textarea{background:#fdfcf9!important;}
.st-key-navrow{margin:-.45rem 0 .9rem;}
.st-key-navrow [data-testid="stSegmentedControl"] button{padding:.45rem .95rem!important;}
.cmd-card{border:1px solid var(--line);background:#fdfcf9;border-radius:10px;padding:.45rem .65rem;margin-bottom:.35rem;}
.cmd-card b{font-size:11.5px;color:var(--navy);}
.cmd-card span{display:block;font-size:10px;color:var(--muted);}
.ctx-row{display:flex;justify-content:space-between;align-items:center;padding:.35rem .5rem;border-bottom:1px solid var(--line);font-size:11.5px;}
.ctx-row:last-child{border-bottom:0;}
.st-key-pipeline [data-testid="stMarkdownContainer"]{padding-bottom:1rem;}
.st-key-pipeline{background:var(--paper);border:1px solid var(--line-cool);border-radius:13px;padding:.6rem .8rem 1rem;margin-top:.6rem;}
[data-testid="stFileUploaderDropzone"]{border:1.5px dashed #d4d0c5!important;background:#fdfcf9!important;border-radius:13px!important;padding:1.1rem!important;transition:.2s;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:rgba(169,134,91,.7)!important;background:#fcfaf5!important;}
[data-testid="stFileUploaderDropzone"] button{border-radius:8px!important;}
[data-testid="stFileUploader"] small{font-size:10px!important;}

/* ---------- buttons ---------- */
.stButton>button,.stDownloadButton>button,[data-testid="stPopover"]>button{border-radius:9px!important;font-weight:600!important;
font-size:12.5px!important;border:1px solid var(--line)!important;background:#fff!important;color:var(--charcoal)!important;
transition:all .18s ease;min-height:2.6rem;}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stPopover"]>button:hover{border-color:rgba(169,134,91,.5)!important;background:#fcfaf6!important;color:var(--navy)!important;}
.stButton>button[kind="primary"]{background:var(--terra)!important;color:#fff!important;border-color:var(--terra)!important;
box-shadow:0 5px 16px rgba(184,74,36,.18);min-height:2.8rem;}
.stButton>button[kind="primary"]:hover{background:var(--terra-deep)!important;transform:translateY(-1px);color:#fff!important;}
.stButton>button:disabled,.stDownloadButton>button:disabled{background:#ede9e1!important;color:#9a9488!important;box-shadow:none;transform:none;}
.st-key-approve button{background:var(--navy)!important;color:#fbf7ef!important;border-color:var(--navy)!important;box-shadow:0 3px 10px rgba(30,41,59,.13);}
.st-key-approve button:hover{background:var(--navy-deep)!important;color:#fff!important;}
.st-key-approve button:disabled{background:var(--success-soft)!important;color:var(--success)!important;border-color:rgba(79,111,82,.2)!important;opacity:1;}

/* ---------- segmented navigation ---------- */
[data-testid="stButtonGroup"]{width:100%;}
[data-testid="stButtonGroup"] [role="radiogroup"],[data-testid="stButtonGroup"]>div>div{gap:2px;flex-wrap:wrap;}
[data-testid="stButtonGroup"] button{font-size:12.5px!important;font-weight:600!important;border-radius:9px!important;}

/* ---------- document typography ---------- */
.st-key-docview [data-testid="stMarkdownContainer"],.doc{font-size:.965rem;line-height:1.85;letter-spacing:-.006em;color:var(--ink);}
.st-key-docview h1,.doc h1{font-family:var(--heading)!important;font-weight:500!important;font-size:clamp(2rem,3vw,2.6rem)!important;letter-spacing:-.035em!important;line-height:1.08!important;color:var(--navy);padding:.35rem 0 0!important;}
.st-key-docview h2,.doc h2{font-family:var(--heading)!important;font-weight:500!important;font-size:1.6rem!important;letter-spacing:-.025em!important;color:var(--charcoal);margin-top:1.4rem!important;}
.st-key-docview h3,.doc h3{font-family:var(--heading)!important;font-weight:600!important;font-size:1.28rem!important;color:var(--charcoal);}
.st-key-docview strong{color:var(--charcoal);font-weight:680;}
.st-key-docview li::marker{color:var(--terra);font-weight:600;}
.st-key-docview blockquote{border-left:2px solid var(--terra)!important;background:linear-gradient(90deg,rgba(248,236,230,.72),transparent);
padding:.8rem 1.1rem!important;font-family:var(--heading);font-style:italic;font-size:1.15rem;color:#485568;}
.doc p{margin:0 0 .9em;} .doc mark{background:#f6d9b8;color:#3f1c0e;border-radius:3px;padding:0 2px;}
.doc-end{display:flex;align-items:center;gap:.8rem;margin-top:1.4rem;
font-size:8.5px;font-weight:600;letter-spacing:.13em;text-transform:uppercase;color:#aaa397;}
.doc-end::before,.doc-end::after{content:"";height:1px;flex:1;background:var(--line);}
textarea{font-family:var(--sans)!important;font-size:.93rem!important;line-height:1.7!important;color:var(--ink)!important;}
[data-testid="stTextArea"] textarea{background:#fff!important;border:1px solid var(--line)!important;border-radius:10px!important;}
[data-testid="stTextArea"] textarea:focus{border-color:var(--terra)!important;box-shadow:0 0 0 2px rgba(184,74,36,.12)!important;}

/* ---------- warm parchment polish ---------- */
.st-key-hdr{background:rgba(251,249,245,.94);position:sticky;top:0;z-index:20;backdrop-filter:blur(14px);}
.st-key-ingest:hover,.st-key-workspace:hover,.st-key-pipeline:hover,.st-key-tr_left:hover,.st-key-tr_right:hover,.st-key-chat_ctx:hover,.st-key-chat_main:hover,.st-key-custom_left:hover,.st-key-custom_main:hover{border-color:rgba(169,134,91,.38)!important;
box-shadow:0 8px 24px rgba(51,65,85,.055)!important;}
[data-testid="stSegmentedControl"] button{border:0!important;color:var(--muted)!important;}
[data-testid="stSegmentedControl"] button[aria-checked="true"]{background:var(--terra-soft)!important;color:var(--terra-deep)!important;
box-shadow:inset 0 0 0 1px rgba(184,74,36,.12);}
[data-testid="stPopover"]>button{min-height:2.6rem;}
[data-testid="stPopover"] [role="dialog"],[data-testid="stPopover"] [data-testid="stVerticalBlock"]{border-radius:12px;}
[data-testid="stSlider"] [data-baseweb="slider"]>div>div>div{background:var(--terra)!important;}
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton"] button{background:var(--terra)!important;color:#fff!important;
border-color:var(--terra)!important;}
.st-key-workspace [data-testid="stSegmentedControl"]{margin:.2rem 0 .8rem;}

/* ---------- ws header, chips, cards ---------- */
.ws-title{margin:.35rem 0 0;font-family:var(--heading);font-size:32px;font-weight:500;line-height:1.05;letter-spacing:-.03em;color:var(--navy);
white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%;}
.ws-meta{margin:.4rem 0 .9rem;font-size:10px;color:var(--muted);display:flex;gap:.55rem;flex-wrap:wrap;align-items:center;}
.ws-meta i{width:3px;height:3px;border-radius:50%;background:#c0b8aa;display:inline-block;}
.chip{display:inline-flex;align-items:center;gap:.35rem;border:1px solid var(--line);background:#faf8f3;border-radius:999px;
padding:4px 10px;font-size:9px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);}
.chip.ok{background:var(--success-soft);color:var(--success);border-color:rgba(79,111,82,.2);}
.chip.warn{background:var(--bronze-soft);color:#7a5f3d;border-color:rgba(169,134,91,.25);}
.chip.err{background:var(--terra-soft);color:var(--terra-deep);border-color:rgba(184,74,36,.2);}
.tabcap{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--line);background:#fdfcf9;
padding:.55rem .9rem;margin:.4rem 0 .8rem;font-size:9px;font-weight:700;letter-spacing:.13em;text-transform:uppercase;color:#887f72;border-radius:8px;}
.tabcap .dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--navy);margin-right:.5rem;}
.tabcap span.r{font-weight:500;letter-spacing:.02em;text-transform:none;color:#9a9488;}
.audio-chips{display:flex;gap:.4rem;flex-wrap:wrap;margin:.2rem 0 .5rem;}
.note{display:flex;gap:.55rem;align-items:flex-start;text-align:left;border:1px solid rgba(184,74,36,.2);background:var(--terra-soft);border-radius:9px;
padding:.6rem .8rem;font-size:11px;line-height:1.5;color:var(--terra-deep);margin:.5rem 0;}
.note.ok{border-color:rgba(79,111,82,.2);background:var(--success-soft);color:#3f5942;}
.note.info{border-color:rgba(169,134,91,.25);background:var(--bronze-soft);color:#6b5436;}

/* ---------- pipeline ---------- */
.pl-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:.9rem;}
.pl-title{font-family:var(--heading);font-size:20px;font-weight:500;letter-spacing:-.02em;color:var(--charcoal);margin-top:6px;line-height:1;}
.pl-step{position:relative;display:flex;gap:.75rem;padding-bottom:1rem;}
.pl-step:last-child{padding-bottom:0;}
.pl-step:not(:last-child)::after{content:"";position:absolute;left:10px;top:23px;bottom:0;width:1px;background:var(--line);}
.pl-step.complete:not(:last-child)::after{background:#d7e1d2;}
.pl-dot{position:relative;z-index:1;width:21px;height:21px;border-radius:50%;border:1px solid var(--line);background:#fbfaf7;color:#a09a8e;
display:grid;place-items:center;font-size:9px;font-weight:700;flex-shrink:0;margin-top:2px;}
.pl-step.complete .pl-dot{background:var(--success-soft);color:var(--success);border-color:rgba(79,111,82,.25);}
.pl-step.active .pl-dot,.pl-step.error .pl-dot{background:var(--terra-soft);color:var(--terra);border-color:rgba(184,74,36,.25);}
.pl-step.active .pl-dot::after{content:"";width:11px;height:11px;border-radius:50%;border:2px solid var(--terra);border-top-color:transparent;animation:spin .8s linear infinite;position:absolute;}
.pl-step.active .pl-dot span{opacity:0;}
.pl-label{font-size:11px;font-weight:600;line-height:1.3;color:var(--charcoal);margin-top:2px;}
.pl-step.pending .pl-label{color:#8a8478;} .pl-step.error .pl-label{color:var(--terra-deep);}
.pl-desc{font-size:10px;line-height:1.5;color:var(--muted);margin-top:2px;}

/* ---------- persona ---------- */
.persona{position:relative;overflow:hidden;border-radius:13px;background:var(--navy);color:#f7f3e9;padding:1.25rem;margin-top:.2rem;}
.persona::before{content:"";position:absolute;right:-36px;top:-40px;width:128px;height:128px;border-radius:50%;border:1px solid rgba(255,255,255,.1);}
.persona .t{font-family:var(--heading);font-size:24px;font-weight:300;line-height:1.13;letter-spacing:-.025em;color:#fbf7ef;margin-top:1rem;}
.persona .t em{color:#e0c2aa;}
.persona p{font-size:10.5px;line-height:1.65;color:#b9c2c8;margin:.7rem 0 0;}
.persona .tag{display:inline-block;margin:.9rem .3rem 0 0;border:1px solid rgba(255,255,255,.1);background:rgba(255,255,255,.045);border-radius:999px;padding:3px 9px;font-size:8.5px;font-weight:600;color:#d6dcd4;}
.persona .foot{margin-top:1rem;border-top:1px solid rgba(255,255,255,.1);padding-top:.8rem;font-size:9.5px;color:#aeb8bf;}
.persona .eb{font-size:9px;font-weight:700;letter-spacing:.16em;text-transform:uppercase;color:#d5a886;}

/* ---------- empty / processing ---------- */
.empty{max-width:470px;margin:3rem auto;position:relative;}
.empty .card{background:#fdfcf9;border:1px solid var(--line-cool);border-radius:14px;padding:2rem 2.2rem;box-shadow:0 2px 8px rgba(0,0,0,.04);position:relative;}
.empty .bar{width:36px;height:3px;border-radius:99px;background:var(--terra);margin:0 auto;}
.empty h2{text-align:center;font-family:var(--heading);font-size:36px;font-weight:500;line-height:1.03;letter-spacing:-.035em;color:var(--navy);margin:.7rem 0;}
.empty h2 em{color:#7a5f3d;} .empty .lead{text-align:center;font-size:12px;line-height:1.7;color:var(--muted);max-width:340px;margin:0 auto 1.3rem;}
.empty .row{display:flex;align-items:center;gap:.8rem;padding:.5rem;border-radius:8px;border:1px solid transparent;transition:.15s;}
.empty .row:hover{border-color:var(--line);background:#fff;}
.empty .ic{width:28px;height:28px;border:1px solid var(--line);border-radius:6px;background:#fff;display:grid;place-items:center;font-size:13px;}
.empty .rt{font-size:11px;font-weight:600;color:var(--charcoal);} .empty .rd{font-size:10px;color:#918b7f;}
.empty .n{margin-left:auto;font-family:var(--heading);font-style:italic;color:#c2b9aa;}
.empty .foot{margin-top:1.3rem;border-top:1px solid var(--line);padding-top:1rem;text-align:center;font-size:9px;font-weight:700;letter-spacing:.13em;text-transform:uppercase;color:#9b9488;}
.empty.err .card{border-color:rgba(184,74,36,.2);background:#fdf9f5;text-align:center;}
.proc{max-width:520px;margin:2.5rem auto;text-align:center;}
.proc .spin{width:44px;height:44px;margin:0 auto;border-radius:50%;border:1px solid rgba(169,134,91,.2);background:var(--bronze-soft);display:grid;place-items:center;}
.proc .spin::after{content:"";width:20px;height:20px;border-radius:50%;border:2px solid #9a7448;border-top-color:transparent;animation:spin .9s linear infinite;}
.proc h2{font-family:var(--heading);font-size:32px;font-weight:500;line-height:1.04;letter-spacing:-.035em;color:var(--navy);margin:.5rem 0;}
.proc h2 em{color:#7a5f3d;} .proc .lead{font-size:12px;line-height:1.7;color:var(--muted);max-width:380px;margin:0 auto;}
.skel{margin-top:1.6rem;text-align:left;background:#fdfcf9;border:1px solid var(--line);border-radius:13px;padding:1.4rem 1.8rem;box-shadow:0 2px 8px rgba(0,0,0,.04);}
.sk{position:relative;overflow:hidden;height:10px;border-radius:99px;background:#f0ece4;margin:.7rem 0;}
.sk::after{content:"";position:absolute;inset:0;background:linear-gradient(90deg,transparent,rgba(184,74,36,.09),transparent);animation:scan 2.4s ease-in-out infinite;}
.sk.t{height:22px;border-radius:5px;background:#ece6da;width:58%;}
.secs{display:flex;justify-content:center;gap:.5rem;margin-top:1rem;flex-wrap:wrap;}
.timer{margin-top:.9rem;font-size:9px;font-weight:600;letter-spacing:.12em;text-transform:uppercase;color:#9a9488;}

.sf-footer{margin-top:1.6rem;border-top:1px solid var(--line);padding-top:.9rem;display:flex;justify-content:space-between;flex-wrap:wrap;gap:.5rem;font-size:9px;color:#9a9488;}
.sf-footer b{font-family:var(--heading);font-size:15px;font-weight:400;color:var(--charcoal);margin-right:.6rem;}
.sf-footer span.u{font-weight:600;letter-spacing:.12em;text-transform:uppercase;}
@media(max-width:900px){.sf-mid{display:none}}
@media(max-width:768px){.sf-pill{font-size:10px;padding:5px 10px}.ws-title{font-size:24px}.sf-logo{width:54px;height:54px}}
@media(prefers-reduced-motion:reduce){*{animation-duration:.01ms!important;animation-iteration-count:1!important;}}
"""


def inject_css() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


@lru_cache(maxsize=1)
def _logo_data_uri() -> str:
    logo_path = Path(__file__).resolve().parent.parent / "Logo.jpg"
    encoded = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


# ---------------------------------------------------------------- components
def header(status_label: str, tone: str, date_label: str, section_label: str = "Lecture workspace") -> str:
    return h(f"""
    <div class="sf-header">
      <div class="sf-brand"><img class="sf-logo" src="{_logo_data_uri()}" alt="Sifra One logo">
        <div><div class="sf-name">Sifra One</div><div class="sf-sub">Teacher Companion</div></div></div>
      <div class="sf-mid"><span class="eyebrow" style="letter-spacing:.16em">{esc(section_label)}</span>
        <span class="sep"></span><span>{esc(date_label)}</span></div>
      <div class="sf-pill {tone}" role="status"><b></b>{esc(status_label)}</div>
    </div>""")


PHASES = [
    ("verify", "Audio upload & verification", "Your recording is checked before anything begins.",
     "Reading and verifying the recording.", "The recording is clear and ready."),
    ("transcribe", "Speech transcription", "Every spoken idea will be captured in full.",
     "Listening closely and capturing the words.", "A complete transcript is ready to review."),
    ("compose", "Sifra One content processing", "Notes, summary, flashcards, and quizzes follow.",
     "Organising the lecture into learning material.", "All four views have been prepared."),
    ("review", "Ready for teacher review", "Your edits and approval come last.",
     "The material is ready for your considered review.", "Reviewed and approved by the teacher."),
]


def phase_state(key: str, stage: str, approved: bool, failed: str | None) -> str:
    if stage in ("empty",):
        return "pending"
    if stage == "error" and failed:
        order = {"verify": 0, "transcribe": 1, "compose": 2, "review": 3}
        fi, ki = order[failed], order[key]
        return "error" if ki == fi else ("complete" if ki < fi else "pending")
    if key == "verify":
        return "active" if stage == "verifying" else "complete"
    if key == "transcribe":
        return {"selected": "pending", "verifying": "pending", "transcribing": "active"}.get(stage, "complete")
    if key == "compose":
        if stage in ("selected", "verifying", "transcribing"):
            return "pending"
        return "active" if stage == "composing" else "complete"
    if stage == "ready":
        return "complete" if approved else "active"
    return "pending"


def pipeline(stage: str, approved: bool, failed: str | None) -> str:
    working = stage in ("verifying", "transcribing", "composing")
    if stage == "ready" and approved:
        pill, cls = "Review complete", "ok"
    elif stage == "ready":
        pill, cls = "Awaiting review", "warn"
    elif stage == "error":
        pill, cls = "Paused", "err"
    elif working:
        pill, cls = "In progress", "warn"
    elif stage == "selected":
        pill, cls = "Ready to begin", ""
    else:
        pill, cls = "Not started", ""
    steps = []
    for i, (key, label, waiting, working_t, done) in enumerate(PHASES, 1):
        s = phase_state(key, stage, approved, failed)
        desc = {"complete": done, "active": working_t, "error": "This phase needs another attempt."}.get(s, waiting)
        mark = "✓" if s == "complete" else ("!" if s == "error" else str(i))
        steps.append(f'<div class="pl-step {s}"><div class="pl-dot"><span>{mark}</span></div>'
                     f'<div><div class="pl-label">{label}</div><div class="pl-desc">{desc}</div></div></div>')
    return h(f"""<div class="pl-head"><div><div class="eyebrow">Preparation journey</div>
      <div class="pl-title">From listening to learning</div></div><span class="chip {cls}">{pill}</span></div>
      {''.join(steps)}""")


def persona() -> str:
    tags = "".join(f'<span class="tag">✓ {t}</span>' for t in ("Source-faithful", "Teacher-led", "Clarity first"))
    return h(f"""<div class="persona"><div class="eb">✒ Sifra One's approach</div>
      <div class="t">Prepared with care.<br><em>Decided by you.</em></div>
      <p>Sifra One stays close to the source, flags uncertainty, and leaves every editorial choice in the teacher's hands.</p>
      <div>{tags}</div><div class="foot">🛡 Nothing is exported until it carries your approval.</div></div>""")


def empty_state(has_file: bool, error: str | None) -> str:
    if error:
        return h(f"""<div class="empty err"><div class="card"><div style="font-size:26px">⚠️</div>
        <h2 style="font-size:28px">That recording needs another look.</h2>
        <p class="lead">{esc(error)}</p>
        <div class="foot" style="border:0;padding:0">{'Use “Try preparing again” in the left panel.' if has_file else 'Choose a new recording to begin again.'}</div>
        </div></div>""")
    rows = "".join(
        f'<div class="row"><div class="ic">{m.icon}</div><div><div class="rt">{m.label}</div>'
        f'<div class="rd">{m.description}</div></div><div class="n">0{i}</div></div>'
        for i, m in enumerate(TAB_META.values(), 1))
    return h(f"""<div class="empty"><div class="card"><div class="bar"></div>
      <div style="text-align:center;margin-top:1.4rem"><div class="eyebrow">Your document workspace</div></div>
      <h2>Your lecture, <em>given room to breathe.</em></h2>
      <p class="lead">Add a recording to begin. Four connected views will gather here, ready for your edits, your judgement, and your approval.</p>
      {rows}<div class="foot">🎧 {'Ready when you are' if has_file else 'Waiting for a recording'}</div></div></div>""")


def processing_state(stage: str, elapsed: float, done: set[str], from_cache: bool = False, detail: str = "") -> str:
    titles = {
        "verifying": ("Phase 01 · Verification", "Reading your <em>lecture in.</em>",
                      "Sifra One is checking the recording before anything begins."),
        "transcribing": ("Phase 02 · Transcription", "Listening for <em>every idea.</em>",
                         "Sifra One is moving through the recording carefully, preserving the lecture's natural language and flagging anything uncertain."),
        "composing": ("Phase 03 · Composition", "Shaping your <em>learning material.</em>",
                      "The transcript is ready. Notes, summary, flashcards, and quizzes are being prepared in parallel."),
    }
    eb, title, lead = titles.get(stage, titles["transcribing"])
    chips = ""
    if stage == "composing":
        chips = '<div class="secs">' + "".join(
            f'<span class="chip {"ok" if s in done else "warn"}">{"✓" if s in done else "…"} {TAB_META[s].short}</span>'
            for s in TABS) + "</div>"
    m, s = divmod(int(elapsed), 60)
    return h(f"""<div class="proc"><div class="spin"></div><div class="eyebrow" style="margin-top:1rem">{eb}</div>
      <h2>{title}</h2><p class="lead">{lead}</p>{chips}
      <div class="skel"><div class="sk t"></div><div class="sk" style="width:100%"></div><div class="sk" style="width:93%"></div>
      <div class="sk" style="width:97%"></div><div class="sk" style="width:65%"></div>
      <div style="border-top:1px solid var(--line);margin-top:1rem;padding-top:.5rem">
      <div class="sk" style="width:88%"></div><div class="sk" style="width:76%"></div><div class="sk" style="width:62%"></div></div></div>
      <div class="timer">Elapsed {m}:{s:02d} · {esc(detail) if detail else "longer recordings take a little more time"}</div></div>""")


def footer(version: str = "") -> str:
    build = f'<span class="u">v{esc(version)}</span>' if version else ""
    return h(f"""<div class="sf-footer"><div><b>Sifra One</b> <span class="u">Teacher Companion</span> {build}</div>
      <div>A considered workspace for the classroom.</div></div>""")


def waveform_figure(peaks: np.ndarray, progress: float) -> go.Figure:
    n = len(peaks)
    played = int(round(progress * n))
    colours = [WAVEFORM_PLAYED if i < played else WAVEFORM_REMAINING for i in range(n)]
    fig = go.Figure()
    for sign in (1, -1):
        fig.add_bar(x=np.arange(n), y=sign * peaks, marker_color=colours, hoverinfo="skip", marker_line_width=0)
    fig.update_layout(
        height=78, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, bargap=0.28, barmode="overlay",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", dragmode=False,
        xaxis=dict(visible=False, fixedrange=True), yaxis=dict(visible=False, fixedrange=True, range=[-1.05, 1.05]),
    )
    return fig


