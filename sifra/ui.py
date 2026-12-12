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


# ---------------------------------------------------------------- icons (Lucide)
ICONS = {
    "folder": '<path d="M4 20h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>',
    "mic": '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><path d="M12 19v3"/>',
    "message": '<path d="M7.9 20A9 9 0 1 0 4 16.1L2 22Z"/>',
    "sparkles": '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>',
    "file-text": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/><path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/>',
    "align-left": '<path d="M21 6H3"/><path d="M15 12H3"/><path d="M17 18H3"/>',
    "layers": '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m2 12 8.58 3.91a2 2 0 0 0 1.66 0L21 12"/><path d="m2 17 8.58 3.91a2 2 0 0 0 1.66 0L21 17"/>',
    "list-checks": '<path d="m3 17 2 2 4-4"/><path d="m3 7 2 2 4-4"/><path d="M13 6h8"/><path d="M13 12h8"/><path d="M13 18h8"/>',
    "help": '<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><path d="M12 17h.01"/>',
    "sliders": '<path d="M4 21v-7"/><path d="M4 10V3"/><path d="M12 21v-9"/><path d="M12 8V3"/><path d="M20 21v-5"/><path d="M20 12V3"/><path d="M2 14h4"/><path d="M10 8h4"/><path d="M18 16h4"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5"/><path d="M12 3v15"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "check-circle": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m22 4-10 10.01-3-3"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1Z"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/><path d="M12 15V3"/>',
    "history": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>',
    "save": '<path d="M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7"/><path d="M7 3v4a1 1 0 0 0 1 1h7"/>',
    "refresh": '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M3 21v-5h5"/>',
    "trash": '<path d="M3 6h18"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><path d="M10 11v6"/><path d="M14 11v6"/>',
    "plus": '<path d="M5 12h14"/><path d="M12 5v14"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "book": '<path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/>',
    "film": '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M7 3v18"/><path d="M17 3v18"/><path d="M3 7.5h4"/><path d="M3 12h18"/><path d="M3 16.5h4"/><path d="M17 7.5h4"/><path d="M17 16.5h4"/>',
    "headphones": '<path d="M3 14h3a2 2 0 0 1 2 2v3a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-7a9 9 0 0 1 18 0v7a2 2 0 0 1-2 2h-1a2 2 0 0 1-2-2v-3a2 2 0 0 1 2-2h3"/>',
    "notes": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/><path d="M14 2v6h6"/><path d="M8 13h8"/><path d="M8 17h5"/>',
    "arrow-right": '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
    "x": '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
}


def icon(name: str, size: int = 16, cls: str = "") -> str:
    """Inline Lucide-style icon (uniform 1.75px stroke, currentColor)."""
    body = ICONS.get(name, ICONS["info"])
    return (f'<svg class="ic-svg {cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true" focusable="false">{body}</svg>')


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,300..700;1,6..72,300..600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{
  --canvas:#fbf9f5;--paper:#fff;--ink:#1a1a1a;--text:#2e2a26;--muted:#5f5a52;--soft:#777168;
  --line:#e5e3dc;--line-strong:#d8d3c8;--surface:#f4f1ea;--surface-2:#fbf9f5;
  --accent:#b84a24;--accent-deep:#9b3c1b;--accent-soft:#f8ece6;--accent-line:#e6c6b6;
  --terra:#b84a24;--terra-soft:#f8ece6;--terra-line:#e6c6b6;
  --success:#4f6f52;--success-soft:#eef3ec;--success-line:#cfdcc9;
  --warn:#a9865b;--warn-soft:#f6f0e6;--warn-line:#dfcfb5;--danger:#a33b2a;
  --radius:12px;--shadow:0 1px 2px rgba(60,45,32,.04),0 10px 26px rgba(60,45,32,.06);
  --heading:'Newsreader',Georgia,serif;--sans:'Plus Jakarta Sans',Inter,system-ui,sans-serif;
}
html,body,[class*="css"],.stApp{font-family:var(--sans)!important;color:var(--text);
-webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale;}
.stApp{background:var(--canvas);}
*{scrollbar-width:thin;scrollbar-color:#d8d3c8 transparent;}
::-webkit-scrollbar{width:9px;height:9px;}
::-webkit-scrollbar-thumb{background:#d8d3c8;border-radius:999px;border:2px solid var(--canvas);}
::-webkit-scrollbar-thumb:hover{background:#9a948a;}
::-webkit-scrollbar-track{background:transparent;}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"],header[data-testid="stHeader"],
[data-testid="stAppDeployButton"],[data-testid="manage-app-button"],[data-testid="stStatusWidget"],
[data-testid="stSidebarCollapseButton"]{display:none!important;}
.block-container{max-width:1440px;padding:1.15rem 2.4rem 2.4rem!important;}
::selection{background:#f1ddd2;color:#6f2a14;}
svg.ic-svg{display:inline-block;vertical-align:-.16em;flex:none;}

/* ---------- sidebar shell ---------- */
[data-testid="stSidebar"]{background:var(--paper)!important;border-right:1px solid var(--line);
width:248px!important;min-width:248px!important;max-width:248px!important;overflow-x:hidden;}
[data-testid="stSidebarResizeHandle"]{display:none!important;}
[data-testid="stSidebar"]>div:first-child{width:248px!important;}
[data-testid="stSidebarContent"]{padding:1.1rem .85rem 1rem;}
[data-testid="stSidebarHeader"]{display:none!important;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.44rem;}
.sf-brand-card{display:flex;align-items:center;gap:.6rem;padding:.15rem .2rem 1rem;}
.sf-brand-logo{width:36px;height:36px;object-fit:contain;border-radius:9px;border:1px solid var(--line);background:#1a1a1a;}
.sf-brand-name{font-size:14px;font-weight:700;letter-spacing:-.02em;color:var(--ink);line-height:1.1;}
.sf-brand-sub{margin-top:3px;font-size:8px;font-weight:700;letter-spacing:.16em;text-transform:uppercase;color:var(--soft);}
.nav-label{padding:.85rem .55rem .32rem;font-size:8.5px;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:#9a948a;}
[data-testid="stSidebar"] [data-testid="stButton"] button{justify-content:flex-start!important;gap:.55rem;text-align:left;font-size:12px!important;
font-weight:600!important;padding:.52rem .68rem!important;min-height:2.4rem!important;border-radius:9px!important;}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]{background:var(--accent-soft)!important;color:var(--accent)!important;
border:1px solid var(--accent-line)!important;box-shadow:none!important;transform:none!important;}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="tertiary"]{background:transparent!important;border:1px solid transparent!important;
color:var(--muted)!important;}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="tertiary"]:hover{background:var(--surface)!important;color:var(--ink)!important;}
[data-testid="stSidebar"] [data-testid="stPopoverButton"]{justify-content:flex-start!important;font-size:11.5px!important;
min-height:2.35rem!important;background:var(--surface-2)!important;}
.stElementContainer:has(.sf-side-foot){margin-top:auto;}
[data-testid="stSidebarUserContent"]{display:flex;flex-direction:column;min-height:calc(100vh - 2.2rem);}
[data-testid="stSidebarUserContent"]>div{display:flex;flex-direction:column;flex:1;}
.sf-side-foot{border-top:1px solid var(--line);padding:.85rem .35rem 0;}
.sf-side-foot .row{display:flex;align-items:center;justify-content:space-between;font-size:9px;color:var(--soft);}
.sf-side-foot .tag{font-size:7.5px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#9a948a;white-space:nowrap;}
.sf-side-foot .ver{font-size:9px;font-weight:700;color:var(--muted);border:1px solid var(--line);border-radius:999px;padding:2px 7px;}

/* ---------- top bar ---------- */
.sf-header{display:flex;align-items:center;justify-content:space-between;gap:1rem;height:50px;}
.st-key-hdr{border-bottom:1px solid var(--line);margin-bottom:1.15rem;background:rgba(251,249,245,.9);
position:sticky;top:0;z-index:20;backdrop-filter:blur(12px);}
.crumbs{display:flex;align-items:center;gap:.5rem;font-size:12px;color:var(--soft);font-weight:500;}
.crumbs .root{color:#9a948a;font-weight:500;}
.crumbs b{color:var(--ink);font-weight:600;}
.crumbs .sep{color:var(--line-strong);}
.hdr-right{display:flex;align-items:center;gap:.85rem;}
.hdr-date{font-size:10.5px;font-weight:500;color:#9a948a;letter-spacing:.01em;white-space:nowrap;}
.sf-pill{display:inline-flex;align-items:center;gap:.45rem;border:1px solid var(--line);border-radius:999px;
padding:5px 11px;font-size:10.5px;font-weight:600;white-space:nowrap;background:#fff;color:var(--muted);}
.sf-pill b{width:6px;height:6px;border-radius:50%;background:#9a948a;display:inline-block;}
.sf-pill.working{background:var(--accent-soft);color:var(--accent);border-color:var(--accent-line);}
.sf-pill.working b{background:var(--accent);animation:pulse 1.2s infinite;}
.sf-pill.ready{background:var(--success-soft);color:var(--success);border-color:var(--success-line);}
.sf-pill.ready b{background:var(--success);}
.sf-pill.approved{background:#f8ece6;color:var(--accent-deep);border-color:var(--accent-line);}
.sf-pill.approved b{background:var(--accent);}
.sf-pill.error{background:#fbf0ec;color:var(--danger);border-color:#e6c6b6;}
.sf-pill.error b{background:var(--danger);}
.sf-pill.idle{background:#fff;color:var(--soft);}
@keyframes pulse{0%,100%{opacity:.35}50%{opacity:1}}
@keyframes rise{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
@keyframes scan{0%{transform:translateX(-100%)}100%{transform:translateX(300%)}}
@keyframes spin{to{transform:rotate(360deg)}}

/* ---------- type ---------- */
.eyebrow{color:var(--soft);font-size:.62rem;font-weight:700;letter-spacing:.15em;text-transform:uppercase;line-height:1.2;}
.serif{font-family:var(--heading);}
.h-card{margin:.45rem 0 0;font-family:var(--sans);font-size:19px;font-weight:700;line-height:1.2;letter-spacing:-.02em;color:var(--ink);}
.p-muted{margin:.4rem 0 .85rem;font-size:11.5px;line-height:1.6;color:var(--muted);max-width:360px;}
.tiny{font-size:9.5px;color:#9a948a;}

/* ---------- cards ---------- */
.st-key-ingest,.st-key-workspace,.st-key-tr_left,.st-key-tr_right,.st-key-chat_ctx,.st-key-chat_main,
.st-key-custom_left,.st-key-custom_main{background:var(--paper);border:1px solid var(--line)!important;border-radius:14px!important;
box-shadow:var(--shadow);animation:rise .35s ease both;padding:1.05rem 1.15rem;}
.st-key-workspace,.st-key-tr_right,.st-key-chat_main,.st-key-custom_main{animation-delay:.06s;min-height:660px;}
.st-key-custom_main [class*="st-key-art_"]{border-color:var(--line)!important;border-radius:10px!important;
background:var(--surface-2)!important;padding:.65rem .7rem;}
[class*="st-key-preset_"] button{font-size:11px!important;min-height:2.3rem!important;
padding:.5rem .7rem!important;gap:.45rem!important;justify-content:flex-start!important;}
[class*="st-key-preset_"] button p{font-size:11px!important;line-height:1.25!important;white-space:normal!important;text-align:left!important;}
[class*="st-key-cmd_"] button{justify-content:flex-start!important;padding-left:.9rem!important;min-height:2.4rem!important;}
[class*="st-key-cmd_"] button p{text-align:left!important;}
[class*="st-key-cmd_"] button>div,[class*="st-key-preset_"] button>div{width:100%!important;justify-content:flex-start!important;}
.st-key-nav_workspace{margin-top:.75rem;}
.st-key-custom_left [data-testid="stVerticalBlock"]{gap:.8rem;}
.st-key-chat_ctx [data-testid="stVerticalBlock"]{gap:.55rem;}
.st-key-custom_left [data-testid="stTextArea"] textarea{min-height:100px!important;}
.st-key-custom_left hr{margin:.75rem 0!important;}
.st-key-custom_main .empty,.st-key-workspace .empty,.st-key-tr_right .empty{min-height:420px;display:flex;align-items:center;}
.st-key-custom_main .empty>.empty-card,.st-key-workspace .empty>.empty-card,.st-key-tr_right .empty>.empty-card{width:100%;}
.st-key-pipeline{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:.7rem .9rem 1rem;margin-top:.65rem;}
.cmd-card{border:1px solid var(--line);background:#fff;border-radius:9px;padding:.45rem .65rem;margin-bottom:.35rem;}
.cmd-card b{font-size:11.5px;color:var(--ink);}
.cmd-card span{display:block;font-size:10px;color:var(--soft);}
.ctx-row{display:flex;justify-content:space-between;align-items:center;padding:.4rem .55rem;border-bottom:1px solid var(--line);
font-size:11.5px;}
.ctx-row:last-child{border-bottom:0;}
.ctx-row .nm{display:inline-flex;align-items:center;gap:.4rem;color:var(--text);font-weight:500;}

/* ---------- buttons ---------- */
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button,[data-testid="stPopoverButton"]{border-radius:8px!important;font-weight:600!important;
font-size:11.5px!important;border:1px solid var(--line)!important;background:#fff!important;color:var(--text)!important;
transition:all .15s ease;min-height:2.3rem;padding:.4rem .82rem;}
[data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover,[data-testid="stPopoverButton"]:hover{border-color:var(--line-strong)!important;
background:var(--surface-2)!important;color:var(--ink)!important;}
[data-testid="stButton"] button[kind="primary"]{background:var(--accent)!important;color:#fff!important;border-color:var(--accent)!important;
box-shadow:0 4px 12px rgba(184,74,36,.18);min-height:2.45rem;}
[data-testid="stButton"] button[kind="primary"]:hover{background:var(--accent-deep)!important;border-color:var(--accent-deep)!important;
transform:translateY(-1px);color:#fff!important;}
[data-testid="stButton"] button[kind="tertiary"]{background:transparent!important;border-color:transparent!important;color:var(--muted)!important;}
[data-testid="stButton"] button[kind="tertiary"]:hover{background:var(--surface)!important;color:var(--ink)!important;}
[data-testid="stButton"] button:disabled,[data-testid="stDownloadButton"] button:disabled{background:var(--surface)!important;color:#9a948a!important;
box-shadow:none;transform:none;border-color:var(--line)!important;}
.st-key-save button{font-weight:700!important;}
.st-key-approve button{background:#1a1a1a!important;color:#fff!important;border-color:#1a1a1a!important;
box-shadow:0 3px 10px rgba(60,45,32,.16);}
.st-key-approve button:hover{background:#2e2a26!important;color:#fff!important;}
.st-key-approve button:disabled{background:var(--surface)!important;color:#9a948a!important;
border-color:var(--line)!important;opacity:1;}
.st-key-approve_done button{background:var(--success-soft)!important;color:var(--success)!important;
border-color:var(--success-line)!important;opacity:1!important;}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:hover{background:#f1ddd2!important;color:var(--accent-deep)!important;}

/* ---------- segmented controls ---------- */
[data-testid="stButtonGroup"]{width:100%;}
[data-testid="stButtonGroup"]>div{gap:4px;}
[data-testid="stButtonGroup"] button{border:0!important;background:transparent!important;color:var(--soft)!important;
font-size:11.5px!important;font-weight:600!important;border-radius:8px!important;padding:.42rem .58rem!important;
min-height:2.1rem!important;box-shadow:none!important;}
[data-testid="stButtonGroup"] button[aria-checked="true"]{background:#fff!important;color:var(--ink)!important;
box-shadow:0 1px 2px rgba(60,45,32,.1)!important;}
.st-key-doctoolbar{container-type:inline-size;background:var(--surface)!important;border:1px solid var(--line)!important;border-radius:10px!important;
padding:.55rem .65rem!important;margin:.2rem 0 1rem!important;box-shadow:none!important;min-height:0!important;}
.st-key-doctoolbar [data-testid="stButtonGroup"]{background:transparent;overflow:visible!important;}
.st-key-doctoolbar [data-testid="stButtonGroup"]>div{flex-wrap:nowrap!important;}
.st-key-doctoolbar [data-testid="stButtonGroup"] button{white-space:nowrap!important;}
.st-key-doctoolbar [data-testid="stColumn"]{overflow:visible!important;}
.st-key-doctoolbar [data-testid="stButtonGroup"] button[aria-checked="true"]{background:#fff!important;
color:var(--accent)!important;box-shadow:0 1px 3px rgba(60,45,32,.12)!important;}
.st-key-doctoolbar [data-testid="stButton"] button,.st-key-doctoolbar [data-testid="stPopoverButton"]{min-height:2.1rem!important;font-size:11px!important;padding-left:9px!important;padding-right:9px!important;white-space:nowrap!important;}
.st-key-doctoolbar .stMarkdownEllipsis{overflow:visible!important;text-overflow:clip!important;max-width:none!important;}
.st-key-doctoolbar [data-testid="stPopoverButton"]>div>div[aria-hidden="true"]{display:none!important;}
.st-key-doctoolbar [data-testid="stPopoverButton"]{padding-left:5px!important;padding-right:5px!important;}
@media (max-width:1480px){
  .st-key-doctoolbar [data-testid="stButtonGroup"] button{font-size:10.5px!important;padding:.36rem .42rem!important;}
  .st-key-doctoolbar [data-testid="stButton"] button,
  .st-key-doctoolbar [data-testid="stPopoverButton"]{font-size:10.5px!important;padding-left:6px!important;padding-right:6px!important;}
}
@container (max-width: 840px){
  .st-key-doctoolbar > div > div[data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;row-gap:10px!important;}
  .st-key-doctoolbar > div > div[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{width:auto!important;max-width:none!important;min-width:0!important;}
  .st-key-doctoolbar > div > div[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(1){flex:0 0 100%!important;}
  .st-key-doctoolbar > div > div[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(2){flex:1 1 34%!important;}
  .st-key-doctoolbar > div > div[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(3){flex:1 1 62%!important;}
}
@media (max-width:1400px){
  .st-key-doctoolbar > div > div[data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;row-gap:9px!important;}
  .st-key-doctoolbar > div > div[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{width:auto!important;max-width:none!important;min-width:0!important;}
  .st-key-doctoolbar > div > div[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(1){flex:0 0 100%!important;}
  .st-key-doctoolbar > div > div[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(2){flex:1 1 38%!important;}
  .st-key-doctoolbar > div > div[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(3){flex:1 1 58%!important;}
}

/* ---------- upload dropzone ---------- */
[data-testid="stFileUploaderDropzone"]{border:1.5px dashed var(--line-strong)!important;background:var(--surface-2)!important;
border-radius:10px!important;padding:1rem!important;transition:.18s;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--accent)!important;background:var(--accent-soft)!important;}
[data-testid="stFileUploaderDropzone"] button{border-radius:7px!important;background:#fff!important;border:1px solid var(--line)!important;
color:var(--ink)!important;box-shadow:none!important;}
[data-testid="stFileUploaderDropzone"] button:hover{border-color:var(--accent)!important;color:var(--accent)!important;}
[data-testid="stFileUploader"] small{font-size:10px!important;color:var(--soft)!important;}
.ftypes{display:flex;gap:.3rem;flex-wrap:wrap;margin:.15rem 0 .55rem;}
.ftype{border:1px solid var(--line);background:#fff;border-radius:5px;padding:2px 6px;font-size:8.5px;
font-weight:700;letter-spacing:.06em;color:var(--soft);}
.audio-chips{display:flex;gap:.35rem;flex-wrap:wrap;margin:.25rem 0 .5rem;}

/* ---------- document toolbar ---------- */
.ws-title{margin:.3rem 0 0;font-family:var(--heading);font-size:23px;font-weight:500;line-height:1.18;
letter-spacing:-.02em;color:var(--ink);white-space:normal;overflow-wrap:anywhere;max-width:100%;
display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;}
.ws-meta{margin:.35rem 0 .75rem;font-size:9.5px;color:var(--soft);display:flex;gap:.5rem;flex-wrap:wrap;align-items:center;}
.ws-meta i{width:3px;height:3px;border-radius:50%;background:var(--line-strong);display:inline-block;}
.chip{display:inline-flex;align-items:center;gap:.3rem;border:1px solid var(--line);background:#fff;border-radius:999px;
padding:3px 9px;font-size:8.5px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--soft);}
.chip.ok{background:var(--success-soft);color:var(--success);border-color:var(--success-line);}
.chip.warn{background:var(--warn-soft);color:var(--warn);border-color:var(--warn-line);}
.chip.err{background:#fbf0ec;color:var(--danger);border-color:#e6c6b6;}
.chip .ic-svg{width:11px;height:11px;}
.tabcap{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--line);
background:var(--surface-2);padding:.5rem .75rem;margin:.2rem 0 .8rem;font-size:8.5px;font-weight:700;
letter-spacing:.1em;text-transform:uppercase;color:var(--soft);border-radius:7px;}
.tabcap .dot{display:inline-block;width:5px;height:5px;border-radius:50%;background:var(--accent);margin-right:.45rem;}
.tabcap span.r{font-weight:500;letter-spacing:.02em;text-transform:none;color:#9a948a;}

/* ---------- notes ---------- */
.note{display:flex;gap:.5rem;align-items:flex-start;text-align:left;border:1px solid var(--terra-line);
background:var(--terra-soft);border-radius:8px;padding:.55rem .7rem;font-size:11px;line-height:1.55;
color:#8a3418;margin:.5rem 0;}
.note .ic-svg{margin-top:1px;}
.note.ok{border-color:var(--success-line);background:var(--success-soft);color:#3f5a42;}
.note.info{border-color:var(--accent-line);background:var(--accent-soft);color:#9b3c1b;}
.note code{background:rgba(255,253,249,.78);border-radius:4px;padding:0 3px;font-size:10px;}

/* ---------- quiz ---------- */
.quiz-meter{display:flex;justify-content:space-between;gap:1rem;align-items:center;border:1px solid var(--line);
background:var(--surface-2);border-radius:9px;padding:.6rem .8rem;margin:.15rem 0 .95rem;font-size:10.5px;color:var(--muted);}
.quiz-meter b{color:var(--ink);font-weight:700;}
.quiz-q{display:flex;gap:.65rem;align-items:flex-start;margin:.85rem 0 .15rem;font-size:13px;font-weight:700;
line-height:1.45;color:var(--ink);}
.quiz-num{width:24px;height:24px;border-radius:50%;background:var(--accent-soft);border:1px solid var(--accent-line);
color:var(--accent);display:grid;place-items:center;font-size:10px;font-weight:800;flex:none;margin-top:-2px;}
.quiz-feedback{display:flex;gap:.55rem;align-items:flex-start;border:1px solid var(--success-line);background:var(--success-soft);
color:#3f5a42;border-radius:8px;padding:.6rem .75rem;margin:.2rem 0 .55rem;font-size:11px;line-height:1.55;}
.quiz-feedback.err{border-color:var(--terra-line);background:var(--terra-soft);color:#8a3418;}
.quiz-feedback .ic-svg{margin-top:1px;}
[data-testid="stRadio"]{width:100%;}
[data-testid="stRadio"] > div{width:100%;gap:.15rem;}
[data-testid="stRadioGroup"], [data-testid="stRadioGroup"]>div{width:100%;}
[data-testid="stRadioOption"]>div{width:100%;}
[data-testid="stRadioOption"]{display:flex!important;width:100%;background:#fff;border:1px solid var(--line);border-radius:8px;padding:.42rem .62rem;
margin:.12rem 0;transition:.15s;}
[data-testid="stRadioOption"]:hover{border-color:var(--accent-line);background:var(--accent-soft);}
[data-testid="stRadioOption"] p{font-size:11.5px!important;color:var(--text)!important;}
[data-testid="stAlert"]{border-radius:9px;}

/* ---------- chat ---------- */
.st-key-chat_main [data-testid="stChatMessage"]{border:1px solid transparent;border-radius:12px;padding:.55rem .65rem;
margin:.28rem 0;}
.st-key-chat_main [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){
background:var(--accent-soft);border-color:var(--accent-line);}
.st-key-chat_main [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]){
background:var(--paper);border-color:var(--line);box-shadow:0 1px 2px rgba(60,45,32,.03);}
.st-key-chat_main [data-testid="stChatMessage"] p{font-size:12.5px;line-height:1.65;}
.st-key-chat_main [data-testid="stChatMessage"] h1,.st-key-chat_main [data-testid="stChatMessage"] h2,
.st-key-chat_main [data-testid="stChatMessage"] h3{font-family:var(--heading);font-weight:500;}
.st-key-chat_main [data-testid="stChatMessage"] pre{background:var(--surface);border:1px solid var(--line);border-radius:8px;}
.st-key-chat_main [data-testid="stChatInput"]{border-color:var(--line-strong);border-radius:12px;background:#fff;}
.st-key-chat_main [data-testid="stChatInput"]:focus-within{border-color:var(--accent);box-shadow:0 0 0 3px rgba(184,74,36,.1);}
.st-key-chat_main [data-testid="stChatInput"] textarea{font-size:12.5px!important;}

/* ---------- pipeline ---------- */
.pl-head{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:.85rem;}
.pl-title{font-family:var(--sans);font-size:13px;font-weight:700;letter-spacing:-.01em;color:var(--ink);margin-top:4px;line-height:1.2;}
.pl-step{position:relative;display:flex;gap:.65rem;padding-bottom:.9rem;}
.pl-step:last-child{padding-bottom:0;}
.pl-step:not(:last-child)::after{content:"";position:absolute;left:9px;top:21px;bottom:0;width:1px;background:var(--line);}
.pl-step.complete:not(:last-child)::after{background:var(--success-line);}
.pl-dot{position:relative;z-index:1;width:19px;height:19px;border-radius:50%;border:1px solid var(--line);
background:#fff;color:#9a948a;display:grid;place-items:center;font-size:8.5px;font-weight:700;flex-shrink:0;margin-top:1px;}
.pl-dot .ic-svg{width:10px;height:10px;}
.pl-step.complete .pl-dot{background:var(--success-soft);color:var(--success);border-color:var(--success-line);}
.pl-step.active .pl-dot,.pl-step.error .pl-dot{background:var(--accent-soft);color:var(--accent);border-color:var(--accent-line);}
.pl-step.error .pl-dot{background:#fbf0ec;color:var(--danger);border-color:#e6c6b6;}
.pl-step.active .pl-dot::after{content:"";width:10px;height:10px;border-radius:50%;border:2px solid var(--accent);
border-top-color:transparent;animation:spin .8s linear infinite;position:absolute;}
.pl-step.active .pl-dot span{opacity:0;}
.pl-label{font-size:10.5px;font-weight:600;line-height:1.35;color:var(--text);margin-top:1px;}
.pl-step.pending .pl-label{color:#9a948a;} .pl-step.error .pl-label{color:var(--danger);}
.pl-desc{font-size:9.5px;line-height:1.45;color:#9a948a;margin-top:1px;}

/* ---------- approach ---------- */
.approach .head{display:flex;align-items:center;gap:.4rem;font-size:10px;font-weight:700;letter-spacing:.12em;
text-transform:uppercase;color:var(--accent);}
.approach p{margin:.5rem 0 .6rem;font-size:11px;line-height:1.6;color:var(--muted);}
.approach .tags{display:flex;gap:.3rem;flex-wrap:wrap;}
.approach .tag{border:1px solid var(--line);background:var(--surface-2);border-radius:999px;padding:2px 8px;
font-size:8.5px;font-weight:600;color:var(--muted);}

/* ---------- empty / processing ---------- */
.empty{margin:.4rem 0 .3rem;}
.empty-card{background:linear-gradient(180deg,#ffffff 0%,#fdfbf7 100%);border:1px solid var(--line);border-radius:14px;
padding:1.35rem 1.4rem;box-shadow:0 1px 2px rgba(60,45,32,.03);}
.empty-head{display:flex;align-items:center;justify-content:space-between;gap:1rem;}
.empty-title{font-family:var(--heading);font-size:26px;font-weight:500;line-height:1.12;letter-spacing:-.025em;
color:var(--ink);margin:.5rem 0 .3rem;}
.empty-lead{font-size:11.5px;line-height:1.6;color:var(--muted);max-width:480px;margin:0 0 1rem;}
.empty-grid{display:grid;grid-template-columns:1fr 1fr;gap:.5rem;}
.empty-item{display:flex;align-items:flex-start;gap:.6rem;padding:.65rem .7rem;border:1px solid var(--line);
border-radius:9px;background:#fff;transition:.16s;}
.empty-item:hover{border-color:var(--accent-line);background:var(--accent-soft);}
.empty-item .ic{width:28px;height:28px;border-radius:7px;background:var(--accent-soft);color:var(--accent);
display:grid;place-items:center;flex:none;}
.empty-item .ic .ic-svg{width:14px;height:14px;}
.empty-item .rt{font-size:11px;font-weight:700;color:var(--ink);line-height:1.2;}
.empty-item .rd{font-size:9.5px;color:var(--soft);margin-top:2px;line-height:1.35;}
.empty-item .n{margin-left:auto;font-size:9px;font-weight:700;color:#d8d3c8;}
.empty-foot{margin-top:.9rem;padding-top:.7rem;border-top:1px solid var(--line);display:flex;align-items:center;
gap:.4rem;font-size:9px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:#9a948a;}
.empty.err .empty-card{border-color:#e6c6b6;background:#fdfaf7;}
.empty.err .empty-title{font-size:21px;}
.proc{margin:1.2rem auto;max-width:520px;}
.proc .spin{width:34px;height:34px;border-radius:9px;border:1px solid var(--accent-line);background:var(--accent-soft);
display:grid;place-items:center;}
.proc .spin::after{content:"";width:15px;height:15px;border-radius:50%;border:2px solid var(--accent);
border-top-color:transparent;animation:spin .9s linear infinite;}
.proc h2{font-family:var(--sans);font-size:19px;font-weight:700;line-height:1.25;letter-spacing:-.02em;color:var(--ink);margin:.55rem 0 .2rem;}
.proc h2 em{font-style:normal;color:var(--accent);}
.proc .lead{font-size:11px;line-height:1.6;color:var(--muted);max-width:400px;}
.skel{margin-top:1.1rem;background:#fff;border:1px solid var(--line);border-radius:10px;padding:1rem 1.1rem;}
.sk{position:relative;overflow:hidden;height:8px;border-radius:99px;background:var(--surface);margin:.55rem 0;}
.sk::after{content:"";position:absolute;inset:0;background:linear-gradient(90deg,transparent,rgba(184,74,36,.1),transparent);
animation:scan 2.2s ease-in-out infinite;}
.sk.t{height:16px;border-radius:4px;background:#ece7de;width:52%;}
.secs{display:flex;gap:.35rem;margin-top:.7rem;flex-wrap:wrap;}
.timer{margin-top:.7rem;font-size:8.5px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:#9a948a;}

/* ---------- document typography ---------- */
.st-key-docview [data-testid="stMarkdownContainer"],.doc{font-size:.93rem;line-height:1.75;letter-spacing:-.004em;color:var(--text);}
.st-key-docview h1,.doc h1{font-family:var(--heading)!important;font-weight:500!important;font-size:1.85rem!important;
letter-spacing:-.03em!important;line-height:1.12!important;color:var(--ink);padding:.2rem 0 0!important;}
.st-key-docview h2,.doc h2{font-family:var(--heading)!important;font-weight:500!important;font-size:1.35rem!important;
letter-spacing:-.02em!important;color:var(--text);margin-top:1.25rem!important;}
.st-key-docview h3,.doc h3{font-family:var(--sans)!important;font-weight:700!important;font-size:1rem!important;color:var(--text);}
.st-key-docview strong{color:var(--ink);font-weight:700;}
.st-key-docview li::marker{color:var(--accent);font-weight:600;}
.st-key-docview blockquote{border-left:2px solid var(--accent)!important;background:var(--accent-soft);
padding:.65rem .9rem!important;font-family:var(--heading);font-style:italic;font-size:1.02rem;color:#9b3c1b;border-radius:0 8px 8px 0;}
.doc p{margin:0 0 .85em;} .doc mark{background:#f3e7cf;color:#6b3a1d;border-radius:3px;padding:0 2px;}
.doc-end{display:flex;align-items:center;gap:.7rem;margin-top:1.2rem;font-size:8px;font-weight:700;
letter-spacing:.12em;text-transform:uppercase;color:#9a948a;}
.doc-end::before,.doc-end::after{content:"";height:1px;flex:1;background:var(--line);}
textarea{font-family:var(--sans)!important;font-size:.9rem!important;line-height:1.7!important;color:var(--text)!important;}
[data-testid="stTextArea"] textarea{background:#fff!important;border:1px solid var(--line)!important;border-radius:8px!important;}
[data-testid="stTextArea"] textarea:focus{border-color:var(--accent)!important;box-shadow:0 0 0 2px rgba(184,74,36,.12)!important;}
[data-testid="stTextInputRootElement"]{background:#fff!important;}
[data-testid="stTextInput"] input{border-radius:8px!important;border-color:var(--line)!important;}
[data-testid="stTextInput"] input:focus{border-color:var(--accent)!important;box-shadow:0 0 0 2px rgba(184,74,36,.12)!important;}

/* ---------- misc ---------- */
[data-testid="stPopoverButton"]{min-height:2.15rem;}
[data-testid="stPopover"] [role="dialog"],[data-testid="stPopover"] [data-testid="stVerticalBlock"]{border-radius:10px;}
[data-testid="stSlider"] [data-baseweb="slider"]>div>div>div{background:var(--accent)!important;}
[data-testid="stExpander"] details{border:1px solid var(--line)!important;border-radius:9px!important;background:#fff!important;}
[data-testid="stExpander"] summary{font-size:11.5px!important;font-weight:600!important;color:var(--text)!important;}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:1.1rem;border-bottom:1px solid var(--line);}
[data-testid="stTabs"] button[role="tab"]{padding:.4rem .1rem!important;font-size:11px!important;font-weight:600!important;color:var(--soft)!important;}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--accent)!important;}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background:var(--accent)!important;height:2px!important;}
[data-testid="stTabs"] [data-baseweb="tab-border"]{background:var(--line)!important;}
[data-testid="stChatMessage"]{background:transparent;padding:.2rem 0;}
[data-testid="stToast"]{background:#fff!important;border:1px solid var(--line)!important;border-radius:12px!important;
box-shadow:0 16px 38px rgba(60,45,32,.14)!important;color:var(--text)!important;padding:.72rem .85rem!important;
max-width:390px!important;backdrop-filter:blur(12px);}
[data-testid="stToastContainer"]{top:auto!important;bottom:20px!important;right:20px!important;}
[data-testid="stToast"] [data-testid="stMarkdownContainer"] p{font-size:11.5px!important;line-height:1.55!important;color:var(--text)!important;}
[data-testid="stToast"] [data-testid="stIconMaterial"]{color:var(--success)!important;}
[data-testid="stButton"] button:focus-visible,[data-testid="stDownloadButton"] button:focus-visible,
[data-testid="stPopoverButton"]:focus-visible,textarea:focus-visible,input:focus-visible{outline:2px solid var(--accent-line)!important;outline-offset:2px!important;}
hr{margin:.8rem 0!important;border-color:var(--line)!important;}
.st-key-tr_left,.st-key-tr_right{min-height:0!important;}
.sf-footer{margin-top:1.4rem;border-top:1px solid var(--line);padding-top:.8rem;display:flex;justify-content:space-between;
flex-wrap:wrap;gap:.5rem;font-size:8.5px;color:#9a948a;}
.sf-footer b{font-family:var(--sans);font-size:11px;font-weight:700;color:var(--muted);margin-right:.45rem;}
.sf-footer span.u{font-weight:600;letter-spacing:.1em;text-transform:uppercase;}
@media(max-width:1200px){.block-container{padding-left:1.4rem!important;padding-right:1.4rem!important;}}
@media(max-width:900px){.empty-grid{grid-template-columns:1fr;}}
@media(max-width:768px){.ws-title{font-size:20px}.sf-pill{font-size:9.5px;padding:4px 9px}.empty-title{font-size:22px}}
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
      <div class="crumbs"><span class="root">Sifra One</span><span class="sep">/</span><b>{esc(section_label)}</b></div>
      <div class="hdr-right"><span class="hdr-date">{esc(date_label)}</span>
      <div class="sf-pill {tone}" role="status"><b></b>{esc(status_label)}</div></div>
    </div>""")


def sidebar_brand(version: str = "") -> str:
    ver = f'<span class="ver">V{esc(version.lstrip("v"))}</span>' if version else ""
    return h(f"""<div class="sf-brand-card"><img class="sf-brand-logo" src="{_logo_data_uri()}" alt="Sifra One">
      <div style="min-width:0;flex:1"><div class="sf-brand-name">Sifra One</div>
      <div class="sf-brand-sub">Teacher Companion</div></div>{ver}</div>""")


def sidebar_footer(version: str = "") -> str:
    ver = f'<span class="ver">v{esc(version.lstrip("v"))}</span>' if version else ""
    return h(f"""<div class="sf-side-foot"><div class="row"><span class="tag">Source-faithful · Teacher-led</span>{ver}</div>
      <div class="row" style="margin-top:.4rem"><span>Nothing exports without approval.</span></div></div>""")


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
        mark = icon("check", 10) if s == "complete" else (icon("alert", 10) if s == "error" else str(i))
        steps.append(f'<div class="pl-step {s}"><div class="pl-dot"><span>{mark}</span></div>'
                     f'<div><div class="pl-label">{label}</div><div class="pl-desc">{desc}</div></div></div>')
    return h(f"""<div class="pl-head"><div><div class="eyebrow">Preparation journey</div>
      <div class="pl-title">From listening to learning</div></div><span class="chip {cls}">{pill}</span></div>
      {''.join(steps)}""")


def approach() -> str:
    tags = "".join(f'<span class="tag">{t}</span>' for t in ("Source-faithful", "Teacher-led", "Clarity first"))
    return h(f"""<div class="approach"><div class="head">{icon("sparkles", 13)} Sifra One's approach</div>
      <p>Sifra One stays close to the source, flags uncertainty, and leaves every editorial choice in the
      teacher's hands. Nothing is exported until it carries your approval.</p>
      <div class="tags">{tags}</div></div>""")


def persona() -> str:
    """Backward-compatible alias for the compact approach note."""
    return approach()


def empty_state(has_file: bool, error: str | None) -> str:
    if error:
        return h(f"""<div class="empty err"><div class="empty-card">
          <div class="empty-head"><span class="eyebrow">Preparation paused</span>
          <span class="chip err">{icon("alert", 11)} Needs attention</span></div>
          <div class="empty-title">That recording needs another look.</div>
          <p class="empty-lead">{esc(error)}</p>
          <div class="empty-foot">{icon("arrow-right", 12)}
          {'Use “Try preparing again” in the source panel.' if has_file else 'Choose a new recording to begin again.'}</div>
          </div></div>""")
    rows = "".join(
        f'<div class="empty-item"><div class="ic">{icon(m.icon, 14)}</div>'
        f'<div><div class="rt">{m.label}</div><div class="rd">{m.description}</div></div>'
        f'<span class="n">0{i}</span></div>'
        for i, m in enumerate(TAB_META.values(), 1))
    return h(f"""<div class="empty"><div class="empty-card">
      <div class="empty-head"><span class="eyebrow">Your document workspace</span>
      <span class="chip">{len(TABS)} outputs</span></div>
      <div class="empty-title">Four views, one source.</div>
      <p class="empty-lead">Add a recording or paste text. Sifra One prepares a first draft for your review — nothing is exported until you approve it.</p>
      <div class="empty-grid">{rows}</div>
      <div class="empty-foot">{icon("upload", 12)}
      {'File ready — prepare the material' if has_file else 'Waiting for a recording or transcript'}</div>
      </div></div>""")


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
            f'<span class="chip {"ok" if s in done else "warn"}">'
            f'{icon("check", 11) if s in done else icon("clock", 11)} {TAB_META[s].short}</span>'
            for s in TABS) + "</div>"
    m, s = divmod(int(elapsed), 60)
    return h(f"""<div class="proc"><div class="spin"></div><div class="eyebrow" style="margin-top:.9rem">{eb}</div>
      <h2>{title}</h2><p class="lead">{lead}</p>{chips}
      <div class="skel"><div class="sk t"></div><div class="sk" style="width:100%"></div><div class="sk" style="width:93%"></div>
      <div class="sk" style="width:97%"></div><div class="sk" style="width:65%"></div>
      <div style="border-top:1px solid var(--line);margin-top:.8rem;padding-top:.4rem">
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
        height=68, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, bargap=0.28, barmode="overlay",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", dragmode=False,
        xaxis=dict(visible=False, fixedrange=True), yaxis=dict(visible=False, fixedrange=True, range=[-1.05, 1.05]),
    )
    return fig
