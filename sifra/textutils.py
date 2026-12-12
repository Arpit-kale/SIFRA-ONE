"""Markdown cleaning, topic extraction and a tiny block parser shared by the exporters."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import GENERIC_HEADINGS

_FENCE_OPEN = re.compile(r"^```(?:markdown|md|text)?\s*", re.I)
_FENCE_CLOSE = re.compile(r"\s*```$")


def clean_markdown(text: str) -> str:
    text = text.replace("\r\n", "\n").strip()
    text = _FENCE_OPEN.sub("", text)
    text = _FENCE_CLOSE.sub("", text)
    return text.strip()


def clean_transcript(text: str) -> str:
    return clean_markdown(text)


def extract_topic(notes_md: str, summary_md: str, fallback: str) -> str:
    note_heading = re.search(r"^#\s+(.+)$", notes_md or "", re.M)
    summary_heading = re.search(r"^#{1,2}\s+(.+)$", summary_md or "", re.M)
    for match in (note_heading, summary_heading):
        if not match:
            continue
        value = re.sub(r"[*_`#]", "", match.group(1)).strip()
        if len(value) > 2 and value.lower() not in GENERIC_HEADINGS:
            return value[:120]
    return fallback[:120]


def title_from_filename(name: str) -> str:
    base = re.sub(r"\.[^.]+$", "", name)
    base = re.sub(r"[_-]+", " ", base).strip()
    return re.sub(r"\b\w", lambda m: m.group(0).upper(), base) if base else "Untitled lecture"


def strip_markdown(md: str) -> str:
    text = re.sub(r"^#{1,6}\s*", "", md or "", flags=re.M)
    text = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", text, flags=re.M)
    text = re.sub(r"^\s*>\s?", "", text, flags=re.M)
    text = re.sub(r"(\*\*|__|\*|_|`)", "", text)
    return text.strip()


def count_words(md: str) -> int:
    text = strip_markdown(md)
    return len(text.split()) if text else 0


def format_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    if n < 1024 ** 3:
        return f"{n / (1024 * 1024):.1f} MB"
    return f"{n / 1024 ** 3:.2f} GB"


def format_clock(seconds: float) -> str:
    if not seconds or seconds < 0:
        return "0:00"
    m, s = divmod(int(seconds), 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


# ------------------------------------------------------------------ quiz parser
_QUIZ_Q = re.compile(
    r"^\s*(?:#{2,4}\s*)?(?:\*\*|__)?\s*(?:Q(?:uestion)?\s*)?(\d{1,2})\s*[).:\-]\s*"
    r"(?:(\*\*|__))?\s*(.+?)\s*(?:\*\*|__)?\s*$",
    re.I,
)
_QUIZ_OPT = re.compile(
    r"^\s*(?:[-*+]\s*)?(?:\[[ xX]\]\s*)?(?:\*\*|__)?\s*([A-Da-d])\s*[).:\-]\s*"
    r"(?:\*\*|__)?\s*(.+?)\s*(?:\*\*|__)?\s*$"
)
_QUIZ_ANSWER = re.compile(
    r"^\s*(?:\*\*|__)?\s*(?:correct\s+)?answer(?:\s+key)?\s*[:\-]\s*(?:\*\*|__)?\s*"
    r"([A-Da-d])(?:\s*[).:\-]\s*(.*?))?\s*(?:\*\*|__)?\s*$",
    re.I,
)
_QUIZ_EXPLAIN = re.compile(
    r"^\s*(?:\*\*|__)?\s*(?:explanation|why|reason(?:ing)?)\s*[:\-]\s*(?:\*\*|__)?\s*(.*)$",
    re.I,
)
_QUIZ_KEY_HEAD = re.compile(r"^\s*#{1,4}\s*(?:answer\s*key|answers)\s*$", re.I)
_QUIZ_KEY_ROW = re.compile(r"^\s*(\d{1,2})\s*[).:\-]\s*([A-Da-d])\b\s*(.*)$")


def _clean_quiz_text(text: str) -> str:
    text = re.sub(r"^\s*(?:[-*+]\s*)?(?:\[[ xX]\]\s*)?", "", text or "")
    text = re.sub(r"(?:\*\*|__)", "", text)
    return text.strip()


def parse_quiz(md: str) -> list[dict[str, object]]:
    """Extract multiple-choice questions from the quiz Markdown.

    The prompt asks for a strict shape, but this parser is deliberately tolerant of common
    model variations (heading levels, bold labels, list markers and a separate answer key).
    A question is only returned when it has at least two options and a known answer letter.
    """
    lines = clean_markdown(md).split("\n")
    questions: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    in_explanation = False
    answer_key_mode = False
    key_answers: dict[int, str] = {}

    def finish() -> None:
        nonlocal current, in_explanation
        if current and len(current.get("options", [])) >= 2:
            questions.append(current)
        current = None
        in_explanation = False

    for raw in lines:
        line = raw.strip()
        if not line:
            if in_explanation and current:
                current["explanation"] = (str(current.get("explanation") or "") + "\n").strip()
            continue
        if _QUIZ_KEY_HEAD.match(line):
            finish()
            answer_key_mode = True
            continue
        if answer_key_mode:
            m = _QUIZ_KEY_ROW.match(line)
            if m:
                key_answers[int(m.group(1))] = m.group(2).upper()
            continue
        if line.startswith("#") and "quiz" in line.lower() and current is None:
            continue
        m_opt = _QUIZ_OPT.match(line)
        m_ans = _QUIZ_ANSWER.match(line)
        m_exp = _QUIZ_EXPLAIN.match(line)
        m_q = _QUIZ_Q.match(line)
        # An option/answer/explanation must belong to the question being built.
        if m_opt and current is not None:
            letter = m_opt.group(1).upper()
            if not any(o["letter"] == letter for o in current["options"]):  # type: ignore[index]
                current["options"].append({"letter": letter, "text": _clean_quiz_text(m_opt.group(2))})  # type: ignore[index]
            in_explanation = False
            continue
        if m_ans and current is not None:
            current["answer"] = m_ans.group(1).upper()
            if m_ans.group(2):
                current["explanation"] = _clean_quiz_text(m_ans.group(2))
            in_explanation = False
            continue
        if m_exp and current is not None:
            current["explanation"] = _clean_quiz_text(m_exp.group(1))
            in_explanation = True
            continue
        if m_q and not m_opt:
            number = int(m_q.group(1))
            question = _clean_quiz_text(m_q.group(3))
            # Ignore the answer-key style rows that happen to look like questions.
            if not question or _QUIZ_KEY_ROW.fullmatch(line):
                continue
            finish()
            current = {"number": number, "question": question, "options": [], "answer": "", "explanation": ""}
            continue
        if current is not None:
            if in_explanation:
                current["explanation"] = (str(current.get("explanation") or "") + " " + line).strip()
            elif not current.get("options") and not current.get("answer"):
                # A wrapped question line.
                current["question"] = (str(current["question"]) + " " + line).strip()
    finish()

    if key_answers:
        for q in questions:
            if not q.get("answer"):
                q["answer"] = key_answers.get(int(q["number"]), "")
    return [q for q in questions if q.get("answer") and len(q.get("options", [])) >= 2]


# ------------------------------------------------------------------ block parser
@dataclass
class Token:
    text: str
    bold: bool = False
    italic: bool = False


@dataclass
class Block:
    kind: str  # heading | paragraph | bullet | number | quote | rule
    tokens: list[Token] = field(default_factory=list)
    level: int = 0
    index: int = 0


_INLINE = re.compile(r"(\*\*\*.+?\*\*\*|\*\*.+?\*\*|__.+?__|\*[^*\s][^*]*?\*|_[^_\s][^_]*?_)")


def parse_inline(text: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    for m in _INLINE.finditer(text):
        if m.start() > pos:
            tokens.append(Token(text[pos:m.start()]))
        raw = m.group(0)
        if raw.startswith("***"):
            tokens.append(Token(raw[3:-3], True, True))
        elif raw.startswith(("**", "__")):
            tokens.append(Token(raw[2:-2], bold=True))
        else:
            tokens.append(Token(raw[1:-1], italic=True))
        pos = m.end()
    if pos < len(text):
        tokens.append(Token(text[pos:]))
    return [t for t in tokens if t.text]


def parse_blocks(md: str) -> list[Block]:
    blocks: list[Block] = []
    para: list[str] = []

    def flush():
        if para:
            blocks.append(Block("paragraph", parse_inline(" ".join(para).strip())))
            para.clear()

    for line in clean_markdown(md).split("\n"):
        s = line.strip()
        if not s:
            flush()
            continue
        if re.fullmatch(r"[-*_]{3,}", s):
            flush(); blocks.append(Block("rule")); continue
        if m := re.match(r"^(#{1,6})\s+(.*)$", s):
            flush()
            blocks.append(Block("heading", parse_inline(m.group(2)), level=min(len(m.group(1)), 3)))
        elif m := re.match(r"^[-*+]\s+(.*)$", s):
            flush(); blocks.append(Block("bullet", parse_inline(m.group(1))))
        elif m := re.match(r"^(\d+)[.)]\s+(.*)$", s):
            flush(); blocks.append(Block("number", parse_inline(m.group(2)), index=int(m.group(1))))
        elif m := re.match(r"^>\s?(.*)$", s):
            flush(); blocks.append(Block("quote", parse_inline(m.group(1))))
        else:
            para.append(s)
    flush()
    return blocks


def transcript_paragraphs(text: str) -> list[str]:
    return [p.strip().replace("\n", " ") for p in re.split(r"\n{2,}", clean_transcript(text)) if p.strip()]


def highlight_html(paragraphs: list[str], query: str) -> tuple[str, int]:
    """HTML-escape transcript paragraphs and wrap case-insensitive matches in <mark>."""
    import html

    count = 0
    out = []
    pat = re.compile(re.escape(query), re.I) if query else None
    for p in paragraphs:
        esc = html.escape(p)
        if pat:
            esc, n = pat.subn(lambda m: f"<mark>{m.group(0)}</mark>", esc)
            count += n
        out.append(f"<p>{esc}</p>")
    return "".join(out), count
