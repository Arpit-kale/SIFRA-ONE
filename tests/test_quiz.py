"""Focused tests for the structured MCQ parser and conversational streaming fallback."""
from sifra.ai import EngineConfig, SifraEngine
from sifra.textutils import parse_quiz


def test_parse_mcq_with_inline_answers():
    md = """## Lecture Quiz

### 1. Where do the light reactions take place?
A) Chloroplast stroma
B) Thylakoid membranes
C) Cytoplasm
D) Mitochondria

**Correct answer:** B
**Explanation:** The light reactions occur in the thylakoid membranes.

### 2. Which molecules do the light reactions produce?
A) ATP and NADPH
B) Glucose
C) Oxygen only
D) Carbon dioxide

**Correct answer:** A
**Explanation:** They supply energy for the Calvin cycle.
"""
    qs = parse_quiz(md)
    assert len(qs) == 2
    assert qs[0]["answer"] == "B"
    assert qs[0]["options"][1] == {"letter": "B", "text": "Thylakoid membranes"}
    assert "thylakoid membranes" in qs[0]["explanation"].lower()
    assert qs[1]["answer"] == "A"


def test_parse_mcq_with_list_markers_and_separate_answer_key():
    md = """## Lecture Quiz

1. What does the Calvin cycle fix?
- **A)** Oxygen
- **B)** Carbon dioxide
- **C)** Nitrogen
- **D)** Water

## Answer Key
1. B
"""
    qs = parse_quiz(md)
    assert len(qs) == 1
    assert qs[0]["answer"] == "B"
    assert [o["letter"] for o in qs[0]["options"]] == ["A", "B", "C", "D"]


def test_incomplete_or_non_quiz_text_is_not_returned():
    assert parse_quiz("## Lecture Quiz\n\n1. A single open question?") == []
    assert parse_quiz("## Lecture Summary\n\nPlants turn light into sugar.") == []


def test_stream_chat_falls_back_when_chat_is_patched(monkeypatch):
    engine = SifraEngine(EngineConfig(api_keys=["k"], models=["m"]))
    monkeypatch.setattr(SifraEngine, "chat", lambda self, messages, context: "patched reply")
    assert "".join(engine.stream_chat([{"role": "user", "content": "hi"}], "ctx")) == "patched reply"


def test_stream_chat_yields_gemini_chunks(monkeypatch):
    class Chunk:
        def __init__(self, text):
            self.text = text

    class Models:
        def generate_content_stream(self, **kwargs):
            assert kwargs["model"] == "m"
            yield Chunk("Hello")
            yield Chunk(" from")
            yield Chunk(" Gemini")

    class Client:
        models = Models()

    engine = SifraEngine(EngineConfig(api_keys=["k"], models=["m"]))
    monkeypatch.setattr(engine, "_client", lambda key, timeout: Client())
    chunks = list(engine.stream_chat([{"role": "user", "content": "hi"}], "lecture context"))
    assert chunks == ["Hello", " from", " Gemini"]
