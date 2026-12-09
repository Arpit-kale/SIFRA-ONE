"""Dev-only launcher: runs app.py with the Gemini engine replaced by canned responses.
   streamlit run tests/mock_run.py"""
import os, runpy, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unittest.mock import patch

os.environ.setdefault("GEMINI_API_KEY", "mock")
os.environ.setdefault("SIFRA_CACHE_DIR", "/tmp/sifra_mock_cache")
TRANSCRIPT = (
    "Good morning everyone. Today we are going to study photosynthesis, the process by which plants convert light energy "
    "into chemical energy. Chlorophyll in the chloroplast absorbs light, mostly in the red and blue wavelengths.\n\n"
    "The light reactions take place in the thylakoid membranes and produce ATP and NADPH. The Calvin cycle then uses "
    "ATP and NADPH to fix carbon dioxide into glucose. [unclear] Oxygen is released as a by-product of splitting water.\n\n"
    "Light intensity, carbon dioxide concentration and temperature all affect the rate of photosynthesis. "
    "Remember that enzymes in the Calvin cycle are sensitive to temperature, so the rate falls when it is too hot.")
MATS = {
 "notes": "# Photosynthesis: Turning Light into Chemical Energy\n\n## Overview\n\nPlants convert **light energy** into **chemical energy** stored in glucose.\n\n## Light reactions\n\n- Occur in the **thylakoid membranes**\n- Produce **ATP** and **NADPH**\n- Release oxygen from the splitting of water\n\n## The Calvin cycle\n\n- Uses ATP and NADPH to fix **carbon dioxide**\n- Produces glucose\n- Enzymes are *temperature sensitive*\n\n## Limiting factors\n\n1. Light intensity\n2. Carbon dioxide concentration\n3. Temperature\n\n## For teacher review\n\n- A passage near the Calvin cycle was marked **[unclear]** in the recording.",
 "summary": "## Lecture Summary\n\nThis lecture introduces **photosynthesis**, covering the light reactions, the Calvin cycle and the factors that limit the rate of the process.",
 "flashcards": "## Lecture Flashcards\n\n- **Front:** Where do light reactions take place?\n  **Back:** Thylakoid membranes\n- **Front:** What does the Calvin cycle fix?\n  **Back:** Carbon dioxide",
 "quizzes": "## Lecture Quiz\n\n1. Where do the light reactions take place?\n2. Which molecules do the light reactions produce?\n3. What does the Calvin cycle fix?\n4. Name three limiting factors."}

def fake_transcribe(self, *a, **k):
    time.sleep(2); return TRANSCRIPT
def fake_section(self, s, t, n=None):
    time.sleep({"notes": 3, "summary": 1.5, "flashcards": 1.8, "quizzes": 2}[s]); return MATS[s]

with patch("sifra.ai.SifraEngine.transcribe", fake_transcribe), patch("sifra.ai.SifraEngine.generate_section", fake_section):
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "app.py"), run_name="__main__")
