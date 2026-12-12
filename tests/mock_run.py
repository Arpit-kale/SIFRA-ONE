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
 "quizzes": """## Lecture Quiz

### 1. Where do the light reactions take place?
A) In the chloroplast stroma
B) In the thylakoid membranes
C) In the mitochondria
D) In the cytoplasm

**Correct answer:** B
**Explanation:** The light reactions occur in the thylakoid membranes, where chlorophyll absorbs light.

### 2. Which molecules do the light reactions produce?
A) Glucose and oxygen
B) Carbon dioxide and water
C) ATP and NADPH
D) Chlorophyll and enzymes

**Correct answer:** C
**Explanation:** ATP and NADPH are the energy carriers passed to the Calvin cycle.

### 3. What does the Calvin cycle fix?
A) Oxygen
B) Carbon dioxide
C) Nitrogen
D) Water

**Correct answer:** B
**Explanation:** The Calvin cycle uses ATP and NADPH to fix carbon dioxide into sugar.

### 4. Which factor is NOT listed as limiting the rate of photosynthesis?
A) Light intensity
B) Carbon dioxide concentration
C) Temperature
D) Soil colour

**Correct answer:** D
**Explanation:** The lecture lists light intensity, carbon dioxide concentration and temperature."""}

CUSTOM_REPLIES = (
    ("LinkedIn captioning post", """## LinkedIn post draft

**What if the most important energy technology on Earth is one we walk past every day?**

Photosynthesis is not just a biology topic. It is the original solar economy: chlorophyll captures light, the light reactions store that energy as **ATP** and **NADPH**, and the Calvin cycle turns carbon dioxide into the glucose that feeds almost every food web.

The lecture's central argument is that this process is powerful *and* fragile. Light intensity, CO₂ concentration and temperature all shape the rate — and the enzymes in the Calvin cycle are especially sensitive to heat.

If a warmer world slows that machinery, what does that mean for the food systems we depend on? 🌱

#Photosynthesis #ScienceEducation #ClimateLearning

*Draft artefact for teacher review. Source-faithful to the lecture transcript.*"""),
    ("weak or inadequately supported arguments", """## Weak or under-supported arguments

1. **“Photosynthesis simply stops when it gets too hot.”**
   The transcript says the rate falls when enzymes get too warm. That is not the same as a complete stop, and no temperature threshold or evidence is supplied.

2. **“Light intensity always increases the rate.”**
   The lecture lists light intensity as a limiting factor but does not distinguish the initial rise from the plateau at light saturation. The claim is therefore too broad.

3. **“Oxygen is only a waste product.”**
   Calling oxygen a by-product is accurate for the lecture's scope, but it understates its role in aerobic life. The wording is descriptive, not a full argument.

**Why this matters:** these are gaps in support, not necessarily errors. They are places where the teacher may want to add data or qualify the claim."""),
    ("underlying assumptions", """## Explicit and implicit assumptions

### Explicit statements
- Light, CO₂ concentration and temperature affect the rate of photosynthesis.
- Chlorophyll absorbs mainly red and blue wavelengths.
- The light reactions produce ATP and NADPH, which the Calvin cycle uses.

### Implicit assumptions
- **Controlled conditions:** the lecture assumes other variables are held constant when one limiting factor is discussed.
- **Typical plant biology:** the model assumes a standard C3 plant; it does not mention C4 or CAM adaptations.
- **Enzyme stability:** it assumes Calvin-cycle enzymes behave predictably across the temperature range being discussed.
- **Classroom simplification:** “glucose” stands in for a family of sugars and storage products.

**Teacher note:** the implicit assumptions are reasonable for an introduction, but naming them would help students see the model's boundaries."""),
    ("three credible counterarguments", """## Three alternative perspectives

1. **Complexity over a single limiting factor.** The lecture presents light, CO₂ and temperature as separate controls. In real leaves they interact: high light can amplify heat stress, and stomatal closure can reduce CO₂ supply. A systems view is a credible alternative to a factor-by-factor account.

2. **Adaptation changes the baseline.** The “rate falls when it is too hot” claim is strongest for a generic C3 plant. C4 and CAM plants use different carbon-fixation strategies and can perform better in heat or drought. The generalisation deserves a qualification.

3. **Ecological context matters more than the mechanism.** Knowing the biochemistry does not by itself tell us how crops will respond in a field, where water, nutrients, pests and competition also shape productivity. An agronomic perspective would test the lecture's implications beyond the chloroplast."""),
    ("simpler language", """## Photosynthesis, in plain language

Plants make their own food using sunlight. Inside the leaf, a green pigment called **chlorophyll** catches light.

That light energy powers two jobs:
1. **The light reactions** split water and make two energy carriers, **ATP** and **NADPH**. Oxygen is released along the way.
2. **The Calvin cycle** uses that energy to turn carbon dioxide from the air into sugar.

Three things can slow the process down: not enough light, not enough carbon dioxide, or a temperature that is too hot or too cold for the enzymes doing the work.

**The key idea:** sunlight is captured, stored briefly as chemical energy, and then used to build sugar. Nothing is lost — it is converted."""),
    ("Critically analyze", """## Critical analysis

### Central thesis
Photosynthesis converts light energy into chemical energy, and its rate is limited by light, carbon dioxide and temperature.

### Supporting evidence
- The lecture names the chloroplast, chlorophyll and the thylakoid membranes.
- It links the light reactions to ATP and NADPH and the Calvin cycle to carbon fixation.
- It identifies three limiting factors and explains the temperature sensitivity of enzymes.

### Strengths
- Clear causal chain from light capture to sugar production.
- Correctly separates the two stages of photosynthesis.
- Uses limiting factors to connect biochemistry to whole-plant behaviour.

### Limitations
- No quantitative data or temperature/light-response curves.
- The treatment assumes a generic C3 plant and does not discuss photorespiration.
- “Glucose” is a simplification of the sugar products.
- The claim that the rate “falls when it is too hot” lacks a stated threshold.

### Possible implications
If heat reduces photosynthetic rate, crop yields may shift under warming. The lecture opens a bridge from molecular biology to ecology, agriculture and climate policy — but that bridge needs evidence beyond the transcript.

*Review flag: the transcript marks one passage as [unclear]; confirm it before publishing.*"""),
    ("Hindi", """## नोट्स का हिंदी अनुवाद

### प्रकाश संश्लेषण (Photosynthesis)
पौधे प्रकाश ऊर्जा को रासायनिक ऊर्जा में बदलते हैं। पत्ती के **chloroplast** में मौजूद **chlorophyll** प्रकाश को अवशोषित करता है।

### Light reactions
ये **thylakoid membranes** में होती हैं और **ATP** तथा **NADPH** बनाती हैं। पानी के विघटन से **oxygen** निकलती है।

### Calvin cycle
यह चक्र **carbon dioxide** को स्थिर करके **glucose** बनाता है। इसमें ATP और NADPH का उपयोग होता है।

### सीमित करने वाले कारक
- प्रकाश की तीव्रता
- कार्बन डाइऑक्साइड की सांद्रता
- तापमान

**मुख्य विचार:** प्रकाश संश्लेषण पृथ्वी पर ऊर्जा का एक बुनियादी पुल है — लेकिन इसकी गति पर्यावरणीय परिस्थितियों पर निर्भर करती है।

*Technical terms को जानबूझकर English में रखा गया है।*"""),
    ("five thought-provoking classroom discussion questions", """## Five discussion questions

1. If a leaf has plenty of light but very little carbon dioxide, is it “doing photosynthesis efficiently”? What does efficiency mean in that situation?

2. The lecture calls oxygen a by-product. Why might that description be both accurate and misleading when we think about life on Earth?

3. Enzymes in the Calvin cycle are temperature-sensitive. How should that shape the way we predict crop yields in a warming climate?

4. The model in the lecture assumes a generic plant. Which real-world plants break that assumption, and what would change if we included them?

5. Suppose you could engineer a plant to keep photosynthesising at higher temperatures. What trade-offs would you need to test before calling it an improvement?"""),
)


def fake_transcribe(self, *a, **k):
    time.sleep(2); return TRANSCRIPT
def fake_section(self, s, t, n=None):
    time.sleep({"notes": 3, "summary": 1.5, "flashcards": 1.8, "quizzes": 2}[s]); return MATS[s]
def fake_chat(self, messages, context):
    instruction = messages[-1].get("content", "")
    for needle, reply in CUSTOM_REPLIES:
        if needle.lower() in instruction.lower():
            return reply
    return ("## Custom artefact\n\nThis is a mock response to: \n\n> " + instruction[:240] +
            "\n\nIt is generated from the loaded lecture transcript for interface testing.")

with patch("sifra.ai.SifraEngine.transcribe", fake_transcribe), \
     patch("sifra.ai.SifraEngine.generate_section", fake_section), \
     patch("sifra.ai.SifraEngine.chat", fake_chat):
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "app.py"), run_name="__main__")
