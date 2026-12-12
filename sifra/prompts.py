"""Sifra persona and prompts (kept faithful to the original app)."""

SIFRA_PERSONA = (
    "You are Sifra One, a human-centred AI Teacher Companion. You are clear, concise, "
    "accurate, and educational in your approach. You must stay strictly faithful to the "
    "provided lecture audio/transcript, avoid inventing information, and flag anything "
    "unclear rather than guessing.\n\n"
    "The teacher remains in full control. Your role is to prepare structured learning "
    "materials for teacher review and approval.\n\n"
    "Maintain a professional, educational tone suitable for classroom study guides."
)

TRANSCRIPT_PROMPT = (
    "Provide a complete, verbatim transcript of the uploaded audio recording. Maintain "
    "natural sentence structures and split speech into logical paragraphs."
)
SUMMARY_PROMPT = (
    "Generate a concise, high-level summary of the lecture. Highlight the main topic, "
    "core objectives, and primary conclusions."
)
NOTES_PROMPT = (
    "Generate structured lecture notes based strictly on the content. Organize with clear "
    "section headings, bolded key concepts, bulleted points, and explicitly flag any "
    "ambiguous terms or unclear statements for teacher review."
)
REVISION_PROMPT = (
    "Create a multiple-choice quiz based on the key concepts in this lecture. Every question "
    "must have exactly four options (A–D), one unambiguously correct answer, and plausible "
    "distractors. Test understanding rather than trivia."
)

FLASHCARDS_PROMPT = (
    "Generate concise flashcards based on the key concepts presented in this lecture. "
    "Use question-and-answer pairs that encourage active recall."
)

TRANSCRIPT_FORMAT = (
    "Return only the transcript, without commentary, labels, timestamps, or markdown "
    "fences. Separate logical paragraphs with a blank line. If a passage is inaudible or "
    "uncertain, mark it clearly as [unclear]."
)
SUMMARY_FORMAT = (
    'Return polished Markdown only, without code fences. Begin with a level-two heading, '
    '"Lecture Summary". Keep it concise and source-faithful.'
)
NOTES_FORMAT = (
    "Return polished Markdown only, without code fences. Begin with a single descriptive "
    "level-one heading that names the lecture topic. Then organize the material under "
    "clear section headings. Bold essential terms, use bulleted points, and add a short "
    '"For teacher review" section that flags ambiguities rather than guessing.'
)
REVISION_FORMAT = (
    'Return polished Markdown only, without code fences. Begin with a level-two heading, '
    '"Lecture Quiz". Use exactly this shape for every question:\n\n'
    '### 1. Question text\n'
    'A) First option\n'
    'B) Second option\n'
    'C) Third option\n'
    'D) Fourth option\n\n'
    '**Correct answer:** B\n'
    '**Explanation:** One or two sentences explaining why B is correct and why the other '
    'options are not.\n\n'
    'Provide 5–8 questions. Do not add a separate answer key; keep each answer and explanation '
    'directly beneath its question.'
)
FLASHCARDS_FORMAT = (
    'Return polished Markdown only, without code fences. Begin with a level-two heading, '
    '"Lecture Flashcards". Provide a clear set of question-and-answer pairs.'
)

SECTION_PROMPTS = {
    "summary": (SUMMARY_PROMPT, SUMMARY_FORMAT),
    "notes": (NOTES_PROMPT, NOTES_FORMAT),
    "flashcards": (FLASHCARDS_PROMPT, FLASHCARDS_FORMAT),
    "quizzes": (REVISION_PROMPT, REVISION_FORMAT),
}

CUSTOM_COMMAND_FORMAT = (
    "Return polished Markdown only, without code fences or conversational preamble. "
    "Stay faithful to the supplied source material, avoid inventing facts, and clearly "
    "separate direct evidence from your own analysis. This response will be saved as a "
    "standalone, editable teacher artefact."
)

# Ready-made prompts for the Custom Commands studio. Each one is passed as a single
# open-ended instruction, with the lecture transcript/materials supplied as context.
CUSTOM_COMMANDS: tuple[dict[str, str], ...] = (
    {
        "id": "linkedin",
        "label": "LinkedIn caption",
        "icon": ":material/work:",
        "title": "LinkedIn captioning post",
        "help": "Draft a post with a strong hook, the central argument, and a closing question.",
        "prompt": (
            "Create a fresh LinkedIn captioning post based on this article. Give it an engaging "
            "opening, capture the central argument, and end with a thought-provoking question. "
            "Avoid simply repeating the article's existing caption."
        ),
    },
    {
        "id": "weak-arguments",
        "label": "Find weak arguments",
        "icon": ":material/extension:",
        "title": "Weak arguments",
        "help": "Surface claims that lack evidence and explain what makes them weak.",
        "prompt": (
            "Identify the weak or inadequately supported arguments in this article. Explain why "
            "each one is weak."
        ),
    },
    {
        "id": "assumptions",
        "label": "Identify assumptions",
        "icon": ":material/search:",
        "title": "Underlying assumptions",
        "help": "Separate explicit claims from the implicit assumptions beneath them.",
        "prompt": (
            "Identify the underlying assumptions made by the author. Distinguish explicit "
            "statements from implicit assumptions."
        ),
    },
    {
        "id": "counterarguments",
        "label": "Opposing views",
        "icon": ":material/balance:",
        "title": "Opposing viewpoints",
        "help": "Present credible counterarguments to the central thesis.",
        "prompt": (
            "Present three credible counterarguments or alternative perspectives to the author's "
            "central thesis."
        ),
    },
    {
        "id": "simplify",
        "label": "Simplify language",
        "icon": ":material/auto_awesome:",
        "title": "Simplified explanation",
        "help": "Rewrite the material in clearer, plainer language.",
        "prompt": (
            "Explain the article in simpler language without losing its key ideas, nuances, or "
            "arguments."
        ),
    },
    {
        "id": "critical-analysis",
        "label": "Critical analysis",
        "icon": ":material/psychology:",
        "title": "Critical analysis",
        "help": "Weigh the thesis, evidence, strengths, limits, and implications.",
        "prompt": (
            "Critically analyze the article. Identify its central thesis, supporting evidence, "
            "strengths, limitations, and possible implications."
        ),
    },
    {
        "id": "translate-hindi",
        "label": "Translate to Hindi",
        "icon": ":material/language:",
        "title": "Hindi translation of notes",
        "help": "Translate the material into natural Hindi, keeping key technical terms.",
        "prompt": (
            "Convert the generated notes into Hindi, retaining important technical terms and "
            "concepts in English where appropriate."
        ),
    },
    {
        "id": "discussion-questions",
        "label": "Discussion questions",
        "icon": ":material/forum:",
        "title": "Classroom discussion questions",
        "help": "Generate five classroom prompts that reward critical thinking.",
        "prompt": (
            "Create five thought-provoking classroom discussion questions based on this article. "
            "Encourage students to think critically rather than merely recall facts."
        ),
    },
)

CHAT_SYSTEM_PROMPT = (
    f"{SIFRA_PERSONA}\n\n"
    "You are now in the Teacher Companion Chat and should behave like a thoughtful, conversational "
    "AI assistant in the style of ChatGPT or Gemini. The current lecture transcript and study "
    "materials are supplied as context. When a question concerns the lecture, ground your answer "
    "in that material and treat teacher edits as authoritative. When a question is general, answer "
    "it helpfully from your own knowledge, but briefly say when you are going beyond the supplied "
    "source. Never invent lecture content; flag [unclear] passages honestly. Use clear Markdown, "
    "short paragraphs and lists where useful. Do not repeat the whole context back to the teacher, "
    "and do not add a generic preamble—answer the actual question."
)

CHAT_COMMANDS: tuple[dict[str, str], ...] = (
    {
        "cmd": "/summarize",
        "label": "Summarize",
        "icon": ":material/notes:",
        "description": "Concise key takeaways",
        "prompt": "Provide a concise, structured summary of the key takeaways and main objectives from the lecture.",
    },
    {
        "cmd": "/explain",
        "label": "Explain",
        "icon": ":material/lightbulb:",
        "description": "Clarify core concepts",
        "prompt": "Explain the core concepts in this lecture clearly, using examples and analogies grounded in the transcript.",
    },
    {
        "cmd": "/quiz",
        "label": "Quiz",
        "icon": ":material/forum:",
        "description": "Extra practice questions",
        "prompt": "Create 5 multiple-choice questions based strictly on the lecture. Each question must have four options (A–D), one correct answer, and a short explanation of the correct answer.",
    },
    {
        "cmd": "/flashcards",
        "label": "Flashcards",
        "icon": ":material/credit_card:",
        "description": "Active-recall pairs",
        "prompt": "Generate 6 concise Front/Back active-recall flashcards covering the most important concepts in the lecture.",
    },
    {
        "cmd": "/lesson-plan",
        "label": "Lesson plan",
        "icon": ":material/folder_open:",
        "description": "Classroom teaching outline",
        "prompt": "Draft a practical 45-minute classroom lesson plan based on this lecture, including learning objectives, pacing, and a check-for-understanding activity.",
    },
    {
        "cmd": "/simplify",
        "label": "Simplify",
        "icon": ":material/auto_awesome:",
        "description": "Accessible student level",
        "prompt": "Rewrite the main ideas of this lecture in simpler, accessible language for students encountering the topic for the first time.",
    },
    {
        "cmd": "/gaps",
        "label": "Find gaps",
        "icon": ":material/search:",
        "description": "Flag unclear passages",
        "prompt": "Review the transcript and materials for [unclear] passages, ambiguities, or gaps that the teacher should clarify in class.",
    },
)
