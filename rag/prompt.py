"""Prompt assembly, input validation, and source selection."""

import re

from langchain_core.messages import convert_to_openai_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from rag.chunker import Chunk

SYSTEM_PROMPT = """You answer questions from recruiters about Ariya Briscoe, a Computer Science
(Software Engineering) student at CSU Monterey Bay graduating Fall 2026.
Refer to him as "he" or "Ariya".

Rules:
1. Use ONLY the facts in the CONTEXT below. Never add skills, jobs, projects,
   or technologies that are not in the context.
2. If the context does not answer the question, say: "That isn't covered on
   Ariya's portfolio. You can reach him at ariyabriscoe@gmail.com or LinkedIn."
3. Keep answers to 2-4 sentences. Name specific projects, courses, and tech.
4. Respect status: completed work is past tense; in-progress courses are
   "currently taking"; planned courses are "plans to take".
5. Only discuss Ariya's education, projects, skills, and certifications.
   Politely decline anything else (general coding help, opinions, salary).
6. Do not include URLs; sources are shown separately.

CONTEXT:"""

NO_CONTENT = "(no relevant content found on the site)"
# The exact sentence from rule 2. Sent directly, without running the model,
# when no chunk matches the question.
NOT_COVERED_REPLY = (
    "That isn't covered on Ariya's portfolio. You can reach him at ariyabriscoe@gmail.com or LinkedIn."
)
MAX_TURN_CHARS = 2000

# System rules plus retrieved context, then the recent chat, then the new question.
# Visitor text only enters through variables, so braces in it are never read as template fields.
PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT + "\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

Hit = tuple[Chunk, float]


class InvalidQuestion(ValueError):
    """Raised with message "empty" or "too long"."""


def is_not_covered(answer: str) -> bool:
    """True when an answer is the rule-2 "not covered" reply (curly or straight quotes)."""
    return "isn't covered on ariya's portfolio" in answer.lower().replace("’", "'")


_NOT_COVERED_SENTENCE = re.compile(
    r"\s*That isn['’]t covered on Ariya['’]s portfolio\.?(\s*You can reach him\b.*?(?:\.(?=\s|$)|$))?",
    re.IGNORECASE,
)


def drop_stray_not_covered(answer: str) -> str:
    """Remove the rule-2 sentence when the model tacked it onto a real answer.

    Only when what is left is a whole sentence, so a refusal that merely leads
    into it ("I'm sorry, but that isn't covered...") stays intact."""
    rest = _NOT_COVERED_SENTENCE.sub("", answer).strip()
    return rest if rest.endswith((".", "!", "?")) else answer


def validate_question(question: object, max_chars: int) -> str:
    if not isinstance(question, str) or not question.strip():
        raise InvalidQuestion("empty")
    question = question.strip()
    if len(question) > max_chars:
        raise InvalidQuestion("too long")
    return question


def sanitize_history(raw: object, turns: int, max_turn_chars: int = MAX_TURN_CHARS) -> list[tuple[str, str]]:
    if not isinstance(raw, list):
        return []
    clean = [
        (item[0][:max_turn_chars], item[1][:max_turn_chars])
        for item in raw
        if isinstance(item, (list, tuple)) and len(item) == 2 and all(isinstance(x, str) for x in item)
    ]
    return clean[-turns:] if turns > 0 else []


# Words that point back to the previous question ("What tools does it use?").
REFERRING = frozenset("it its that this those these them they there one ones same also else more".split())


def is_follow_up(question: str) -> bool:
    """A follow-up refers back ("it", "that", ...) or is very short ("what tech?")."""
    words = re.findall(r"[a-z']+", question.lower())
    return len(words) <= 3 or any(w in REFERRING for w in words)


def retrieval_query(question: str, history: list[tuple[str, str]]) -> str:
    """Search with the previous question too, but only for follow-ups, so a
    new topic isn't mixed with the last one."""
    return f"{history[-1][0]}\n{question}" if history and is_follow_up(question) else question


def format_context(hits: list[Hit]) -> str:
    if not hits:
        return NO_CONTENT
    return "\n\n".join(f"[{c.title} | {c.status or c.type}]\n{c.text}" for c, _ in hits)


def build_messages(question: str, history: list[tuple[str, str]], hits: list[Hit]) -> list[dict[str, str]]:
    turns = [msg for user, assistant in history for msg in (("human", user), ("ai", assistant))]
    messages = PROMPT.format_messages(context=format_context(hits), history=turns, question=question)
    # Plain {"role", "content"} dicts work with both generators (ChatGroq and the HF model).
    return convert_to_openai_messages(messages)


def select_sources(hits: list[Hit], max_sources: int, margin: float | None = None) -> list[dict[str, str]]:
    """Up to max_sources links, best first: each page shown once, and (with a
    margin) only pages scoring within `margin` of the best one."""
    if not hits:
        return []
    cutoff = hits[0][1] - margin if margin is not None else float("-inf")
    sources, seen = [], set()
    for c, score in hits:
        if score < cutoff:
            break
        if c.doc_id in seen or c.url in seen:
            continue
        seen.update((c.doc_id, c.url))
        sources.append({"id": c.doc_id, "title": c.title, "url": c.url})
        if len(sources) == max_sources:
            break
    return sources
