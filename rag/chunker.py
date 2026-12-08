"""Split LangChain Documents into retrieval chunks.

Every document gets a summary chunk (#0) built from its front matter. The
body is split by LangChain's RecursiveCharacterTextSplitter into chunks of
up to max_words words, breaking at paragraphs first, then sentence ends,
then spaces. Each body chunk is prefixed with the document title so it
stands on its own.
"""

import re
from dataclasses import dataclass

from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

_SPACES = re.compile(r"[ \t ]+")
_PARAGRAPH = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    url: str
    type: str
    text: str
    status: str | None


def _norm(text: str) -> str:
    return _SPACES.sub(" ", text).strip()


def _flatten(text: str) -> str:
    """Join a chunk's paragraphs with single spaces. Line breaks inside a
    paragraph are kept, the same as the text the model saw before LangChain."""
    return " ".join(p for p in (_norm(p) for p in _PARAGRAPH.split(text)) if p)


def _word_count(text: str) -> int:
    return len(text.split())


def make_splitter(max_words: int = 200, overlap_words: int = 0) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=max_words,
        chunk_overlap=overlap_words,
        length_function=_word_count,  # sizes are in words, not characters
        # Paragraph breaks, then sentence ends, then single spaces (a very long sentence).
        separators=[_PARAGRAPH.pattern, r"(?<=[.!?])\s+", r" "],
        is_separator_regex=True,
        # Keep each separator on the piece before it, so the splitter rejoins pieces
        # with "" instead of inserting the regex text itself.
        keep_separator="end",
    )


def summary_text(doc: LCDocument) -> str:
    m = doc.metadata
    meta = [x for x in (m.get("status") and m["status"].replace("_", " "), m.get("term")) if x]
    parts = [f"{m['title']} ({', '.join(meta)})." if meta else f"{m['title']}."]
    if m.get("project"):
        parts.append(f"Project: {m['project']}.")
    if m.get("tech"):
        parts.append(f"Tech: {', '.join(m['tech'])}.")
    if m.get("catalog") and not doc.page_content.strip():
        parts.append(f"Course description: {_norm(m['catalog'])}")
    return " ".join(parts)


def _body(doc: LCDocument) -> str:
    """Body text with the catalog description as its first paragraph (if there is a body)."""
    if not doc.page_content.strip():
        return ""
    catalog = doc.metadata.get("catalog")
    return f"Course description: {_norm(catalog)}\n\n{doc.page_content}" if catalog else doc.page_content


def chunk_documents(docs: list[LCDocument], max_words: int = 200, overlap_words: int = 0) -> list[Chunk]:
    splitter = make_splitter(max_words, overlap_words)
    chunks = []
    for doc in docs:
        m = doc.metadata
        groups = [_flatten(g) for g in splitter.split_text(_body(doc))]
        texts = [summary_text(doc)] + [f"{m['title']}: {g}" for g in groups if g]
        for i, text in enumerate(texts):
            chunks.append(Chunk(
                id=f"{m['id']}#{i}", doc_id=m["id"], title=m["title"], url=m["url"],
                type=m["type"], text=text, status=m.get("status"),
            ))
    return chunks
