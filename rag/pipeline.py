"""The question-answering pipeline: validate → retrieve → prompt → stream."""

import logging
from typing import Iterator

from langchain_core.embeddings import Embeddings

from rag.chunker import chunk_documents
from rag.config import Settings
from rag.generate import Generator, GeneratorError
from rag.index import BgeEmbeddings, Index
from rag.loader import PortfolioLoader
from rag.prompt import (
    NOT_COVERED_REPLY,
    InvalidQuestion,
    build_messages,
    drop_stray_not_covered,
    is_not_covered,
    retrieval_query,
    sanitize_history,
    select_sources,
    validate_question,
)
from rag.limits import RateLimiter
from rag.refresh import RefreshingIndex

log = logging.getLogger("portfolio-chatbot")


def build_index(settings: Settings, embedder: Embeddings | None = None) -> Index:
    """Load the site content and turn it into a searchable index."""
    documents = PortfolioLoader(settings.content_url).load()  # site pages plus the overviews
    embedder = embedder or BgeEmbeddings(settings.embed_model, settings.query_prefix)
    chunks = chunk_documents(documents, settings.chunk_max_words, settings.chunk_overlap_words)
    return Index(chunks, embedder, settings.keyword_weight)


class Bot:
    def __init__(self, settings: Settings, index: "Index | RefreshingIndex | None", generator: Generator,
                 limiter: RateLimiter | None = None):
        self.settings = settings
        self._index = index  # an Index, a RefreshingIndex, or None if content failed to load
        self.generator = generator
        self.limiter = limiter  # per-visitor question limits; None means no limit

    @property
    def index(self) -> Index | None:
        return self._index.get() if isinstance(self._index, RefreshingIndex) else self._index

    def warmup(self) -> dict:
        """Readiness plus the model actually running, so deploys can be verified."""
        return {"ready": self.index is not None, "model": self.settings.gen_model}

    def ask(self, question: object, history: object, client: str = "unknown") -> Iterator[dict]:
        s = self.settings

        # 1. Validate the input.
        try:
            question = validate_question(question, s.max_question_chars)
        except InvalidQuestion as exc:
            yield {"error": str(exc), "done": True}
            return
        index = self.index  # one snapshot per question, even if a refresh lands meanwhile
        if index is None:
            yield {"error": "unavailable", "done": True}
            return

        # 2. Retrieve the chunks that best match the question.
        turns = sanitize_history(history, s.history_turns)
        hits = index.search(retrieval_query(question, turns), s.top_k, s.min_score)
        if not hits:  # nothing on the site matches: answer without the model
            yield {"answer": NOT_COVERED_REPLY, "sources": [], "done": True}
            return
        if self.limiter and not self.limiter.allow(client):  # only questions that reach the model count
            yield {"error": "rate_limited", "done": True}
            return

        # 3. Build the prompt and stream the model's answer.
        answer = ""
        try:
            for piece in self.generator.stream(build_messages(question, turns, hits), s.temperature, s.max_new_tokens):
                answer += piece
                yield {"answer": answer, "sources": [], "done": False}
        except GeneratorError as exc:  # rate limit or outage at the model API
            log.warning("generation failed: %s", exc)
            yield {"error": "busy" if exc.status == 429 else "unavailable", "done": True}
            return

        # 4. Attach sources, unless the model said the site doesn't cover it.
        answer = drop_stray_not_covered(answer.strip())
        if is_not_covered(answer):
            sources = []
        else:  # link the retrieved pages closest to what the answer says
            sources = select_sources(index.rank_by_answer(answer, hits, s.source_retrieval_weight), s.max_sources, s.source_margin)
        yield {"answer": answer, "sources": sources, "done": True}
