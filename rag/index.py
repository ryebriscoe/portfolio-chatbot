"""Search index: LangChain's InMemoryVectorStore plus my keyword bonus.

LangChain stores the chunk embeddings and scores them by cosine similarity
("meaning" score). On top of that, each chunk gets a keyword bonus, and the
final score is:

    meaning + keyword_weight * keyword

The min_score cutoff in search() is what lets the bot answer "not covered"
without calling the model.
"""

import numpy as np
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from rag.chunker import Chunk
from rag.keywords import KeywordScorer


def with_prefix(texts: list[str], prefix: str, is_query: bool) -> list[str]:
    """Some embedding models want an instruction in front of questions."""
    return [prefix + t for t in texts] if is_query and prefix else list(texts)


class BgeEmbeddings(Embeddings):
    """bge embeddings through LangChain's Embeddings interface, run by fastembed.

    fastembed uses ONNX Runtime, so search never loads torch (on ZeroGPU,
    torch in the main process breaks the GPU workers). LangChain's own
    FastEmbed wrapper isn't used because its embed_query doesn't add the bge
    query instruction, which would shift every score and the min_score cutoff.
    """

    def __init__(self, model_name: str, query_prefix: str = ""):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name)
        self.query_prefix = query_prefix

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._embed(with_prefix([text], self.query_prefix, is_query=True))[0]


class Index:
    def __init__(self, chunks: list[Chunk], embeddings: Embeddings, keyword_weight: float = 0.0):
        self.chunks = chunks
        self.embeddings = embeddings
        self.keyword_weight = keyword_weight
        self.store = InMemoryVectorStore(embedding=embeddings)
        # Chunk ids double as store ids, so store results map back to chunks.
        self.store.add_documents([LCDocument(id=c.id, page_content=c.text) for c in chunks])
        self.keywords = KeywordScorer([c.text for c in chunks])

    def _meaning(self, vector: list[float], ids: set[str] | None = None) -> dict[str, float]:
        """Cosine score from the store for each chunk id (only `ids`, if given)."""
        if not any(vector):  # the store raises on an all-zero vector; nothing can match it
            return {}
        keep = (lambda d: d.id in ids) if ids is not None else None
        results = self.store.similarity_search_with_score_by_vector(vector, k=len(self.chunks), filter=keep)
        return {doc.id: score for doc, score in results}

    def score_parts(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (meaning, keyword) scores for every chunk, in chunk order."""
        by_id = self._meaning(self.embeddings.embed_query(query))
        meaning = np.array([by_id.get(c.id, 0.0) for c in self.chunks], dtype=np.float32)
        return meaning, self.keywords.score(query)

    def search(self, query: str, k: int, min_score: float) -> list[tuple[Chunk, float]]:
        meaning, keyword = self.score_parts(query)
        scores = meaning + self.keyword_weight * keyword
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top if scores[i] >= min_score]

    def rank_by_answer(self, answer: str, hits: list[tuple[Chunk, float]],
                       retrieval_weight: float = 0.0) -> list[tuple[Chunk, float]]:
        """Re-rank retrieved chunks by how closely each matches the final answer,
        so source links reflect what the answer actually talks about:

            score = match to the answer + retrieval_weight * search score

        The search score keeps short, generic answers ("He graduates in Fall
        2026.") linked to the page the search found first."""
        if not hits:
            return []
        a = self.embeddings.embed_documents([answer])[0]  # compared like a page, so no query prefix
        sims = self._meaning(a, ids={c.id for c, _ in hits})
        scored = [(c, sims.get(c.id, 0.0) + retrieval_weight * score) for c, score in hits]
        return sorted(scored, key=lambda pair: -pair[1])
