"""Test doubles shared across test modules."""

import re

import numpy as np
from langchain_core.embeddings import Embeddings


class FakeEmbedder(Embeddings):
    """Deterministic bag-of-words embedder over a fixed vocabulary, behind
    LangChain's Embeddings interface like the real one."""

    VOCAB = [
        "java", "spring", "javafx", "junit", "aws", "capstone", "basketball",
        "computer", "vision", "certification", "ibm", "deep", "learning", "rust",
        "sort", "google",
    ]

    def __init__(self):
        self.calls = 0
        self.query_flags = []

    def embed(self, texts, is_query=False):
        self.calls += 1
        self.query_flags.append(is_query)
        out = np.zeros((len(texts), len(self.VOCAB)), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = re.findall(r"[a-z]+", text.lower())
            for j, word in enumerate(self.VOCAB):
                out[i, j] = tokens.count(word)
            norm = np.linalg.norm(out[i])
            if norm:
                out[i] /= norm
        return out

    def embed_documents(self, texts):
        return self.embed(texts).tolist()

    def embed_query(self, text):
        return self.embed([text], is_query=True)[0].tolist()


class FakeGenerator:
    """Streams a fixed answer and records what it was asked."""

    def __init__(self, pieces=("Ariya ", "built ", "it.")):
        self.pieces = list(pieces)
        self.calls = []

    def stream(self, messages, temperature, max_new_tokens):
        self.calls.append(messages)
        yield from self.pieces
