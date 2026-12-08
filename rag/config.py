import os
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


@dataclass(frozen=True)
class Settings:
    content_url: str
    embed_model: str
    gen_model: str
    query_prefix: str
    keyword_weight: float
    top_k: int
    min_score: float
    history_turns: int
    temperature: float
    max_new_tokens: int
    max_question_chars: int
    max_sources: int
    generator: str = "groq"            # "groq" (hosted API) or "hf" (model on the Space's GPU)
    reasoning_effort: str | None = None  # for reasoning models on Groq, e.g. "low"
    source_margin: float = 0.1           # show sources within this of the best match to the answer
    source_retrieval_weight: float = 0.5 # how much the search score counts when ranking sources
    chunk_max_words: int = 200           # LangChain splitter chunk size, in words
    chunk_overlap_words: int = 0         # words shared by neighboring chunks
    content_refresh_minutes: float = 60  # rebuild the index from the site this often
    visitor_questions_per_minute: int = 10  # per-visitor limits on questions that reach the model
    visitor_questions_per_day: int = 100


def load_settings(path: str | os.PathLike = DEFAULT_CONFIG) -> Settings:
    with open(path, encoding="utf-8") as f:
        values = yaml.safe_load(f)
    for key, env in (("content_url", "CONTENT_URL"), ("gen_model", "GEN_MODEL")):
        if os.environ.get(env):
            values[key] = os.environ[env]
    return Settings(**values)
