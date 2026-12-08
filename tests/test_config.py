from rag.config import load_settings


def test_load_settings_defaults(monkeypatch):
    monkeypatch.delenv("GEN_MODEL", raising=False)
    monkeypatch.delenv("CONTENT_URL", raising=False)
    s = load_settings()
    assert s.content_url == "https://ariyabriscoe.dev/chatbot-content.json"
    assert s.embed_model == "BAAI/bge-small-en-v1.5"
    assert s.generator == "groq"
    assert s.reasoning_effort == "low"
    assert s.top_k == 4
    assert s.min_score == 0.5
    assert s.keyword_weight == 0.2
    assert s.query_prefix == "Represent this sentence for searching relevant passages: "
    assert s.history_turns == 2
    assert s.temperature == 0.2
    assert s.max_new_tokens == 1024
    assert s.max_question_chars == 500
    assert s.max_sources == 3
    assert s.source_margin == 0.1
    assert s.source_retrieval_weight == 0.5
    assert s.chunk_max_words == 200
    assert s.chunk_overlap_words == 0
    assert s.content_refresh_minutes == 60
    assert s.visitor_questions_per_minute == 10
    assert s.visitor_questions_per_day == 100


def test_env_overrides_gen_model(monkeypatch):
    monkeypatch.setenv("GEN_MODEL", "x")
    assert load_settings().gen_model == "x"


def test_env_overrides_content_url(monkeypatch):
    monkeypatch.setenv("CONTENT_URL", "local.json")
    assert load_settings().content_url == "local.json"
