import json

import httpx
import pytest

from rag.groq import GeneratorError, GroqGenerator

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MESSAGES = [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]


def event(delta=None, **extra):
    """One streamed chunk in Groq's OpenAI-style format."""
    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", **extra}
    if delta is not None:
        chunk["choices"] = [{"index": 0, "delta": delta, "finish_reason": None}]
    return f"data: {json.dumps(chunk)}\n\n"


def sse(*deltas, done=True):
    return ("".join(event(d) for d in deltas) + ("data: [DONE]\n\n" if done else "")).encode()


def streamed(body):
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


def generator_with(handler, model="test-model", **kwargs):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return GroqGenerator(model, api_key="k", http_client=client, **kwargs)


def test_sends_an_openai_style_streaming_request():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return streamed(sse({"content": "ok"}))

    list(generator_with(handler).stream(MESSAGES, 0.2, 250))
    assert seen["url"] == GROQ_URL
    assert seen["auth"] == "Bearer k"
    body = seen["body"]
    assert (body["model"], body["messages"], body["temperature"], body["max_tokens"], body["stream"]) == (
        "test-model", MESSAGES, 0.2, 250, True)
    assert "include_reasoning" not in body  # only reasoning models get the reasoning flags


def test_reasoning_models_get_low_effort_and_no_visible_reasoning():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return streamed(sse({"reasoning": "thinking..."}, {"content": "Answer."}))

    gen = generator_with(handler, model="openai/gpt-oss-20b", reasoning_effort="low")
    assert list(gen.stream(MESSAGES, 0.2, 1024)) == ["Answer."]
    assert seen["body"]["reasoning_effort"] == "low"
    assert seen["body"]["include_reasoning"] is False


def test_streams_the_content_pieces_in_order():
    def handler(request):
        return streamed(sse({"role": "assistant"}, {"content": "He built "}, {"content": "an app."}))

    assert list(generator_with(handler).stream(MESSAGES, 0.2, 250)) == ["He built ", "an app."]


def test_stops_at_done_and_ignores_comment_lines():
    body = b": keep-alive\n\n" + sse({"content": "A"}) + event({"content": "late"}).encode()
    assert list(generator_with(lambda r: streamed(body)).stream(MESSAGES, 0.2, 250)) == ["A"]


def test_strips_a_leading_think_block():
    def handler(request):
        return streamed(sse({"content": "<think>hmm</think>"}, {"content": "\n\nYes."}))

    assert "".join(generator_with(handler).stream(MESSAGES, 0.2, 250)) == "Yes."


@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_errors_raise_generator_error_with_the_status(status):
    gen = generator_with(lambda r: httpx.Response(status, json={"error": {"message": "nope"}}))
    with pytest.raises(GeneratorError) as err:
        list(gen.stream(MESSAGES, 0.2, 250))
    assert err.value.status == status


def test_rate_limit_is_not_retried():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    with pytest.raises(GeneratorError):
        list(generator_with(handler).stream(MESSAGES, 0.2, 250))
    assert len(calls) == 1  # the visitor hears "busy" right away


def test_missing_api_key_fails_fast(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqGenerator("test-model")


def test_api_key_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "from-env")
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["authorization"]
        return streamed(sse({"content": "x"}))

    gen = GroqGenerator("m", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    list(gen.stream(MESSAGES, 0.2, 10))
    assert seen["auth"] == "Bearer from-env"


def test_in_stream_error_raises_generator_error():
    body = sse({"content": "He "}, done=False) + b'data: {"error": {"message": "overloaded"}}\n\n'
    with pytest.raises(GeneratorError) as err:
        list(generator_with(lambda r: streamed(body)).stream(MESSAGES, 0.2, 250))
    assert err.value.status == 502


def test_chunks_without_choices_are_skipped():
    body = event(choices=[], x_groq={"usage": {}}).encode() + sse({"content": "ok"})
    assert list(generator_with(lambda r: streamed(body)).stream(MESSAGES, 0.2, 250)) == ["ok"]


def test_network_errors_become_generator_errors():
    def handler(request):
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(GeneratorError) as err:
        list(generator_with(handler).stream(MESSAGES, 0.2, 250))
    assert err.value.status == 503
