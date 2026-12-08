"""Text generation through Groq, using LangChain's ChatGroq.

Groq serves open models (Llama, gpt-oss, ...) through an OpenAI-style chat API.
Using it instead of ZeroGPU means visitors never hit a per-person GPU
allowance; the only limit is the account's daily request limit.
"""

import os
from typing import Iterator

import groq
from langchain_groq import ChatGroq

from rag.generate import GeneratorError, drop_think_block

__all__ = ["GeneratorError", "GroqGenerator"]


class GroqGenerator:
    def __init__(self, model: str, api_key: str | None = None, http_client=None,
                 reasoning_effort: str | None = None):
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is not set (add it as a secret on the Space)")
        self.http_client = http_client  # an httpx.Client; tests pass one with a mock transport

    def _chat_model(self, temperature: float, max_new_tokens: int) -> ChatGroq:
        extra = {}
        if self.reasoning_effort:  # reasoning models: think briefly, show only the answer
            # include_reasoning is Groq's own flag (ChatGroq has no field for it). It is used
            # instead of reasoning_format="hidden" to keep the request the same as before LangChain.
            extra["include_reasoning"] = False
        return ChatGroq(
            model=self.model,
            api_key=self.api_key,
            temperature=temperature,
            max_tokens=max_new_tokens,  # includes the hidden reasoning tokens
            reasoning_effort=self.reasoning_effort,
            model_kwargs=extra,
            timeout=30.0,
            # No automatic retries: on a 429 the visitor should hear "busy" right away
            # instead of waiting through the SDK's backoff.
            max_retries=0,
            http_client=self.http_client,
        )

    def _pieces(self, messages, temperature, max_new_tokens) -> Iterator[str]:
        try:
            for chunk in self._chat_model(temperature, max_new_tokens).stream(messages):
                if chunk.content:  # skip empty chunks (role-only or the closing chunk)
                    yield chunk.content
        # Map Groq SDK errors to the pipeline's GeneratorError; 429 becomes "busy".
        except groq.APIStatusError as exc:  # an HTTP error status from the API
            raise GeneratorError(exc.status_code, str(exc)[:300]) from exc
        except groq.APIConnectionError as exc:  # network failure or timeout
            raise GeneratorError(503, str(exc)[:300]) from exc
        except groq.APIError as exc:  # a failure reported mid-stream
            raise GeneratorError(502, str(exc)[:300]) from exc

    def stream(self, messages, temperature, max_new_tokens) -> Iterator[str]:
        yield from drop_think_block(self._pieces(messages, temperature, max_new_tokens))
