"""Unit tests for GroqClient model verification, fallback, and error translation."""

from types import SimpleNamespace

import httpx
import pytest
from groq import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
)

from ai_engine.groq_client import AIServiceError, GroqClient


def _dummy_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


class _FakeAsyncGroq:
    def __init__(
        self,
        *,
        models: list[str],
        failing_models: set[str] | None = None,
        reply_text: str = "AI response",
        chat_exception: Exception | None = None,
    ) -> None:
        self._models = models
        self._failing_models = failing_models or set()
        self._reply_text = reply_text
        self._chat_exception = chat_exception
        self.models = SimpleNamespace(list=self._list_models)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_completion))

    async def _list_models(self):
        return SimpleNamespace(data=[SimpleNamespace(id=m) for m in self._models])

    async def _create_completion(self, **kwargs):
        if self._chat_exception is not None:
            raise self._chat_exception
        model = kwargs["model"]
        if model in self._failing_models:
            raise NotFoundError(
                f"Model {model} not accessible",
                response=_dummy_response(404),
                body=None,
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply_text))]
        )


async def test_missing_api_key_reports_not_configured() -> None:
    client = GroqClient(api_key="")
    res = await client.verify_models()
    assert res.connected is False
    assert res.error_code == "not_configured"
    with pytest.raises(AIServiceError) as exc:
        await client.chat_completion([{"role": "user", "content": "hi"}])
    assert exc.value.error_code == "not_configured"


async def test_preferred_model_verified_when_accessible() -> None:
    fake = _FakeAsyncGroq(models=["llama-3.3-70b-versatile", "openai/gpt-oss-120b"])
    client = GroqClient(
        api_key="gsk_test_key",
        preferred_model="openai/gpt-oss-120b",
        fallback_model="llama-3.3-70b-versatile",
        client_factory=lambda **_: fake,
    )
    res = await client.verify_models()
    assert res.connected is True
    assert res.preferred_available is True
    assert res.active_model == "openai/gpt-oss-120b"


async def test_fallback_model_used_when_preferred_unavailable() -> None:
    fake = _FakeAsyncGroq(
        models=["llama-3.3-70b-versatile", "openai/gpt-oss-120b"],
        failing_models={"openai/gpt-oss-120b"},
    )
    client = GroqClient(
        api_key="gsk_test_key",
        preferred_model="openai/gpt-oss-120b",
        fallback_model="llama-3.3-70b-versatile",
        client_factory=lambda **_: fake,
    )
    res = await client.verify_models()
    assert res.connected is True
    assert res.preferred_available is False
    assert res.active_model == "llama-3.3-70b-versatile"


@pytest.mark.parametrize(
    ("exc", "expected_code"),
    [
        (AuthenticationError("bad key", response=_dummy_response(401), body=None), "auth_error"),
        (RateLimitError("slow down", response=_dummy_response(429), body=None), "rate_limit"),
        (APITimeoutError(request=httpx.Request("POST", "https://api.groq.com")), "timeout"),
        (
            APIConnectionError(request=httpx.Request("POST", "https://api.groq.com")),
            "network_error",
        ),
    ],
)
async def test_api_error_translation(exc: Exception, expected_code: str) -> None:
    fake = _FakeAsyncGroq(models=["openai/gpt-oss-120b"], chat_exception=exc)
    client = GroqClient(api_key="gsk_test_key", client_factory=lambda **_: fake)
    with pytest.raises(AIServiceError) as raised:
        await client.chat_completion([{"role": "user", "content": "Hello"}])
    assert raised.value.error_code == expected_code
