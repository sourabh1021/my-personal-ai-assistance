"""Unit tests for GroqClient model verification, fallback, and error translation."""

from types import SimpleNamespace

import httpx
import pytest
from groq import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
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
    fake = _FakeAsyncGroq(models=["openai/gpt-oss-20b", "openai/gpt-oss-120b"])
    client = GroqClient(
        api_key="gsk_test_key",
        preferred_model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        client_factory=lambda **_: fake,
    )
    res = await client.verify_models()
    assert res.connected is True
    assert res.preferred_available is True
    assert res.active_model == "openai/gpt-oss-120b"


async def test_fallback_model_used_when_preferred_unavailable() -> None:
    fake = _FakeAsyncGroq(
        models=["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
        failing_models={"openai/gpt-oss-120b"},
    )
    client = GroqClient(
        api_key="gsk_test_key",
        preferred_model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        client_factory=lambda **_: fake,
    )
    res = await client.verify_models()
    assert res.connected is True
    assert res.preferred_available is False
    assert res.active_model == "openai/gpt-oss-20b"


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


async def test_tool_choice_mismatch_recovers_cleanly_in_chat_and_stream() -> None:
    class _ToolMismatchGroq:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.models = SimpleNamespace(list=self._list_models)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_completion))

        async def _list_models(self):
            return SimpleNamespace(
                data=[
                    SimpleNamespace(id="openai/gpt-oss-120b"),
                    SimpleNamespace(id="openai/gpt-oss-20b"),
                ]
            )

        async def _create_completion(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs["model"] == "openai/gpt-oss-120b":
                raise BadRequestError(
                    "Tool choice is none but model called a tool",
                    response=_dummy_response(400),
                    body={"error": {"code": "tool_use_failed"}},
                )
            if kwargs.get("stream"):
                async def _gen():
                    msg = SimpleNamespace(content="Recovered stream answer.")
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=msg)])

                return _gen()
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered chat answer."))]
            )

    fake = _ToolMismatchGroq()
    client = GroqClient(
        api_key="gsk_test_key",
        preferred_model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        client_factory=lambda **_: fake,
    )
    text, used = await client.chat_completion([{"role": "user", "content": "Explain AI"}])
    assert text == "Recovered chat answer."
    assert used == "openai/gpt-oss-20b"

    streamed = []
    async for chunk, m in client.stream_chat_completion([{"role": "user", "content": "Hi"}]):
        streamed.append((chunk, m))
    assert streamed == [("Recovered stream answer.", "openai/gpt-oss-20b")]
    assert fake.calls[0]["max_tokens"] == 2048


async def test_stream_sentence_splitter_does_not_stall_on_short_lead_in(tmp_path) -> None:
    from ai_engine.conversation import ConversationEngine
    from ai_engine.intent import IntentRecognizer
    from ai_engine.planner import ActionPlanner
    from ai_engine.response_generator import ResponseGenerator
    from ai_engine.tool_registry import ToolRegistry
    from core.events import EventBus
    from core.state_machine import AssistantStateMachine
    from memory.conversation_memory import ConversationMemory
    from memory.database import Database, run_migrations
    from security.audit_log import AuditLogger
    from security.permissions import PermissionManager

    class _MockStreamGroq:
        is_configured = True

        async def chat_completion(self, *_a, **_kw):
            return '{"intent": "chat", "confidence": 0.99, "parameters": {}}', "openai/gpt-oss-120b"

        async def stream_chat_completion(self, *_a, **_kw):
            for tok in [
                "Sure!\n",
                "1. Artificial intelligence ",
                "allows systems to learn from data. ",
                "2. Deep learning ",
                "uses layered neural networks to recognize complex patterns.",
            ]:
                yield tok, "openai/gpt-oss-120b"

    db = Database(tmp_path / "conv.db")
    await run_migrations(db)
    bus = EventBus()
    sm = AssistantStateMachine(bus)
    reg = ToolRegistry(PermissionManager(), AuditLogger(db))
    groq = _MockStreamGroq()
    engine = ConversationEngine(
        groq_client=groq,  # type: ignore[arg-type]
        intent_recognizer=IntentRecognizer(groq),  # type: ignore[arg-type]
        planner=ActionPlanner(reg),
        tool_registry=reg,
        response_generator=ResponseGenerator(),
        conversations=ConversationMemory(db),
        state_machine=sm,
        event_bus=bus,
    )
    emitted: list[str] = []
    res = await engine.process_user_message(
        "Explain AI in steps.", input_mode="voice", on_sentence=emitted.append
    )
    assert len(emitted) >= 2
    assert "layered neural networks" in res.assistant_message["content"]


async def test_rate_limited_primary_falls_back_to_secondary_model() -> None:
    class _RateLimitedPrimaryGroq:
        def __init__(self) -> None:
            self.models = SimpleNamespace(list=self._list_models)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_completion))

        async def _list_models(self):
            return SimpleNamespace(
                data=[
                    SimpleNamespace(id="openai/gpt-oss-120b"),
                    SimpleNamespace(id="openai/gpt-oss-20b"),
                ]
            )

        async def _create_completion(self, **kwargs):
            if kwargs["model"] == "openai/gpt-oss-120b":
                raise RateLimitError(
                    "RPD limit reached",
                    response=_dummy_response(429),
                    body=None,
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Fallback reply ok"))]
            )

    fake = _RateLimitedPrimaryGroq()
    client = GroqClient(
        api_key="gsk_test_key",
        preferred_model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        client_factory=lambda **_: fake,
    )
    ver = await client.verify_models()
    assert ver.connected is True
    assert ver.preferred_available is False
    assert ver.active_model == "openai/gpt-oss-20b"

    reply, used = await client.chat_completion(
        [{"role": "user", "content": "Hello"}],
        model="openai/gpt-oss-120b",
    )
    assert used == "openai/gpt-oss-20b"
    assert reply == "Fallback reply ok"


async def test_json_validate_max_tokens_recovers_and_intent_parses_fenced_json() -> None:
    from ai_engine.intent import IntentRecognizer, IntentType

    calls: list[dict] = []

    class _JsonRecoverGroq:
        def __init__(self) -> None:
            self.models = SimpleNamespace(list=self._list)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _list(self):
            return SimpleNamespace(data=[SimpleNamespace(id="openai/gpt-oss-20b")])

        async def _create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise BadRequestError(
                    "Failed to generate JSON: max completion tokens reached",
                    response=_dummy_response(400),
                    body={"error": {"code": "json_validate_failed"}},
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                '```json\n'
                                '{"intent": "chat", "confidence": 0.91, "parameters": {}}\n'
                                '```'
                            )
                        )
                    )
                ]
            )

    client = GroqClient(
        api_key="gsk_test_key",
        preferred_model="openai/gpt-oss-20b",
        fallback_model="openai/gpt-oss-20b",
        client_factory=lambda **_: _JsonRecoverGroq(),
    )
    recognizer = IntentRecognizer(client)
    res = await recognizer.recognize("Tell me a nuanced story about stars.")
    assert res.intent == IntentType.CHAT
    assert res.source == "llm"
    assert calls[0]["max_tokens"] == 1024
    assert calls[0]["reasoning_effort"] == "low"
    assert "response_format" not in calls[1]
